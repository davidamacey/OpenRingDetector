"""The owner says "that is her car" once; the matcher learns from it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol
from uuid import UUID, uuid4

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import events as ev
from ring_detector.db import people
from ring_detector.db.models import Detection, Frame, Subject, SubjectExample
from ring_detector.services import past_visits
from ring_detector.services.days import now
from ring_detector.services.storage import Archive
from ring_detector.services.visits import Rules
from ring_detector.vision.clip import ImageEncoder
from ring_detector.vision.frames import Image, encode_jpeg
from ring_detector.vision.subjects import (
    COSINE_ONLY_THRESHOLD,
    color_histogram,
    features,
    score_with_plate,
)

RESCAN = 4000
UNNAMED_SINCE = timedelta(days=30)
UNNAMED_ROWS = 200  # crops read to find who was seen lately
REVIEW_CLIPS = 100  # clips scored for one page of the review queue
MIN_DRAWN = 16  # pixels a side of the stored picture; a smaller box shows nothing to learn
SAME_THING = 0.3  # this much of the smaller box under the other: one car, not two
FRAME_SLACK_S = 1.0  # a time means the stored picture at most this far from it

Region = tuple[int, int, int, int]  # left, top, right, bottom, in pixels


class CannotTeach(Exception):
    """The crop does not fit the subject."""


def teach(
    db: Session,
    archive: Archive,
    settings: Settings,
    subject: Subject,
    detection: Detection,
    frame: Frame,
    positive: bool,
) -> int:
    """Stores the example and renames recent detections. Returns how many are the subject now.

    The other vehicles in the picture are not the subject: they become the counter-examples that
    a matcher needs, without asking the owner to tag them.
    """
    is_vehicle = detection.color is not None
    if is_vehicle != (subject.kind == "vehicle"):
        raise CannotTeach(f"{subject.name} is a {subject.kind}, this is a {detection.label}")
    if subject.kind == "person" and detection.face is None:
        raise CannotTeach("No clear face in this crop, so there is nothing to learn from it")

    _save(db, archive, subject, detection, frame, positive, automatic=False)
    if is_vehicle and positive:
        for other in people.frame_vehicles(db, frame.id):
            if other.id != detection.id:
                _counter_example(db, archive, subject, other, frame)
    db.flush()
    return rescan(db, settings, subject)


def teach_box(
    db: Session,
    archive: Archive,
    settings: Settings,
    encoder: ImageEncoder,
    subject: Subject,
    frame: Frame,
    box: tuple[float, float, float, float],
) -> int:
    """`box` (x, y, w, h as fractions of the picture) is around the subject, a vehicle, whether
    detection found it or not. Returns how many recent detections are the subject now."""
    if subject.kind != "vehicle":
        raise CannotTeach(f"{subject.name} is a {subject.kind}; a drawn box teaches a vehicle")
    image = _picture(archive, frame)
    if image is None:
        raise CannotTeach("The picture is no longer stored")
    height, width = image.shape[:2]
    drawn = region(*box, width, height)
    left, top, right, bottom = drawn
    if min(right - left, bottom - top) < MIN_DRAWN:
        raise CannotTeach("The box is too small to learn from. Draw it around the whole vehicle")
    crop = image[top:bottom, left:right]
    path = archive.example(subject.uuid, uuid4())
    archive.write(path, encode_jpeg(crop, 85, 480))
    db.add(
        SubjectExample(
            subject_id=subject.id,
            positive=True,
            automatic=False,
            embedding=encoder.encode([crop])[0],
            color=color_histogram(crop),
            crop_path=path,
        )
    )
    for other in people.frame_vehicles(db, frame.id):
        if not same_thing(drawn, region(other.x, other.y, other.w, other.h, width, height)):
            _counter_example(db, archive, subject, other, frame)
            continue
        # The owner says this is the subject, so an earlier guess that it is not was wrong.
        wrong = people.find_example(db, subject.id, other.uuid)
        if wrong is not None and wrong.automatic and not wrong.positive:
            if wrong.crop_path:
                archive.remove(wrong.crop_path)
            db.delete(wrong)
    db.flush()
    return rescan(db, settings, subject)


def frame_at(db: Session, event_id: int, t_s: float) -> Frame | None:
    """The stored picture of the clip at this time."""
    frames = ev.stored_frames(db, event_id)
    index = nearest([f.t_s for f in frames], t_s)
    return None if index is None else frames[index]


def nearest(times: Sequence[float], at: float) -> int | None:
    """The index of the time closest to `at`, when one is within FRAME_SLACK_S."""
    close = [(abs(t - at), i) for i, t in enumerate(times) if abs(t - at) <= FRAME_SLACK_S]
    return min(close)[1] if close else None


def region(x: float, y: float, w: float, h: float, width: int, height: int) -> Region:
    """Fractions of a picture as pixels inside it, at least one a side."""
    left, top = min(int(x * width), width - 1), min(int(y * height), height - 1)
    right = min(width, max(left + 1, int((x + w) * width)))
    bottom = min(height, max(top + 1, int((y + h) * height)))
    return left, top, right, bottom


def same_thing(a: Region, b: Region) -> bool:
    """Do two boxes show one object? A drawn box can be much looser or tighter than a found one,
    so the overlap is measured against the smaller of the two."""
    across = min(a[2], b[2]) - max(a[0], b[0])
    down = min(a[3], b[3]) - max(a[1], b[1])
    if across <= 0 or down <= 0:
        return False
    smaller = min((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return across * down >= SAME_THING * smaller


def _counter_example(
    db: Session,
    archive: Archive,
    subject: Subject,
    other: Detection,
    frame: Frame,
) -> None:
    if people.find_example(db, subject.id, other.uuid) is None:
        _save(db, archive, subject, other, frame, False, automatic=True)


def unteach(db: Session, archive: Archive, settings: Settings, example: SubjectExample) -> int:
    """Forgets an example. Returns how many recent detections are the subject now."""
    subject = db.get_one(Subject, example.subject_id)
    crop = example.crop_path
    db.delete(example)
    db.flush()
    n = rescan(db, settings, subject)
    if crop:
        archive.remove(crop)
    return n


def _save(
    db: Session,
    archive: Archive,
    subject: Subject,
    detection: Detection,
    frame: Frame,
    positive: bool,
    automatic: bool,
) -> None:
    example = people.find_example(db, subject.id, detection.uuid)
    if example is None:
        example = SubjectExample(
            subject_id=subject.id,
            detection_uuid=detection.uuid,
            embedding=detection.face if subject.kind == "person" else detection.embedding,
            color=detection.color,
        )
        crop = cut(archive, detection, frame)
        if crop is not None:
            example.crop_path = archive.example(subject.uuid, detection.uuid)
            archive.write(example.crop_path, encode_jpeg(crop, 85, 480))
        db.add(example)
    example.positive, example.automatic = positive, automatic
    db.flush()


def cut(archive: Archive, d: Detection, frame: Frame) -> np.ndarray | None:
    """The detection's part of the stored frame, or None when retention removed the frame."""
    image = _picture(archive, frame)
    if image is None:
        return None
    left, top, right, bottom = region(d.x, d.y, d.w, d.h, image.shape[1], image.shape[0])
    return np.asarray(image[top:bottom, left:right])


def _picture(archive: Archive, frame: Frame) -> Image | None:
    return None if frame.path is None else cv2.imread(str(archive.path(frame.path)))


def rescan(db: Session, settings: Settings, subject: Subject) -> int:
    """Applies the new matcher to recent crops, and the past visits follow. Alerts are not sent."""
    known = people.load_known(db)
    if subject.kind == "vehicle":
        matcher = next((m for m in known.vehicles if m.subject_id == subject.id), None)
        rows = people.recent_vehicles(db, RESCAN)
        threshold = settings.vehicle_threshold
        scores = np.full(len(rows), -1.0)
        if matcher and rows:
            x = np.stack([features(np.asarray(d.embedding), np.asarray(d.color)) for d in rows])
            scores = score_with_plate(matcher, x, [d.plate for d in rows])
    else:
        person = next((p for p in known.people if p.subject_id == subject.id), None)
        rows = people.recent_faces(db, RESCAN)
        threshold = settings.face_threshold
        scores = (
            (np.stack([np.asarray(d.face) for d in rows]) @ person.faces.T).max(axis=1)
            if person and rows
            else np.full(len(rows), -1.0)
        )

    # At most one detection per frame is the subject.
    best: dict[int, int] = {}
    for i, d in enumerate(rows):
        if scores[i] >= threshold and (
            d.frame_id not in best or scores[i] > scores[best[d.frame_id]]
        ):
            best[d.frame_id] = i
    if subject.kind == "vehicle":
        sure = {rows[i].event_id for i in best.values() if scores[i] >= settings.vehicle_sure}
        best = {frame: i for frame, i in best.items() if rows[i].event_id in sure}
    changes: list[dict[str, object]] = []
    renamed = {subject.id}
    for i, d in enumerate(rows):
        is_subject = best.get(d.frame_id) == i
        taken = d.subject_id not in (None, subject.id) and (d.subject_score or 0) >= min(
            scores[i], 1.0
        )
        if is_subject and not taken:
            if d.subject_id is not None:
                renamed.add(d.subject_id)
            score = min(float(scores[i]), 1.0)
            changes.append({"id": d.id, "subject_id": subject.id, "subject_score": score})
        elif d.subject_id == subject.id:
            changes.append({"id": d.id, "subject_id": None, "subject_score": None})
    people.set_subjects(db, changes)
    people.refresh_known(db)
    past_visits.rebuild(db, Rules.of(settings), renamed)
    return sum(1 for c in changes if c["subject_id"] is not None)


@dataclass
class Unnamed:
    """One look-alike group among what nobody named: its newest crop and how often it was seen."""

    detection: Detection
    event: UUID
    at: datetime
    events: set[UUID]


def unnamed(db: Session, settings: Settings, kind: str) -> list[Unnamed]:
    """Vehicles or faces of the last 30 days that are nobody known, the most often seen first."""
    rows = people.unnamed(db, kind, now() - UNNAMED_SINCE, UNNAMED_ROWS)
    threshold = COSINE_ONLY_THRESHOLD if kind == "vehicle" else settings.face_threshold
    groups: list[tuple[np.ndarray, Unnamed]] = []
    for detection, event, at in rows:
        vector = (
            features(np.asarray(detection.embedding), np.asarray(detection.color))
            if kind == "vehicle"
            else np.asarray(detection.face)
        )
        like = next((g for first, g in groups if float(first @ vector) >= threshold), None)
        if like is None:
            groups.append((vector, Unnamed(detection, event, at, {event})))
        else:
            like.events.add(event)
    # The rows came newest first, and the sort keeps that order among equals.
    return sorted((g for _, g in groups), key=lambda g: -len(g.events))


@dataclass
class Question:
    """Is this crop the subject? `uuid` is the crop's detection."""

    uuid: UUID
    subject_uuid: UUID
    subject: str
    event: UUID
    at: datetime


@dataclass
class Queue:
    items: list[Question]
    next: UUID | None  # the last clip looked at, when there are older ones


class _Crop(Protocol):
    event_id: int
    subject_id: int | None
    subject_score: float | None


def uncertain(
    clips: Sequence[int],
    crops: Sequence[_Crop],
    scores: Mapping[int, np.ndarray],
    answered: set[tuple[int, int]],
    threshold: float,
    sure: float,
    limit: int,
) -> tuple[list[tuple[int, int]], int | None]:
    """(subject, crop) to ask about, in the order of `clips`: a clip's best crop for a subject,
    when it reaches the floor and not "sure". `scores` has one value per crop for each subject.

    The second value is the clip to go on after, when `limit` stopped before the last one.
    """
    of_clip: dict[int, list[int]] = {}
    for i, crop in enumerate(crops):
        of_clip.setdefault(crop.event_id, []).append(i)
    picks: list[tuple[int, int]] = []
    for n, clip in enumerate(clips):
        mine = of_clip.get(clip, [])
        for subject, score in scores.items():
            if not mine or (clip, subject) in answered:
                continue
            if any(
                crops[i].subject_id == subject and (crops[i].subject_score or 0) >= sure
                for i in mine
            ):
                continue
            best = max(mine, key=lambda i: score[i])
            other = crops[best].subject_id not in (None, subject)
            if not threshold <= score[best] < sure or (
                other and (crops[best].subject_score or 0) >= score[best]
            ):
                continue
            picks.append((subject, best))
        if len(picks) >= limit and n + 1 < len(clips):
            return picks, clip
    return picks, None


def review(db: Session, settings: Settings, after: UUID | None, limit: int) -> Queue:
    """Vehicle matches of the last 30 days between the floor and "sure", newest clip first.

    One question per clip and subject; an answer is an example, so it is not asked again."""
    matchers = people.load_known(db).vehicles
    if not matchers:
        return Queue([], None)
    clips = people.vehicle_clips(db, now() - UNNAMED_SINCE, after, REVIEW_CLIPS + 1)
    older = len(clips) > REVIEW_CLIPS
    clips = clips[:REVIEW_CLIPS]
    keys = [key for key, _, _ in clips]
    crops = people.clip_vehicles(db, keys)
    if not crops:
        return Queue([], clips[-1][1] if older else None)
    x = np.stack([features(np.asarray(d.embedding), np.asarray(d.color)) for d in crops])
    plates = [d.plate for d in crops]
    scores = {m.subject_id: score_with_plate(m, x, plates) for m in matchers}
    picks, stopped = uncertain(
        keys,
        crops,
        scores,
        people.answered_clips(db, keys),
        settings.vehicle_threshold,
        settings.vehicle_sure,
        limit,
    )
    seen = {key: (uuid, at) for key, uuid, at in clips}
    known = {s.id: s for s in people.subjects(db)}
    items = [
        Question(
            crops[i].uuid,
            known[subject].uuid,
            known[subject].name,
            *seen[crops[i].event_id],
        )
        for subject, i in picks
    ]
    if stopped is not None:
        return Queue(items, seen[stopped][0])
    return Queue(items, clips[-1][1] if older else None)
