"""The owner says "that is her car" once; the matcher learns from it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import people
from ring_detector.db.models import Detection, Frame, Subject, SubjectExample
from ring_detector.services import past_visits
from ring_detector.services.days import now
from ring_detector.services.storage import Archive
from ring_detector.services.visits import Rules
from ring_detector.vision.frames import encode_jpeg
from ring_detector.vision.subjects import COSINE_ONLY_THRESHOLD, features, score_with_plate

RESCAN = 4000
UNNAMED_SINCE = timedelta(days=30)
UNNAMED_ROWS = 200  # crops read to find who was seen lately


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
        for other in people.frame_vehicles(db, detection):
            existing = people.find_example(db, subject.id, other.uuid)
            if existing is None:
                _save(db, archive, subject, other, frame, False, automatic=True)
    db.flush()
    return rescan(db, settings, subject)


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
    if frame.path is None:
        return None
    image = cv2.imread(str(archive.path(frame.path)))
    if image is None:
        return None
    h, w = image.shape[:2]
    top, left = int(d.y * h), int(d.x * w)
    return np.asarray(
        image[top : max(top + 1, int((d.y + d.h) * h)), left : max(left + 1, int((d.x + d.w) * w))]
    )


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
