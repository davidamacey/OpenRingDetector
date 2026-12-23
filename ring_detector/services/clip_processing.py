"""How one clip was analysed: what was found, how sure, against which threshold, and how long."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ring_detector.config import Settings
from ring_detector.db.models import Event
from ring_detector.services.describe import Choice
from ring_detector.services.explain import writer_label
from ring_detector.services.timing import STAGES
from ring_detector.vision.subjects import same_plate


@dataclass(frozen=True)
class StageTime:
    key: str
    title: str
    ms: float


@dataclass(frozen=True)
class Found:
    label: str
    boxes: int  # over all the frames
    best_score: float


@dataclass(frozen=True)
class Match:
    subject: str
    kind: str  # vehicle | person
    score: float  # the best frame
    threshold: float
    sure: float | None  # one frame of the clip must reach this (vehicles)
    by_plate: bool


@dataclass(frozen=True)
class Processing:
    frames: int
    stages: list[StageTime]  # empty for clips analysed before the stages were timed
    found: list[Found]
    matches: list[Match]
    people: int  # person boxes
    faces: int  # person boxes with a face
    plates_tried: int | None
    plates: list[str]
    written_by: str | None
    thresholds_then: bool  # False: the thresholds are today's, the clip predates the record


def processing(event: Event, settings: Settings, choices: list[Choice]) -> Processing:
    done = event.processing or {}
    then = done.get("thresholds", {})
    vehicle = then.get("vehicle", settings.vehicle_threshold)
    sure = then.get("vehicle_sure", settings.vehicle_sure)
    face = then.get("face", settings.face_threshold)
    ms = done.get("stages_ms", {})
    found: dict[str, list[float]] = defaultdict(list)
    best: dict[int, Match] = {}
    people = faces = 0
    read: list[str] = []
    for frame in event.frames:
        for d in frame.detections:
            found[d.label].append(d.score)
            if d.label == "person":
                people += 1
                faces += d.face is not None
            if d.plate and d.plate not in read:
                read.append(d.plate)
            if d.subject is None or d.subject_score is None:
                continue
            s = d.subject
            mine = best.get(s.id)
            if mine is None or d.subject_score > mine.score:
                is_vehicle = s.kind == "vehicle"
                best[s.id] = Match(
                    s.name,
                    s.kind,
                    d.subject_score,
                    vehicle if is_vehicle else face,
                    sure if is_vehicle else None,
                    bool(s.plate) and same_plate(d.plate, s.plate),
                )
    return Processing(
        frames=len(event.frames),
        stages=[StageTime(k, title, ms[k]) for k, title in STAGES.items() if k in ms],
        found=[
            Found(label, len(scores), max(scores))
            for label, scores in sorted(found.items(), key=lambda kv: -len(kv[1]))
        ],
        matches=sorted(best.values(), key=lambda m: -m.score),
        people=people,
        faces=faces,
        plates_tried=done.get("plates_tried"),
        plates=read,
        written_by=writer_label(event.described_by, choices) if event.described_by else None,
        thresholds_then=bool(then),
    )
