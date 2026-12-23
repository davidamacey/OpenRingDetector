"""Turns a clip or a snapshot into frames, detections and known subjects."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ring_detector.config import Settings
from ring_detector.vision import subjects as sub
from ring_detector.vision.clip import NO_ANIMAL, WILDLIFE, ImageEncoder, TextEncoder, name_animal
from ring_detector.vision.detector import VEHICLES, Box, Detector, iou
from ring_detector.vision.frames import ClipError, ClipFrames, Image, read_clip

if TYPE_CHECKING:  # imported when first used: most installs need neither
    from ring_detector.vision.faces import FaceReader
    from ring_detector.vision.plates import PlateReader

log = logging.getLogger(__name__)

ANIMALS = set(WILDLIFE) - {NO_ANIMAL}
WILD = ANIMALS - {"dog", "cat", "bird", "squirrel"}
# Someone or something that came: what makes an old clip worth a description.
COMERS = {"person", "bicycle", "motorcycle", *VEHICLES, *ANIMALS}
# What makes a frame the best picture of an event.
INTEREST = {"bear": 5.0, "person": 2.0, **dict.fromkeys(VEHICLES, 1.0)}


@dataclass
class Found:
    box: Box
    label: str
    score: float
    embedding: np.ndarray
    color: np.ndarray | None = None
    face: np.ndarray | None = None
    plate: str | None = None
    subject_id: int | None = None
    subject_score: float | None = None

    def share_of(self, image: Image) -> float:
        b = self.box
        return float((b.x2 - b.x1) * (b.y2 - b.y1) / (image.shape[0] * image.shape[1]))


@dataclass
class Seen:
    t_s: float
    image: Image
    embedding: np.ndarray
    found: list[Found] = field(default_factory=list)


@dataclass
class Analysis:
    duration_s: float
    frames: list[Seen]

    @property
    def labels(self) -> dict[str, int]:
        """The most of each thing visible at one moment."""
        most: Counter[str] = Counter()
        for frame in self.frames:
            most |= Counter(f.label for f in frame.found)
        return dict(most)

    @property
    def poster(self) -> int:
        def interest(frame: Seen) -> float:
            return sum(
                f.score * INTEREST.get(f.label, 1.5 if f.label in WILD else 0.5)
                + (3.0 * f.share_of(frame.image) + 2.0 if f.subject_id else 0.0)
                for f in frame.found
            )

        return max(range(len(self.frames)), key=lambda i: interest(self.frames[i]))

    @property
    def vehicle_moved(self) -> bool:
        """A vehicle came, went or passed, as opposed to one parked in the same spot throughout."""
        if len(self.frames) < 4:
            return False
        per_frame = [[f.box for f in s.found if f.label in VEHICLES] for s in self.frames]
        for boxes in per_frame:
            for box in boxes:
                there = [any(iou(box, other) > 0.6 for other in bs) for bs in per_frame]
                parked = sum(there) >= len(there) / 2 and any(there[:2]) and any(there[-2:])
                if not parked:
                    return True
        return False

    @property
    def anyone(self) -> bool:
        """A person, a vehicle or an animal was seen."""
        return bool(set(self.labels) & COMERS)

    def subject_ids(self) -> set[int]:
        return {f.subject_id for s in self.frames for f in s.found if f.subject_id is not None}

    def at_end(self, subject_id: int) -> bool:
        """Still there in one of the last two frames (one of them may be blurred or blocked)."""
        return any(f.subject_id == subject_id for s in self.frames[-2:] for f in s.found)


@dataclass
class KnownPerson:
    subject_id: int
    faces: np.ndarray  # (n, 512)


@dataclass
class Known:
    vehicles: list[sub.VehicleMatcher] = field(default_factory=list)
    people: list[KnownPerson] = field(default_factory=list)


class Analyzer:
    """Holds the models. One per process; it analyses one clip at a time."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._detector = Detector(settings)
        self._images = ImageEncoder(settings)
        self.text = TextEncoder(settings)

    @cached_property
    def _plates(self) -> PlateReader:
        from ring_detector.vision.plates import PlateReader

        return PlateReader()

    @cached_property
    def _faces(self) -> FaceReader:
        from ring_detector.vision.faces import FaceReader

        return FaceReader(self._settings)

    def decode(self, path: Path) -> ClipFrames:
        """The frames of a clip worth looking at. No model: it can run while one works."""
        return read_clip(path, self._settings.max_frames)

    def clip(self, frames: ClipFrames, known: Known) -> Analysis:
        return self._analyze(frames, known)

    def snapshot(self, path: Path, known: Known) -> Analysis:
        image = cv2.imread(str(path))
        if image is None:
            raise ClipError(f"cannot read {path.name}")
        return self._analyze(ClipFrames(0.0, [(0.0, image)]), known)

    def _analyze(self, clip: ClipFrames, known: Known) -> Analysis:
        boxes = [self._detector.detect(image) for _, image in clip.frames]
        # One batch: whole frames first, then every crop.
        pictures = [image for _, image in clip.frames]
        crops = [b.crop(i) for i, bs in zip(pictures, boxes, strict=True) for b in bs]
        vectors = self._images.encode(pictures + crops)
        at = len(pictures)
        frames = []
        for i, ((t, image), bs) in enumerate(zip(clip.frames, boxes, strict=True)):
            seen = Seen(t, image, vectors[i])
            for box in bs:
                found = self._name(box, box.crop(image), vectors[at])
                at += 1
                if found:
                    seen.found.append(found)
            frames.append(seen)
        self._read_plates(frames)
        self._recognize(frames, known)
        return Analysis(clip.duration_s, frames)

    def _name(self, box: Box, crop: Image, vector: np.ndarray) -> Found | None:
        if box.label == "animal":
            label, score = name_animal(vector, self.text)
            return None if label == NO_ANIMAL else Found(box, label, score, vector)
        found = Found(box, box.label, box.score, vector)
        if box.label in VEHICLES:
            found.color = sub.color_histogram(crop)
        elif box.label == "person" and self._settings.face_recognition:
            found.face = self._faces.embed(crop)
        return found

    def _read_plates(self, frames: list[Seen]) -> None:
        """Only the three largest vehicle crops: a small one cannot be read."""
        if not self._settings.read_plates:
            return
        vehicles = [
            (f.share_of(s.image), s, f) for s in frames for f in s.found if f.color is not None
        ]
        for _, seen, found in sorted(vehicles, key=lambda v: v[0], reverse=True)[:3]:
            found.plate = self._plates.read(found.box.crop(seen.image))

    def _recognize(self, frames: list[Seen], known: Known) -> None:
        for seen in frames:
            cars = [f for f in seen.found if f.color is not None]
            for matcher in known.vehicles:
                assign_vehicle(cars, matcher, self._settings.vehicle_threshold)
            for found in (f for f in seen.found if f.face is not None):
                for person in known.people:
                    score = float((person.faces @ found.face).max())
                    if score >= max(self._settings.face_threshold, found.subject_score or 0):
                        found.subject_id, found.subject_score = person.subject_id, score
        vehicles = {m.subject_id for m in known.vehicles}
        cars = [f for s in frames for f in s.found if f.subject_id in vehicles]
        sure = {f.subject_id for f in cars if (f.subject_score or 0) >= self._settings.vehicle_sure}
        for car in cars:
            if car.subject_id not in sure:
                car.subject_id = car.subject_score = None
            else:
                car.subject_score = min(car.subject_score or 0, 1.0)


def assign_vehicle(cars: list[Found], matcher: sub.VehicleMatcher, threshold: float) -> None:
    """One frame shows a car at most once, so only the best candidate gets the name."""
    if not cars:
        return
    x = np.stack([sub.features(c.embedding, c.color) for c in cars if c.color is not None])
    scores = sub.score_with_plate(matcher, x, [c.plate for c in cars])
    best = int(scores.argmax())
    score = float(scores[best])
    if score >= threshold and score > (cars[best].subject_score or -1.0):
        cars[best].subject_id, cars[best].subject_score = matcher.subject_id, score
