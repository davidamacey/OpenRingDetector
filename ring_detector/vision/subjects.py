"""Is this the housekeeper's car? A small classifier trained from the crops the owner tagged."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from ring_detector.vision.clip import unit
from ring_detector.vision.frames import Image

COLOR_WEIGHT = 0.7
RIDGE = 0.1
# Without a single "not this" example there is nothing to train on, so ask for near-identity.
COSINE_ONLY_THRESHOLD = 0.93
# The classifier only knows the kinds of picture it was shown: it gave a truck at night 0.51. A
# crop also has to resemble an example. Measured: the car from 0.73, every other vehicle to 0.68.
RESEMBLES = 0.70
# Above anything the looks can score, so a plate wins the frame. Stored as 1.
PLATE_SCORE = 2.0


def color_histogram(crop: Image) -> np.ndarray:
    """Hue and saturation of the middle of the crop, square-rooted (Hellinger) to unit length."""
    h, w = crop.shape[:2]
    middle = crop[h // 5 : h - h // 5, w // 5 : w - w // 5]
    hsv = cv2.cvtColor(middle, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
    return np.sqrt(hist / max(float(hist.sum()), 1.0)).astype(np.float32)


def features(embedding: np.ndarray, color: np.ndarray) -> np.ndarray:
    return unit(np.concatenate([embedding, COLOR_WEIGHT * color], axis=-1))


@dataclass
class VehicleMatcher:
    """Scores near +1 are the subject and near -1 are not. Class-balanced ridge regression."""

    subject_id: int
    plate: str
    _mean: np.ndarray = field(repr=False)
    _weights: np.ndarray = field(repr=False)
    _positives: np.ndarray = field(repr=False)
    trained: bool

    @classmethod
    def fit(
        cls, subject_id: int, plate: str, positives: np.ndarray, negatives: np.ndarray
    ) -> VehicleMatcher:
        if not len(negatives) or not len(positives):
            zero = np.zeros(positives.shape[1])
            return cls(subject_id, plate, zero, zero, positives, trained=False)
        x = np.concatenate([positives, negatives])
        y = np.concatenate([np.ones(len(positives)), -np.ones(len(negatives))])
        share = np.where(y > 0, 1 / len(positives), 1 / len(negatives))
        mean = x.mean(axis=0)
        z = x - mean
        gram = (z * share[:, None]) @ z.T
        alpha = np.linalg.solve(gram + RIDGE * np.trace(gram) / len(y) * np.eye(len(y)), share * y)
        return cls(subject_id, plate, mean, z.T @ alpha, positives, trained=True)

    def score(self, x: np.ndarray) -> np.ndarray:
        if not len(self._positives):
            return np.full(len(x), -1.0)
        nearest = (x @ self._positives.T).max(axis=1)
        if self.trained:
            return np.where(nearest >= RESEMBLES, (x - self._mean) @ self._weights, -1.0)
        # Shift so that the usual threshold applies to both modes.
        return np.where(nearest >= COSINE_ONLY_THRESHOLD, nearest, -1.0)


def same_plate(read: str | None, known: str) -> bool:
    """Equal, or one character off in a plate of five or more."""
    a = "".join(filter(str.isalnum, (read or "").upper()))
    b = "".join(filter(str.isalnum, known.upper()))
    if len(b) < 4 or len(a) != len(b):
        return False
    return sum(x != y for x, y in zip(a, b, strict=True)) <= (1 if len(b) >= 5 else 0)


def score_with_plate(
    matcher: VehicleMatcher, x: np.ndarray, plates: Sequence[str | None]
) -> np.ndarray:
    """The matcher's scores, but a crop whose plate reads as the subject's is the subject."""
    read = np.array([same_plate(p, matcher.plate) for p in plates], dtype=bool)
    return np.where(read, PLATE_SCORE, matcher.score(x))
