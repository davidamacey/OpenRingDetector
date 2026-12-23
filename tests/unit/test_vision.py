"""The parts of the vision code that need no model."""

from __future__ import annotations

import numpy as np

from ring_detector.services.analysis import Analysis, Found, Seen, assign_vehicle
from ring_detector.services.pipeline import categorize
from ring_detector.vision.clip import unit
from ring_detector.vision.detector import Box, drop_doubles
from ring_detector.vision.frames import pick_times
from ring_detector.vision.subjects import VehicleMatcher, color_histogram, features, same_plate

RNG = np.random.default_rng(7)
RED, BLUE = unit(RNG.normal(size=512)), unit(RNG.normal(size=512))
FLAT = np.zeros((600, 1000, 3), np.uint8)


def paint(bgr: tuple[int, int, int]) -> np.ndarray:
    return color_histogram(np.full((60, 90, 3), bgr, np.uint8))


def near(center: np.ndarray, spread: float = 0.02) -> np.ndarray:
    return unit(center + RNG.normal(size=512) * spread)


def car(center: np.ndarray, bgr: tuple[int, int, int], x: int = 100, plate: str = "") -> Found:
    box = Box("car", 0.9, x, 100, x + 200, 220)
    return Found(box, "car", 0.9, near(center), paint(bgr), plate=plate or None)


def matcher(plate: str = "") -> VehicleMatcher:
    yes = np.stack([features(near(RED), paint((20, 20, 200))) for _ in range(3)])
    no = np.stack([features(near(BLUE), paint((200, 40, 20))) for _ in range(3)])
    return VehicleMatcher.fit(1, plate, yes, no)


def test_only_the_best_car_in_a_frame_gets_the_name() -> None:
    cars = [car(BLUE, (200, 40, 20)), car(RED, (20, 20, 200)), car(RED, (20, 20, 200))]
    assign_vehicle(cars, matcher(), 0.35)
    assert [c.subject_id for c in cars].count(1) == 1
    assert cars[0].subject_id is None


def test_the_better_match_keeps_the_car_when_both_are_sure() -> None:
    """Two known cars of one model. Scores pass 1 (+1.2 was measured), and a plate counts most."""

    class Sure:
        def __init__(self, subject_id: int, score: float, plate: str = "") -> None:
            self.subject_id, self._score, self.plate = subject_id, score, plate

        def score(self, x: np.ndarray) -> np.ndarray:
            return np.full(len(x), self._score)

    for first, second in ((Sure(1, 1.3), Sure(2, 1.1)), (Sure(1, 0.2, "ABC1234"), Sure(2, 1.1))):
        cars = [car(RED, (20, 20, 200), plate="ABC1234")]
        for m in (first, second):
            assign_vehicle(cars, m, 0.35)  # type: ignore[arg-type]
        assert cars[0].subject_id == 1


def test_a_picture_unlike_any_example_is_not_the_subject() -> None:
    """Leans the right way for the classifier but resembles no example: the truck at night."""
    toward = unit(0.45 * RED - 0.45 * BLUE + unit(RNG.normal(size=512)))
    x = features(toward, paint((90, 90, 90)))[None]
    m = matcher()
    raw = (x - m._mean) @ m._weights
    assert raw[0] > 0.35
    assert m.score(x)[0] == -1


def test_a_plate_beats_the_looks() -> None:
    cars = [car(BLUE, (200, 40, 20), plate="ABC1284"), car(RED, (20, 20, 200))]
    assign_vehicle(cars, matcher(plate="ABC 1234"), 0.35)
    assert [c.subject_id for c in cars] == [1, None]


def test_one_example_and_no_counter_example_needs_near_identity() -> None:
    m = VehicleMatcher.fit(1, "", features(RED, paint((20, 20, 200)))[None], np.zeros((0, 560)))
    same = features(near(RED, 0.005), paint((20, 20, 200)))
    other = features(unit(RED + 0.8 * BLUE), paint((20, 20, 200)))
    scores = m.score(np.stack([same, other]))
    assert scores[0] > 0.9
    assert scores[1] == -1


def test_plates() -> None:
    assert same_plate("abc-1234", "ABC 1234")
    assert same_plate("ABC1Z34", "ABC1234")
    assert not same_plate("ABD1Z34", "ABC1234")
    assert not same_plate(None, "ABC1234")
    assert not same_plate("AB1", "AB1")


def test_labels_are_the_most_at_one_moment() -> None:
    a = Seen(0, FLAT, RED, [car(RED, (0, 0, 9)), car(BLUE, (9, 0, 0))])
    b = Seen(5, FLAT, RED, [car(RED, (0, 0, 9))])
    assert Analysis(9, [a, b]).labels == {"car": 2}


def test_parked_cars_are_not_movement() -> None:
    parked = [Seen(t, FLAT, RED, [car(RED, (0, 0, 9), x=100)]) for t in range(6)]
    assert not Analysis(9, parked).vehicle_moved
    passing = [Seen(t, FLAT, RED, [car(RED, (0, 0, 9), x=100 + 120 * t)]) for t in range(6)]
    assert Analysis(9, passing).vehicle_moved
    came = [Seen(t, FLAT, RED, [car(RED, (0, 0, 9))] if t > 1 else []) for t in range(6)]
    assert Analysis(9, came).vehicle_moved


def test_categories_by_importance() -> None:
    everything = {"bear": 1, "person": 2, "car": 1}
    assert categorize(everything, True, True, "possible") == "incident"
    assert categorize(everything, True, True, None) == "wildlife"
    assert categorize({"person": 1, "car": 1}, True, True, "none") == "known"
    assert categorize({"person": 1, "car": 1}, False, True, None) == "person"
    assert categorize({"car": 1}, False, True, None) == "vehicle"
    assert categorize({"car": 1}, False, False, None) == "quiet"
    assert categorize({"dog": 1}, False, False, None) == "animal"


def test_a_pickup_seen_as_car_and_truck_counts_once() -> None:
    boxes = [Box("car", 0.6, 100, 100, 300, 220), Box("truck", 0.8, 102, 98, 301, 222)]
    assert [b.label for b in drop_doubles(boxes)] == ["truck"]


def test_frames_cover_the_ends_and_the_movement() -> None:
    motion = [0.0] * 60
    motion[20] = 9.0
    picked = pick_times(motion, 8)
    assert {0, 59} <= set(picked)
    assert any(abs(p - 20) <= 1 for p in picked)
    assert len(picked) <= 8
    assert pick_times([0.0], 8) == [0]
