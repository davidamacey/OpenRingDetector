"""Ignore and parking areas. No model, no database."""

from __future__ import annotations

import numpy as np
import pytest

from ring_detector.config import Settings
from ring_detector.services.analysis import (
    Analyzer,
    Known,
    Zones,
    bottom_centre,
    counts_for_visits,
    ignored,
    inside,
)
from ring_detector.vision.detector import Box
from ring_detector.vision.frames import ClipFrames

SQUARE = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))
# An L: the notch at the top right is outside.
NOTCHED = ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0))
ROAD = ((0.0, 0.0), (1.0, 0.0), (1.0, 0.3), (0.0, 0.3))
DRIVE = ((0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (0.0, 1.0))


@pytest.mark.parametrize(
    ("point", "polygon", "within"),
    [
        ((0.5, 0.5), SQUARE, True),
        ((0.1, 0.5), SQUARE, False),
        ((0.5, 0.9), SQUARE, False),
        ((0.2, 0.5), SQUARE, True),  # on an edge
        ((0.8, 0.8), SQUARE, True),  # on a corner
        ((0.25, 0.25), NOTCHED, True),
        ((0.75, 0.25), NOTCHED, False),  # in the notch
        ((0.25, 1.0), DRIVE, True),  # a box cut off by the bottom of the picture
    ],
)
def test_a_point_is_inside_a_polygon_or_not(
    point: tuple[float, float], polygon: tuple[tuple[float, float], ...], within: bool
) -> None:
    assert inside(point, polygon) is within


def test_the_bottom_centre_of_a_box_is_where_it_stands() -> None:
    assert bottom_centre(Box("car", 0.9, 100, 50, 300, 200), 1000, 400) == (0.2, 0.5)


def box(label: str, x1: int, y1: int, x2: int, y2: int) -> Box:
    return Box(label, 0.9, x1, y1, x2, y2)


def test_only_where_a_box_stands_decides_whether_it_is_ignored() -> None:
    zones = Zones(ignore=(ROAD,))
    # A tall box whose top is in the road but which stands below it is kept.
    assert not ignored(box("car", 100, 0, 300, 300), 1000, 600, zones)
    assert ignored(box("car", 100, 20, 300, 150), 1000, 600, zones)
    assert not ignored(box("car", 100, 20, 300, 150), 1000, 600, Zones())


def test_with_no_parking_area_every_vehicle_counts() -> None:
    assert counts_for_visits(box("car", 600, 0, 900, 100), 1000, 600, Zones(ignore=(ROAD,)))


def test_only_a_vehicle_standing_in_a_parking_area_counts_for_visits() -> None:
    zones = Zones(parking=(DRIVE,))
    assert counts_for_visits(box("car", 100, 200, 300, 500), 1000, 600, zones)
    assert not counts_for_visits(box("car", 700, 200, 900, 500), 1000, 600, zones)
    assert not counts_for_visits(box("truck", 700, 200, 900, 500), 1000, 600, zones)
    # People are recognised wherever they stand.
    assert counts_for_visits(box("person", 700, 200, 900, 500), 1000, 600, zones)


class Boxes:
    """A car in the road, one in the drive and one passing on the right."""

    def detect(self, image: np.ndarray) -> list[Box]:
        return [
            box("car", 100, 20, 300, 100),
            box("car", 100, 300, 300, 500),
            box("car", 700, 300, 900, 500),
        ]


class Vectors:
    def __init__(self) -> None:
        self.encoded = 0

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        self.encoded += len(images)
        return np.ones((len(images), 512), np.float32) / np.sqrt(512)


def analyzer(vectors: Vectors) -> Analyzer:
    made = object.__new__(Analyzer)
    settings = Settings(face_recognition=False, read_plates=False)
    made.__dict__.update(_settings=settings, _detector=Boxes(), _images=vectors)
    return made


def test_ignored_boxes_are_dropped_before_they_are_looked_at() -> None:
    vectors = Vectors()
    frames = ClipFrames(1.0, [(0.0, np.zeros((600, 1000, 3), np.uint8))])
    analysis = analyzer(vectors).clip(frames, Known(), Zones(ignore=(ROAD,), parking=(DRIVE,)))

    assert [f.box.x1 for f in analysis.frames[0].found] == [100, 700]
    assert [f.box.y1 for f in analysis.frames[0].found] == [300, 300]
    assert vectors.encoded == 3  # the whole picture and two crops
    assert [f.counts for f in analysis.frames[0].found] == [True, False]
    assert analysis.labels == {"car": 2}


def test_a_known_car_outside_the_parking_area_is_no_visit() -> None:
    frames = ClipFrames(1.0, [(0.0, np.zeros((600, 1000, 3), np.uint8))])
    analysis = analyzer(Vectors()).clip(frames, Known(), Zones(parking=(DRIVE,)))
    road, drive, passing = analysis.frames[0].found
    drive.subject_id, passing.subject_id, road.subject_id = 1, 2, None

    assert analysis.subject_ids() == {1, 2}
    assert analysis.visiting_ids() == {1}
    assert analysis.at_end(1)
    assert not analysis.at_end(2)
