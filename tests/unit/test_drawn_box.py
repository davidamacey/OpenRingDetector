"""The maths of a box drawn on a picture: its pixels, what it covers, which picture it is on."""

from __future__ import annotations

import pytest

from ring_detector.services import teach


@pytest.mark.parametrize(
    ("drawn", "pixels"),
    [
        ((0.1, 0.2, 0.5, 0.25), (64, 72, 384, 162)),
        ((0.0, 0.0, 1.0, 1.0), (0, 0, 640, 360)),
        ((0.9, 0.9, 0.5, 0.5), (576, 324, 640, 360)),  # cut at the picture's edge
        ((1.0, 1.0, 0.0, 0.0), (639, 359, 640, 360)),  # never empty
    ],
)
def test_a_drawn_box_becomes_pixels_of_the_picture(
    drawn: tuple[float, float, float, float], pixels: tuple[int, int, int, int]
) -> None:
    assert teach.region(*drawn, 640, 360) == pixels


def test_a_detection_under_the_drawn_box_is_the_same_car() -> None:
    drawn = (100, 100, 300, 200)
    assert teach.same_thing(drawn, (110, 110, 290, 195))  # inside it
    assert teach.same_thing(drawn, (60, 80, 360, 230))  # around it
    assert not teach.same_thing(drawn, (290, 100, 500, 200))  # beside it, edges crossing
    assert not teach.same_thing(drawn, (400, 100, 500, 200))


@pytest.mark.parametrize(("at", "found"), [(0.0, 0), (4.6, 1), (5.4, 1), (7.0, None)])
def test_the_picture_of_a_time_is_the_nearest_within_a_second(at: float, found: int | None) -> None:
    assert teach.nearest([0.0, 5.0, 10.0], at) == found


def test_no_picture_is_near_an_empty_clip() -> None:
    assert teach.nearest([], 0.0) is None
