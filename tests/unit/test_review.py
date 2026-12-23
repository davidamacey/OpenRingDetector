"""Which matches are uncertain enough to ask the owner about."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ring_detector.services.teach import uncertain

HER, VAN = 1, 2
THRESHOLD, SURE = 0.35, 0.6


@dataclass
class Crop:
    event_id: int
    subject_id: int | None = None
    subject_score: float | None = None


def ask(
    clips: list[int],
    crops: list[Crop],
    scores: dict[int, list[float]],
    answered: set[tuple[int, int]] | None = None,
    limit: int = 10,
) -> tuple[list[tuple[int, int]], int | None]:
    arrays = {subject: np.array(s) for subject, s in scores.items()}
    return uncertain(clips, crops, arrays, answered or set(), THRESHOLD, SURE, limit)


def test_the_best_crop_of_a_clip_between_the_floor_and_sure_is_asked_about_once() -> None:
    picks, more = ask([7], [Crop(7), Crop(7), Crop(7)], {HER: [0.4, 0.55, 0.2]})
    assert picks == [(HER, 1)]
    assert more is None


def test_a_clip_below_the_floor_or_already_sure_is_not_asked_about() -> None:
    crops = [Crop(1), Crop(2), Crop(2), Crop(3)]
    picks, _ = ask([1, 2, 3], crops, {HER: [0.34, 0.5, 0.6, 0.35]})
    assert picks == [(HER, 3)]


def test_a_clip_the_owner_answered_for_is_not_asked_about_again() -> None:
    picks, _ = ask([1, 2], [Crop(1), Crop(2)], {HER: [0.5, 0.5], VAN: [0.4, 0.1]}, {(1, HER)})
    assert picks == [(VAN, 0), (HER, 1)]


def test_a_clip_where_the_subject_is_already_recognised_is_not_asked_about() -> None:
    crops = [Crop(1, HER, 0.9), Crop(1)]
    assert ask([1], crops, {HER: [0.5, 0.4]}) == ([], None)


def test_a_crop_that_is_surely_another_subject_is_not_asked_about() -> None:
    crops = [Crop(1, VAN, 0.9), Crop(2, VAN, 0.4)]
    picks, _ = ask([1, 2], crops, {HER: [0.5, 0.5]})
    assert picks == [(HER, 1)]


def test_a_full_page_says_which_clip_to_go_on_after() -> None:
    crops = [Crop(1), Crop(2), Crop(3)]
    picks, more = ask([1, 2, 3], crops, {HER: [0.5, 0.5, 0.5]}, limit=2)
    assert picks == [(HER, 0), (HER, 1)]
    assert more == 2
    assert ask([1, 2], crops[:2], {HER: [0.5, 0.5]}, limit=2)[1] is None
