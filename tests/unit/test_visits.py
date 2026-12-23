from datetime import UTC, datetime, timedelta

import pytest

from ring_detector.services.visits import (
    Look,
    OpenVisit,
    Rules,
    Sighting,
    decide,
    past_visits,
    timed_out,
)

T0 = datetime(2026, 1, 10, 14, 0, tzinfo=UTC)
RULES = Rules(timedelta(minutes=15), departure_misses=2, timeout=timedelta(hours=6))


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def visit(*, parked: bool = True, misses: int = 0, seen: float = 5) -> OpenVisit:
    return OpenVisit(T0, at(seen), parked, misses)


def test_first_sight_opens_a_visit() -> None:
    assert decide(None, Look(T0, True, at_end=True), RULES).action == "arrive"
    assert decide(None, Look(T0, True, at_end=True), RULES).parked
    assert decide(None, Look(T0, False, at_end=False), RULES).action == "none"


def test_driving_off_after_a_departure_is_not_a_new_visit() -> None:
    rolling = Look(at(3), True, at_end=False)
    assert decide(None, rolling, RULES, last_departure=T0).action == "none"
    parked = Look(at(3), True, at_end=True)
    assert decide(None, parked, RULES, last_departure=T0).action == "arrive"
    later = Look(at(30), True, at_end=False)
    assert decide(None, later, RULES, last_departure=T0).action == "arrive"


def test_a_late_clip_from_before_the_departure_is_not_an_arrival() -> None:
    late = Look(at(-2), True, at_end=True)
    assert decide(None, late, RULES, last_departure=T0).action == "none"


def test_seen_leaving_ends_the_visit_at_that_moment() -> None:
    d = decide(visit(), Look(at(90), True, at_end=False), RULES)
    assert (d.action, d.departed_at, d.reason) == ("depart", at(90), "seen_leaving")


def test_still_arriving_is_not_leaving() -> None:
    assert decide(visit(), Look(at(8), True, at_end=False), RULES).action == "extend"


def test_one_missed_look_is_not_a_departure_two_are() -> None:
    gone = Look(at(60), False, at_end=False)
    first = decide(visit(), gone, RULES)
    assert (first.action, first.misses) == ("none", 1)
    second = decide(visit(misses=1), gone, RULES)
    assert (second.action, second.departed_at, second.reason) == ("depart", at(5), "gone")


def test_a_look_that_sees_the_car_clears_the_misses() -> None:
    d = decide(visit(misses=1), Look(at(60), True, at_end=True), RULES)
    assert (d.action, d.misses) == ("extend", 0)


def test_a_car_parked_out_of_view_is_never_missing() -> None:
    d = decide(visit(parked=False, misses=1), Look(at(60), False, at_end=False), RULES)
    assert d.action == "none"


def test_a_late_clip_changes_nothing() -> None:
    for seen in (True, False):
        assert decide(visit(misses=1, seen=50), Look(at(20), seen, False), RULES).action == "none"


@pytest.mark.parametrize(("hours", "expected"), [(5, False), (6, True)])
def test_timeout(hours: float, expected: bool) -> None:
    assert timed_out(visit(seen=0), at(hours * 60), RULES) is expected


def seen(*minutes: float) -> list[Sighting]:
    return [Sighting(at(m), event_id=i, camera_id=1) for i, m in enumerate(minutes)]


def stays(sightings: list[Sighting], live: list[tuple[float, float | None]]) -> list[list[float]]:
    spans = [(at(a), None if b is None else at(b)) for a, b in live]
    return [
        [(s.at - T0).total_seconds() / 60 for s in stay]
        for stay in past_visits(sightings, spans, RULES)
    ]


def test_one_old_clip_is_one_past_visit() -> None:
    assert stays(seen(0), []) == [[0]]


def test_old_clips_within_the_timeout_of_each_other_are_one_visit() -> None:
    assert stays(seen(0, 20, 300), []) == [[0, 20, 300]]
    assert stays(seen(0, 20, 20 + 6 * 60), []) == [[0, 20], [380]]


def test_a_live_visit_keeps_old_clips_out_and_splits_them() -> None:
    assert stays(seen(0, 100, 200), [(90, 120)]) == [[0], [200]]
    assert stays(seen(0, 85, 125, 200), [(90, 120)]) == [[0], [200]]
    assert stays(seen(0, 100, 500), [(90, None)]) == [[0]]
