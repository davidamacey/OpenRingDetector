"""The stay rules: when is the house empty, or has guests or the owner?"""

from datetime import UTC, datetime, timedelta

import pytest

from ring_detector.services.stays import (
    Booking,
    CarLook,
    Held,
    Source,
    Spot,
    State,
    Verdict,
    resolve,
    stay_ended,
)

T0 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
CAR = Spot(0.1, 0.5, 0.3, 0.2)
OTHER = Spot(0.6, 0.5, 0.3, 0.2)
CAR_REF = "1:0.100,0.500,0.300,0.200"
EMPTY = Verdict("empty")


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def there(hours: float, *cars: Spot) -> CarLook:
    """A clip that ends with these cars in view."""
    return CarLook(at(hours), cars, cars)


def leaving(hours: float, car: Spot) -> CarLook:
    """A clip in which the car is seen and is gone at the end."""
    return CarLook(at(hours), (car,), ())


def nothing(hours: float) -> CarLook:
    return CarLook(at(hours), (), ())


def held(state: State, source: Source, ref: str = "", since: float = 0) -> Held:
    return Held(state, source, ref, at(since))


BEFORE = [nothing(-30), nothing(-29)]
# name, clips of camera 1, hours from T0 at which the rules are asked, and whether guests are there
CARS = [
    ("no clips", [], 2, False),
    ("parked for over an hour", [*BEFORE, there(0, CAR), there(0.2, CAR)], 1.5, True),
    ("not an hour yet", [*BEFORE, there(0, CAR), there(0.2, CAR)], 0.9, False),
    ("one clip is not enough", [*BEFORE, there(0, CAR)], 2, False),
    ("drove off", [*BEFORE, there(0, CAR), leaving(0.5, CAR)], 2, False),
    ("missing from one clip", [*BEFORE, there(0, CAR), there(0.2, CAR), nothing(0.5)], 2, True),
    (
        "missing from two clips",
        [*BEFORE, there(0, CAR), there(0.2, CAR), nothing(0.5), nothing(0.6)],
        2,
        False,
    ),
    ("another spot each time", [*BEFORE, there(0, CAR), there(0.2, OTHER)], 2, False),
    ("not seen for a day", [*BEFORE, there(0, CAR), there(0.2, CAR)], 25, False),
    # A neighbour's car stands there in every clip there is: part of the view.
    ("always there", [there(-100, CAR), there(-50, CAR), there(0, CAR)], 1, False),
    # The first clips in days can be the car arriving.
    ("first clips in days", [there(0, CAR), there(0.2, CAR)], 2, True),
]


@pytest.mark.parametrize(("name", "looks", "hours", "guests"), CARS, ids=[c[0] for c in CARS])
def test_an_unknown_car(name: str, looks: list[CarLook], hours: float, guests: bool) -> None:
    verdict = resolve(None, [], {1: looks}, at(hours), misses=2)
    assert verdict == (Verdict("guests", "car", CAR_REF) if guests else EMPTY), name


def test_a_car_stay_goes_on_while_the_car_stands_there_for_days() -> None:
    looks = [there(h, CAR) for h in (40, 60, 80, 100)]
    going = held("guests", "car", CAR_REF)
    assert resolve(going, [], {1: looks}, at(101), misses=2) == Verdict("guests", "car", CAR_REF)
    assert resolve(going, [], {1: [*looks, leaving(102, CAR)]}, at(103), misses=2) == EMPTY
    assert resolve(going, [], {1: looks}, at(125), misses=2) == EMPTY


GUESTS = Booking(at(0), at(48), "guests", "a")
OWNER = Booking(at(24), at(72), "owner", "b")


@pytest.mark.parametrize(
    ("hours", "expected"),
    [
        (-1, EMPTY),
        (0, Verdict("guests", "ical", "a", at(48))),
        (30, Verdict("owner", "ical", "b", at(72))),  # the owner's booking wins where they overlap
        (50, Verdict("owner", "ical", "b", at(72))),
        (72, EMPTY),  # the end is not included
    ],
)
def test_bookings(hours: float, expected: Verdict) -> None:
    assert resolve(None, [GUESTS, OWNER], {}, at(hours), misses=2) == expected


def test_a_setting_by_hand_holds_until_a_booking_begins_or_ends() -> None:
    empty = held("empty", "manual", since=-5)
    by_hand = Verdict("empty", "manual")
    assert resolve(empty, [GUESTS], {}, at(-1), misses=2) == by_hand
    assert resolve(empty, [GUESTS], {}, at(1), misses=2) == Verdict("guests", "ical", "a", at(48))
    # Set during the booking: that holds to the end of it.
    early = held("empty", "manual", since=10)
    assert resolve(early, [GUESTS], {}, at(47), misses=2) == by_hand
    assert resolve(early, [GUESTS], {}, at(49), misses=2) == EMPTY


def test_a_setting_by_hand_wins_over_a_parked_car_and_without_a_calendar_stays() -> None:
    looks = [*BEFORE, there(0, CAR), there(0.2, CAR)]
    empty = held("empty", "manual", since=0.5)
    assert resolve(empty, [], {1: looks}, at(2000), misses=2) == Verdict("empty", "manual")


ENDED = [
    ("nothing before", None, EMPTY, False),
    ("empty stays empty", held("empty", "manual"), EMPTY, False),
    ("guests left", held("guests", "car", CAR_REF), EMPTY, True),
    ("set to empty by hand", held("owner", "manual"), Verdict("empty", "manual"), True),
    ("the next booking", held("guests", "ical", "a"), Verdict("guests", "ical", "b"), True),
    ("the car of a booking", held("guests", "car", CAR_REF), Verdict("guests", "ical", "a"), False),
    ("a late check-out", held("guests", "ical", "a"), Verdict("guests", "car", CAR_REF), False),
    ("corrected by hand", held("guests", "car", CAR_REF), Verdict("owner", "manual"), False),
]


@pytest.mark.parametrize(("name", "old", "new", "ended"), ENDED, ids=[e[0] for e in ENDED])
def test_when_a_stay_is_over(name: str, old: Held | None, new: Verdict, ended: bool) -> None:
    assert stay_ended(old, new) is ended, name
