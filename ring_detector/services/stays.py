"""Is the house empty, or has it guests or the owner? Pure rules, no database.

In order: a setting by hand, until a booking begins or ends; a booking of the calendar; an unknown
car parked for over an hour.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Protocol, cast

State = Literal["empty", "guests", "owner"]
Source = Literal["manual", "car", "ical", "none"]

PARKED = timedelta(hours=1)
FORGOTTEN = timedelta(hours=24)  # a car no clip has shown for this long is taken to be gone
LOOK_BACK = timedelta(days=7)
SAME_SPOT = 0.5  # overlap of two boxes of a car that has not moved
BACK_SOON = timedelta(hours=12)  # a car back within this was out, not gone


@dataclass(frozen=True)
class Booking:
    start: datetime
    end: datetime  # not included
    state: State
    ref: str


@dataclass(frozen=True)
class Spot:
    """A box in the picture, in fractions of it."""

    x: float
    y: float
    w: float
    h: float

    def same(self, other: Spot) -> bool:
        wide = min(self.x + self.w, other.x + other.w) - max(self.x, other.x)
        high = min(self.y + self.h, other.y + other.h) - max(self.y, other.y)
        if wide <= 0 or high <= 0:
            return False
        both = wide * high
        return both / (self.w * self.h + other.w * other.h - both) >= SAME_SPOT


@dataclass(frozen=True)
class CarLook:
    """The vehicles nobody named in one clip."""

    at: datetime
    cars: tuple[Spot, ...]
    at_end: tuple[Spot, ...]  # still in view in its last frames


@dataclass(frozen=True)
class Held:
    """The state as it stands."""

    state: State
    source: Source
    ref: str
    since: datetime


@dataclass(frozen=True)
class Verdict:
    state: State
    source: Source = "none"
    ref: str = ""  # which booking, or which car
    until: datetime | None = None


def resolve(
    held: Held | None,
    bookings: Sequence[Booking],
    cameras: Mapping[int, Sequence[CarLook]],
    now: datetime,
    *,
    misses: int,
) -> Verdict:
    """`cameras` holds each camera's recent clips, oldest first. A car is gone once `misses` of
    them in a row do not show it, as for a visit."""
    if held and held.source == "manual" and not _turned(bookings, held.since, now):
        return Verdict(held.state, "manual")
    current = [b for b in bookings if b.start <= now < b.end]
    if current:
        booked = max(current, key=lambda b: (b.state == "owner", b.start))
        return Verdict(booked.state, "ical", booked.ref, booked.end)
    if held and held.source == "car":
        camera, spot = _car(held.ref)
        if _still_there(cameras.get(camera, ()), spot, now, misses):
            return Verdict("guests", "car", held.ref)
    for camera, looks in sorted(cameras.items()):
        if parked := _parked(looks, now, misses):
            return Verdict("guests", "car", _ref(camera, parked))
    return Verdict("empty")


def stay_ended(held: Held | None, new: Verdict) -> bool:
    """Has someone left, so that the house wants turning over?"""
    if held is None or held.state == "empty":
        return False
    next_booking = held.source == new.source == "ical" and held.ref != new.ref
    return new.state == "empty" or next_booking


class Row(Protocol):
    """A stored stay, as far as these rules read it."""

    state: str
    source: str
    ref: str
    starts_at: datetime
    ends_at: datetime | None


def _ended_between(before: Row, after: Row) -> bool:
    held = Held(
        cast(State, before.state), cast(Source, before.source), before.ref, before.starts_at
    )
    new = Verdict(cast(State, after.state), cast(Source, after.source), after.ref)
    return stay_ended(held, new)


def _was_out(before: Row, gap: Row, after: Row) -> bool:
    """A car that left and was back soon. A booking says itself when it is over, and a state
    set by hand is meant."""
    if (before.source, gap.state, after.source) != ("car", "empty", "car"):
        return False
    return (
        gap.source != "manual"
        and gap.ends_at is not None
        and gap.ends_at - gap.starts_at < BACK_SOON
    )


def stay_start(newest_first: Sequence[Row]) -> datetime:
    """When the stay of the first row began: one stay can be several rows."""
    rows, cur, i = newest_first, newest_first[0], 1
    while i < len(rows):
        before = rows[i]
        if before.state != "empty" and not _ended_between(before, cur):
            cur, i = before, i + 1
        elif i + 1 < len(rows) and _was_out(rows[i + 1], before, cur):
            cur, i = rows[i + 1], i + 2
        else:
            break
    return cur.starts_at


def came_back(ended: Row, later: Sequence[Row]) -> bool:
    """`later` holds the rows after it, oldest first."""
    return len(later) >= 2 and _was_out(ended, later[0], later[1])


def _turned(bookings: Sequence[Booking], since: datetime, now: datetime) -> bool:
    return any(since < edge <= now for b in bookings for edge in (b.start, b.end))


def _ref(camera: int, s: Spot) -> str:
    return f"{camera}:{s.x:.3f},{s.y:.3f},{s.w:.3f},{s.h:.3f}"


def _car(ref: str) -> tuple[int, Spot]:
    camera, box = ref.split(":")
    return int(camera), Spot(*(float(v) for v in box.split(",")))


def _shown(looks: Sequence[CarLook], spot: Spot) -> list[int]:
    return [i for i, look in enumerate(looks) if any(spot.same(c) for c in look.cars)]


def _still_there(looks: Sequence[CarLook], spot: Spot, now: datetime, misses: int) -> bool:
    shown = _shown(looks, spot)
    if not shown:
        return False
    last = looks[shown[-1]]
    if now - last.at >= FORGOTTEN or not any(spot.same(c) for c in last.at_end):
        return False  # long unseen, or seen driving off
    return len(looks) - 1 - shown[-1] < misses


def _parked(looks: Sequence[CarLook], now: datetime, misses: int) -> Spot | None:
    """A car that came, has stood in one spot for over an hour and has not left."""
    # Only a car in one of the newest clips can still be there.
    for spot in dict.fromkeys(s for look in reversed(looks[-misses:]) for s in look.at_end):
        if not _still_there(looks, spot, now, misses):
            continue
        shown = _shown(looks, spot)
        chain = 1  # the clips that show it since it last went missing
        while chain < len(shown) and shown[-chain] - shown[-chain - 1] <= misses:
            chain += 1
        first = shown[-chain]
        since = looks[first].at
        # One there before anything we know of, for a day or more, is part of the view.
        came = first >= misses or now - since < FORGOTTEN
        if chain >= 2 and came and now - since >= PARKED:
            return spot
    return None
