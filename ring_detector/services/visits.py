"""When did a known vehicle or person come and go? Pure rules, no database."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

Action = Literal["none", "arrive", "extend", "depart"]


@dataclass(frozen=True)
class Look:
    """What one clip (or snapshot) says about one subject."""

    at: datetime
    seen: bool
    at_end: bool  # still in view in the last frames


@dataclass(frozen=True)
class OpenVisit:
    arrived_at: datetime
    last_seen_at: datetime
    parked: bool
    misses: int


@dataclass(frozen=True)
class Rules:
    min_visit: timedelta
    departure_misses: int
    timeout: timedelta
    settle: timedelta = timedelta(minutes=10)


@dataclass(frozen=True)
class Decision:
    action: Action
    parked: bool = False
    misses: int = 0
    departed_at: datetime | None = None
    reason: str = ""


def decide(
    visit: OpenVisit | None, look: Look, rules: Rules, last_departure: datetime | None = None
) -> Decision:
    if visit is None:
        if not look.seen:
            return Decision("none")
        # A clip from before the departure may finish late, and the one after it can still show the
        # car rolling away.
        if last_departure and (
            look.at <= last_departure
            or (not look.at_end and look.at - last_departure < rules.settle)
        ):
            return Decision("none")
        return Decision("arrive", parked=look.at_end)

    # Clips can be analysed out of order after an outage; old news changes nothing.
    if look.at < visit.last_seen_at:
        return Decision("none", parked=visit.parked, misses=visit.misses)

    if look.seen:
        if not look.at_end and look.at - visit.arrived_at >= rules.min_visit:
            return Decision("depart", departed_at=look.at, reason="seen_leaving")
        return Decision("extend", parked=look.at_end or visit.parked)

    # A car that parks out of view is not missing.
    if not visit.parked:
        return Decision("none", misses=0)
    misses = visit.misses + 1
    if misses >= rules.departure_misses:
        return Decision("depart", departed_at=visit.last_seen_at, reason="gone")
    return Decision("none", parked=True, misses=misses)


def timed_out(visit: OpenVisit, now: datetime, rules: Rules) -> bool:
    return now - visit.last_seen_at >= rules.timeout
