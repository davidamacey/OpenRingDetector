"""When did a known vehicle or person come and go? Pure rules, no database."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ring_detector.config import Settings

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

    @classmethod
    def of(cls, settings: Settings) -> Rules:
        return cls(
            min_visit=timedelta(minutes=settings.min_visit_minutes),
            departure_misses=settings.departure_misses,
            timeout=timedelta(hours=settings.visit_timeout_hours),
        )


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


@dataclass(frozen=True)
class Sighting:
    """A clip that shows a subject."""

    at: datetime
    event_id: int
    camera_id: int


def past_visits(
    sightings: Sequence[Sighting],
    live: Sequence[tuple[datetime, datetime | None]],
    rules: Rules,
) -> list[list[Sighting]]:
    """Groups old clips into the stays they show, as the live rules would have.

    A stay goes on while the next clip comes within the timeout. The live visits (start, end or
    None while open) own their time and the settle time around it: their clips stay theirs, and a
    stay never runs across one.
    """

    def live_at(at: datetime) -> bool:
        return any(
            start - rules.settle <= at and (end is None or at <= end + rules.settle)
            for start, end in live
        )

    stays: list[list[Sighting]] = []
    for s in sorted((s for s in sightings if not live_at(s.at)), key=lambda s: s.at):
        last = stays[-1][-1] if stays else None
        if (
            last
            and s.at - last.at < rules.timeout
            and not any(last.at < start < s.at for start, _ in live)
        ):
            stays[-1].append(s)
        else:
            stays.append([s])
    return stays
