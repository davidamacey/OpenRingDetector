"""The wildlife log: each month's animals with their best pictures, which are also kept."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from ring_detector.db import wildlife as q
from ring_detector.services.days import day_start

BEST = 3  # clips of each animal in each month: shown, and never removed by retention
FIRST = ("bear", "deer")


@dataclass(frozen=True)
class Shot:
    event: UUID
    at: datetime
    score: float
    frame: UUID | None
    has_clip: bool
    has_poster: bool


@dataclass(frozen=True)
class Species:
    label: str
    clips: int
    best: list[Shot]


@dataclass(frozen=True)
class Month:
    month: str  # YYYY-MM at the house
    species: list[Species]


def _place(species: Species) -> tuple[int, int, str]:
    """Bears, then deer, then whoever came most."""
    first = FIRST.index(species.label) if species.label in FIRST else len(FIRST)
    return first, -species.clips, species.label


def months(rows: Iterable[Any]) -> list[Month]:
    """The rows of `q.best`, which come newest month first and best first."""
    found: dict[str, dict[str, Species]] = {}
    for row in rows:
        animals = found.setdefault(row.month, {})
        species = animals.setdefault(row.label, Species(row.label, row.clips, []))
        species.best.append(
            Shot(row.uuid, row.occurred_at, row.score, row.frame, row.has_clip, row.has_poster)
        )
    return [Month(month, sorted(animals.values(), key=_place)) for month, animals in found.items()]


def _shift(month: date, by: int) -> date:
    """The first day of the month `by` months later."""
    years, at = divmod(month.month - 1 + by, 12)
    return date(month.year + years, at + 1, 1)


def window(newest: date, count: int, tz: ZoneInfo) -> tuple[datetime, datetime]:
    """`count` months ending with the month of `newest`: its start and, not included, its end."""
    month = newest.replace(day=1)
    return day_start(_shift(month, 1 - count), tz), day_start(_shift(month, 1), tz)


def page(
    db: Session, tz: str, cursor: str | None, limit: int, now: datetime
) -> tuple[list[Month], str | None]:
    """Up to `limit` months back from `cursor` (YYYY-MM), and the next older month with animals."""
    zone = ZoneInfo(tz)
    start = date.fromisoformat(f"{cursor}-01") if cursor else now.astimezone(zone).date()
    # Begin at a month that has an animal, so that a page is never empty while older ones exist.
    newest = q.newest_before(db, window(start, 1, zone)[1])
    if newest is None:
        return [], None
    since, until = window(newest.astimezone(zone).date(), limit, zone)
    older = q.newest_before(db, since)
    cursor_of_next = f"{older.astimezone(zone):%Y-%m}" if older else None
    return months(q.best(db, tz, since, until, BEST)), cursor_of_next


def kept(db: Session, tz: str, expiring: datetime) -> set[int]:
    """The best clips of every month that has a clip older than `expiring`: retention keeps them."""
    # 32 days more, so that the month the line falls in is ranked as a whole.
    return {row.id for row in q.best(db, tz, None, expiring + timedelta(days=32), BEST)}
