"""Queries on what happened in a day or a span of days."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import ColumnElement, func, or_, select
from sqlalchemy.orm import Session, joinedload

from ring_detector.db.models import Event, Visit


def clip_from(db: Session, at: datetime) -> datetime | None:
    """When the first clip at or after this time was."""
    return db.scalar(
        select(Event.occurred_at)
        .where(Event.occurred_at >= at, Event.status != "pending")
        .order_by(Event.occurred_at, Event.id)
        .limit(1)
    )


def visits_during(db: Session, since: datetime, until: datetime) -> list[Visit]:
    """Visits that were going on at some point of this time, in order."""
    return list(
        db.scalars(
            select(Visit)
            .where(
                Visit.arrived_at < until,
                or_(Visit.departed_at.is_(None), Visit.departed_at >= since),
            )
            .options(joinedload(Visit.subject))
            .order_by(Visit.arrived_at, Visit.id)
        )
    )


def _local_day(tz: str, column: ColumnElement[datetime]) -> ColumnElement[date]:
    return func.date(func.timezone(tz, column)).label("day")


def counts_by_day(
    db: Session, tz: str, since: datetime, until: datetime
) -> list[tuple[date, str, int]]:
    """(day at the house, category, clips)"""
    day = _local_day(tz, Event.occurred_at.expression)
    rows = db.execute(
        select(day, Event.category, func.count())
        .where(Event.occurred_at >= since, Event.occurred_at < until, Event.status != "pending")
        .group_by(day, Event.category)
    )
    return [(d, category, n) for d, category, n in rows]


def visits_by_day(db: Session, tz: str, since: datetime, until: datetime) -> dict[date, int]:
    """Visits that began on each day at the house."""
    day = _local_day(tz, Visit.arrived_at.expression)
    rows = db.execute(
        select(day, func.count())
        .where(Visit.arrived_at >= since, Visit.arrived_at < until)
        .group_by(day)
    )
    return {d: n for d, n in rows}
