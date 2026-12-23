"""Queries on the summaries of days and visits."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import exists, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, joinedload

from ring_detector.db.models import Event, Summary, Visit


def add(db: Session, rows: list[dict[str, Any]]) -> None:
    """Rows for a `day` or a `visit_id`, all with the same keys. One that exists stays as it is."""
    if rows:
        db.execute(insert(Summary).on_conflict_do_nothing(), rows)


def reopen(db: Session, at: datetime) -> None:
    """Something at this moment changed: what covers it is written again. The old text stays."""
    db.execute(
        update(Summary)
        .where(Summary.starts_at <= at, Summary.ends_at > at)
        .values(status="pending", attempts=0)
    )


def days(db: Session, first: date, last: date) -> list[Summary]:
    """Both ends included, newest first."""
    return list(
        db.scalars(
            select(Summary).where(Summary.day.between(first, last)).order_by(Summary.day.desc())
        )
    )


def latest_day(db: Session) -> Summary | None:
    return db.scalar(
        select(Summary).where(Summary.day.is_not(None)).order_by(Summary.day.desc()).limit(1)
    )


def pending(db: Session, limit: int) -> list[Summary]:
    """Those not yet written, the latest time first."""
    query = select(Summary).where(Summary.status == "pending")
    query = query.options(joinedload(Summary.visit).joinedload(Visit.subject))
    return list(db.scalars(query.order_by(Summary.ends_at.desc()).limit(limit)))


def next_to_write(db: Session) -> Summary | None:
    """The latest pending one whose time is over and has no clip waiting in either queue."""
    in_its_time = (Event.occurred_at >= Summary.starts_at, Event.occurred_at < Summary.ends_at)
    return db.scalar(
        select(Summary)
        .where(
            Summary.status == "pending",
            Summary.ends_at <= func.now(),
            ~exists().where(Event.status == "pending", *in_its_time),
            ~exists().where(Event.describe_status == "pending", *in_its_time),
        )
        .options(joinedload(Summary.visit).joinedload(Visit.subject))
        .order_by(Summary.ends_at.desc())
        .limit(1)
    )


def visits_between(db: Session, since: datetime, until: datetime) -> list[Visit]:
    """Visits that began in this time, in order."""
    return list(
        db.scalars(
            select(Visit)
            .where(Visit.arrived_at >= since, Visit.arrived_at < until)
            .options(joinedload(Visit.subject))
            .order_by(Visit.arrived_at, Visit.id)
        )
    )
