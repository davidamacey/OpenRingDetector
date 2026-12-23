"""Queries on the summaries of days and visits."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import exists, func, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, joinedload

from ring_detector.db.models import Event, Stay, Summary, Visit


def add(db: Session, rows: list[dict[str, Any]]) -> None:
    """Rows with the same keys, each for a `day`, a `visit_id` or a `stay_id`. One that exists stays
    as it is."""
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
    query = query.options(
        joinedload(Summary.visit).joinedload(Visit.subject), joinedload(Summary.stay)
    )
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
        .options(joinedload(Summary.visit).joinedload(Visit.subject), joinedload(Summary.stay))
        .order_by(Summary.ends_at.desc())
        .limit(1)
    )


def stay_reports(db: Session, after: UUID | None, limit: int) -> list[Summary]:
    """The reports of past stays, the last ended first; `after` is a stay. Uses
    ix_summaries_stays."""
    query = select(Summary).where(Summary.stay_id.is_not(None))
    query = query.options(joinedload(Summary.stay))
    if after:
        of_stay = select(Stay.id).where(Stay.uuid == after).scalar_subquery()
        last = select(Summary.ends_at, Summary.id).where(Summary.stay_id == of_stay).subquery()
        query = query.where(
            tuple_(Summary.ends_at, Summary.id)
            < tuple_(select(last.c.ends_at).scalar_subquery(), select(last.c.id).scalar_subquery())
        )
    return list(db.scalars(query.order_by(Summary.ends_at.desc(), Summary.id.desc()).limit(limit)))


def unsent_stays(db: Session, limit: int) -> list[Summary]:
    """Reports still to be sent, oldest first. Uses ix_summaries_unsent."""
    query = select(Summary).where(Summary.stay_id.is_not(None), Summary.sent_at.is_(None))
    query = query.options(joinedload(Summary.stay))
    return list(db.scalars(query.order_by(Summary.ends_at, Summary.id).limit(limit)))


def stay_ends(db: Session, after: datetime, until: datetime) -> list[datetime]:
    """When the stays with a report ended, in this time. Uses ix_summaries_stays."""
    query = select(Summary.ends_at).where(
        Summary.stay_id.is_not(None), Summary.ends_at > after, Summary.ends_at <= until
    )
    return list(db.scalars(query.order_by(Summary.ends_at)))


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
