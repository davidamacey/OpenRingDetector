"""Queries on the stays, and on the vehicles nobody named in recent clips."""

from __future__ import annotations

from datetime import datetime
from itertools import groupby
from typing import Any

from sqlalchemy import Row, and_, select
from sqlalchemy.orm import Session, contains_eager, joinedload

from ring_detector.db.models import Detection, Event, Frame, Stay, Subject, Visit
from ring_detector.services.stays import CarLook, Spot


def at(db: Session, moment: datetime) -> Stay | None:
    """The newest row begun by then, which the caller checks for its end."""
    return db.scalar(
        select(Stay)
        .where(Stay.starts_at <= moment)
        .order_by(Stay.starts_at.desc(), Stay.id.desc())
        .limit(1)
    )


def open_stay(db: Session) -> Stay | None:
    """Locked, so the worker and the API do not both move it."""
    return db.scalar(select(Stay).where(Stay.ends_at.is_(None)).with_for_update())


def upto(db: Session, moment: datetime, limit: int) -> list[Stay]:
    """The rows begun by then, newest first. Uses ix_stays_starts_at_id."""
    query = select(Stay).where(Stay.starts_at <= moment)
    return list(db.scalars(query.order_by(Stay.starts_at.desc(), Stay.id.desc()).limit(limit)))


def since(db: Session, moment: datetime, limit: int) -> list[Stay]:
    """The rows begun at or after then, oldest first. Uses ix_stays_starts_at_id."""
    query = select(Stay).where(Stay.starts_at >= moment)
    return list(db.scalars(query.order_by(Stay.starts_at, Stay.id).limit(limit)))


def paid_visits(db: Session, first: datetime, until: datetime, limit: int) -> list[Visit]:
    """Visits of those paid for each visit that began in this time, oldest first."""
    return list(
        db.scalars(
            select(Visit)
            .join(Visit.subject)
            .where(Visit.arrived_at >= first, Visit.arrived_at < until, Subject.pay_on_departure)
            .options(
                contains_eager(Visit.subject),
                joinedload(Visit.camera),
                joinedload(Visit.arrival_event),
                joinedload(Visit.departure_event),
            )
            .order_by(Visit.arrived_at, Visit.id)
            .limit(limit)
        )
    )


def car_looks(db: Session, since: datetime, limit: int) -> dict[int, list[CarLook]]:
    """{camera: its newest analysed clips since then, oldest first, with their unnamed vehicles}"""
    recent = (
        select(Event.id, Event.camera_id, Event.occurred_at)
        .where(Event.occurred_at >= since, Event.status == "done")
        .order_by(Event.occurred_at.desc(), Event.id.desc())
        .limit(limit)
        .subquery()
    )
    unnamed = and_(
        Detection.frame_id == Frame.id,
        Detection.color.is_not(None),
        Detection.subject_id.is_(None),
        Detection.counts_for_visits,  # a car outside every parking area is passing by
    )
    rows = db.execute(
        select(
            recent.c.camera_id,
            recent.c.id,
            recent.c.occurred_at,
            Frame.id,
            Detection.x,
            Detection.y,
            Detection.w,
            Detection.h,
        )
        .join(Frame, Frame.event_id == recent.c.id)
        .outerjoin(Detection, unnamed)
        .order_by(recent.c.occurred_at, recent.c.id, Frame.t_s, Frame.id)
    )
    cameras: dict[int, list[CarLook]] = {}
    for (camera, _, occurred_at), clip in groupby(rows, key=lambda r: (r[0], r[1], r[2])):
        frames = [list(frame) for _, frame in groupby(clip, key=lambda r: r[3])]
        cameras.setdefault(camera, []).append(
            CarLook(
                occurred_at,
                _spots([r for frame in frames for r in frame]),
                # The last two, as for a visit: one of them may be blurred or blocked.
                _spots([r for frame in frames[-2:] for r in frame]),
            )
        )
    return cameras


def _spots(rows: list[Row[Any]]) -> tuple[Spot, ...]:
    return tuple(Spot(r.x, r.y, r.w, r.h) for r in rows if r.x is not None)
