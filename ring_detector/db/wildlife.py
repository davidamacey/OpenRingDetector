"""Queries on the events that show a wild animal."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Row, case, func, select, text, true
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from ring_detector.db.models import HAS_WILDLIFE, WILD_LABELS, Detection, Event, Frame


def best(db: Session, tz: str, since: datetime | None, until: datetime, per: int) -> list[Row[Any]]:
    """The `per` best clips of each animal in each month at the house, newest month first.

    A clip counts once per animal, with its highest score; `clips` is how many that month had.
    `frame` is the best frame still stored, or null. Uses ix_events_wildlife and
    ix_detections_event_id."""
    shown = (
        select(
            Detection.label,
            func.max(Detection.score).over(partition_by=Detection.label).label("score"),
            case((Frame.path.is_not(None), Frame.uuid)).label("frame"),
        )
        .join(Frame, Frame.id == Detection.frame_id)
        .where(Detection.event_id == Event.id, Detection.label.in_(WILD_LABELS))
        .ext(distinct_on(Detection.label))
        .order_by(Detection.label, Frame.path.is_(None), Detection.score.desc(), Detection.id)
        .lateral("shown")
    )
    seen = (
        select(
            func.to_char(func.timezone(tz, Event.occurred_at), "YYYY-MM").label("month"),
            shown.c.label,
            shown.c.score,
            shown.c.frame,
            Event.id,
            Event.uuid,
            Event.occurred_at,
            Event.clip_path.is_not(None).label("has_clip"),
            Event.poster_frame_id.is_not(None).label("has_poster"),
        )
        .join(shown, true())
        .where(text(HAS_WILDLIFE), Event.occurred_at < until)
    )
    if since:
        seen = seen.where(Event.occurred_at >= since)
    rows = seen.subquery()
    animal = (rows.c.month, rows.c.label)
    # A clip that is still there goes before one that is gone.
    order = (rows.c.has_clip.desc(), rows.c.score.desc(), rows.c.occurred_at.desc(), rows.c.id)
    ranked = select(
        rows,
        func.count().over(partition_by=animal).label("clips"),
        func.row_number().over(partition_by=animal, order_by=order).label("place"),
    ).subquery()
    query = select(ranked).where(ranked.c.place <= per)
    return list(db.execute(query.order_by(ranked.c.month.desc(), ranked.c.label, ranked.c.place)))


def labels_between(db: Session, since: datetime, until: datetime, limit: int) -> list[list[str]]:
    """What each clip with a wild animal in this time showed. Uses ix_events_wildlife."""
    query = (
        select(Event.labels)
        .where(text(HAS_WILDLIFE), Event.occurred_at >= since, Event.occurred_at < until)
        .order_by(Event.occurred_at.desc(), Event.id.desc())
        .limit(limit)
    )
    return [[label for label in labels if label in WILD_LABELS] for labels in db.scalars(query)]


def newest_before(db: Session, until: datetime) -> datetime | None:
    """When the last wild animal before this time was seen. Uses ix_events_wildlife."""
    return db.scalar(
        select(Event.occurred_at)
        .where(text(HAS_WILDLIFE), Event.occurred_at < until)
        .order_by(Event.occurred_at.desc(), Event.id.desc())
        .limit(1)
    )
