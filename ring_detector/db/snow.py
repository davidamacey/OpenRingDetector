"""Queries on the morning snow pictures."""

from __future__ import annotations

from datetime import date
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, joinedload

from ring_detector.db.models import SnowPicture


def pictures(db: Session, before: date | None, limit: int) -> list[SnowPicture]:
    """Newest first; `before` is the oldest day of the page before. Uses uq_snow_pictures_day."""
    query = select(SnowPicture).options(joinedload(SnowPicture.camera))
    if before:
        query = query.where(SnowPicture.day < before)
    return list(db.scalars(query.order_by(SnowPicture.day.desc()).limit(limit)))


def has_day(db: Session, day: date) -> bool:
    return db.scalar(select(SnowPicture.id).where(SnowPicture.day == day)) is not None


def add(db: Session, values: dict[str, object]) -> None:
    """One a day: a second picture of the same day is left out."""
    db.execute(insert(SnowPicture).values(**values).on_conflict_do_nothing(index_elements=["day"]))


def get(db: Session, uuid: UUID) -> SnowPicture | None:
    return db.scalar(select(SnowPicture).where(SnowPicture.uuid == uuid))
