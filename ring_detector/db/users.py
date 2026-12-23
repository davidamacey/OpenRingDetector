"""Queries on the people of the house."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ring_detector.db.models import User

# A household. It bounds the list, and every alert reads it.
MAX_USERS = 20


def everyone(db: Session) -> list[User]:
    return list(db.scalars(select(User).order_by(User.id).limit(MAX_USERS)))


def get(db: Session, uuid: UUID) -> User | None:
    return db.scalar(select(User).where(User.uuid == uuid))
