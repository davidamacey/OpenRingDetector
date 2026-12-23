"""Queries on the alert buttons already used."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ring_detector.db.models import ActionToken


def use(db: Session, uuid: UUID, expires_at: datetime) -> bool:
    """Marks a token used; False when it was already. Two taps at once cannot both get True."""
    new = insert(ActionToken).values(uuid=uuid, expires_at=expires_at).on_conflict_do_nothing()
    return db.scalar(new.returning(ActionToken.id)) is not None


def prune(db: Session, now: datetime) -> None:
    """An expired token is refused anyway, so its row can go."""
    db.execute(delete(ActionToken).where(ActionToken.expires_at < now))
