"""Queries on watches, the notification outbox and the worker's state."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, selectinload

from ring_detector.db.models import Notification, Watch, WorkerState


def watches(db: Session, *, enabled_only: bool = False) -> list[Watch]:
    query = select(Watch).order_by(Watch.id)
    return list(db.scalars(query.where(Watch.enabled) if enabled_only else query))


def get_watch(db: Session, uuid: UUID) -> Watch | None:
    return db.scalar(select(Watch).where(Watch.uuid == uuid))


def enqueue(db: Session, rows: list[dict[str, Any]]) -> None:
    """The dedupe key makes a retried analysis send nothing twice."""
    if rows:
        db.execute(insert(Notification).on_conflict_do_nothing(), rows)


def by_keys(db: Session, keys: list[str], since: datetime) -> list[Notification]:
    """Those with these dedupe keys made since then, locked so none is sent while it changes."""
    query = select(Notification).where(
        Notification.dedupe_key == func.any(keys), Notification.created_at >= since
    )
    return list(db.scalars(query.with_for_update()))


def due(db: Session, now: datetime) -> Notification | None:
    row = db.scalar(
        select(Notification)
        .where(Notification.status == "pending", Notification.next_try_at <= now)
        .order_by(Notification.next_try_at)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if row:
        row.attempts += 1
        row.next_try_at = now + timedelta(minutes=min(2**row.attempts, 30))
    return row


def notifications(db: Session, limit: int) -> list[Notification]:
    query = select(Notification).options(selectinload(Notification.user))
    return list(db.scalars(query.order_by(Notification.id.desc()).limit(limit)))


def set_state(db: Session, key: str, value: dict[str, Any]) -> None:
    db.execute(
        insert(WorkerState)
        .values(key=key, value=value)
        .on_conflict_do_update(
            index_elements=["key"], set_={"value": value, "updated_at": func.now()}
        )
    )


def get_state(db: Session, key: str) -> WorkerState | None:
    return db.get(WorkerState, key, populate_existing=True)  # `set_state` passes the session by
