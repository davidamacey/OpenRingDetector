"""Queries on the owner's choice of describing models and how each last went."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ring_detector.db.models import Event, LlmProvider


def stored(db: Session) -> dict[str, LlmProvider]:
    """Three rows at most, by name."""
    return {row.name: row for row in db.scalars(select(LlmProvider))}


def save(db: Session, rows: list[dict[str, Any]]) -> None:
    """Rows with name, position, enabled, model and url; how each last went stays."""
    if rows:
        query = insert(LlmProvider)
        changed: dict[str, Any] = {
            k: query.excluded[k] for k in ("position", "enabled", "model", "url")
        }
        changed["updated_at"] = func.now()
        db.execute(query.on_conflict_do_update(index_elements=["name"], set_=changed), rows)


def record(db: Session, name: str, at: datetime, latency_ms: int, error: str | None = None) -> None:
    """How asking `name` went. A provider never saved gets a row that keeps the .env defaults."""
    values: dict[str, Any] = (
        {"last_error": error, "last_error_at": at}
        if error
        else {"last_ok_at": at, "last_latency_ms": latency_ms}
    )
    query = insert(LlmProvider).values(name=name, **values)
    db.execute(query.on_conflict_do_update(index_elements=["name"], set_=values))


def recent(db: Session, limit: int) -> list[tuple[UUID, datetime, str]]:
    """The newest described events: uuid, occurred_at and described_by. ix_events_described."""
    rows = db.execute(
        select(Event.uuid, Event.occurred_at, Event.described_by)
        .where(Event.described_by.is_not(None))
        .order_by(Event.id.desc())
        .limit(limit)
    )
    return [(uuid, at, by or "") for uuid, at, by in rows]
