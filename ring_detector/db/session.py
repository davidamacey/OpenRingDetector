"""Engine and session factory: a bounded pool, one session per unit of work."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from ring_detector.config import get_settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(
        get_settings().database_url,
        pool_size=10,
        max_overflow=0,
        pool_timeout=5,
        pool_pre_ping=True,
    )


@contextmanager
def session_scope() -> Iterator[Session]:
    """Commits on success, rolls back on error."""
    with sessionmaker(get_engine(), expire_on_commit=False).begin() as session:
        yield session


def ping(db: Session) -> None:
    """Raises when the database does not answer."""
    db.execute(text("SELECT 1"))
