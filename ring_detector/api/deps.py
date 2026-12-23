"""What the routes share: a session, the archive and the text model."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from ring_detector.config import Settings, get_settings
from ring_detector.db.session import session_scope
from ring_detector.services.storage import Archive
from ring_detector.vision.clip import TextEncoder


def _session() -> Iterator[Session]:
    with session_scope() as db:
        yield db


@lru_cache
def get_archive() -> Archive:
    return Archive(get_settings())


@lru_cache
def get_text_encoder() -> TextEncoder:
    """60 MB, loaded on the first search."""
    return TextEncoder(get_settings())


def text_encoder() -> Callable[[], TextEncoder]:
    """Given as a function, so that a page without a search works before the models are there."""
    return get_text_encoder


# "function": commit before the response is sent, so the next request sees the change.
Db = Annotated[Session, Depends(_session, scope="function")]
Config = Annotated[Settings, Depends(get_settings)]
Files = Annotated[Archive, Depends(get_archive)]
Text = Annotated[Callable[[], TextEncoder], Depends(text_encoder)]


def found[T](row: T | None, what: str, uuid: UUID) -> T:
    if row is None:
        raise HTTPException(404, f"No {what} {uuid}")
    return row
