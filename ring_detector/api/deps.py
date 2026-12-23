"""What the routes share: a session, the archive and the CLIP models."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime
from functools import lru_cache
from typing import Annotated
from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from ring_detector.config import Settings, get_settings
from ring_detector.db.session import session_scope
from ring_detector.services.ring_sign_in import Limit
from ring_detector.services.storage import Archive
from ring_detector.vision.clip import ImageEncoder, TextEncoder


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


@lru_cache
def get_image_encoder() -> ImageEncoder:
    """Loaded the first time a drawn box is taught."""
    return ImageEncoder(get_settings())


def image_encoder() -> Callable[[], ImageEncoder]:
    return get_image_encoder


@lru_cache
def get_sign_in_limit() -> Limit:
    return Limit()


# "function": commit before the response is sent, so the next request sees the change.
Db = Annotated[Session, Depends(_session, scope="function")]
Config = Annotated[Settings, Depends(get_settings)]
Files = Annotated[Archive, Depends(get_archive)]
SignInLimit = Annotated[Limit, Depends(get_sign_in_limit)]
Text = Annotated[Callable[[], TextEncoder], Depends(text_encoder)]
Pictures = Annotated[Callable[[], ImageEncoder], Depends(image_encoder)]


def need_offsets(*times: datetime | None) -> None:
    for at in times:
        if at and at.tzinfo is None:
            raise HTTPException(422, "Times need a UTC offset, such as 2026-01-31T09:00:00-05:00")


def found[T](row: T | None, what: str, uuid: UUID) -> T:
    if row is None:
        raise HTTPException(404, f"No {what} {uuid}")
    return row
