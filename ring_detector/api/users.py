"""The people of the house, for owners only."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from uuid import UUID

from fastapi import APIRouter, HTTPException

from ring_detector.api import schemas
from ring_detector.api.deps import Db, found
from ring_detector.db import users as users_db
from ring_detector.db.models import User
from ring_detector.services import users

router = APIRouter(prefix="/users", tags=["users"])


@router.get("")
def list_users(db: Db) -> list[schemas.UserOut]:
    return [schemas.UserOut.model_validate(u) for u in users_db.everyone(db)]


@router.post("", status_code=201)
def add_user(new: schemas.UserEdit, db: Db) -> schemas.UserMadeOut:
    """The answer holds their token. It is not kept and cannot be shown again."""
    with _refusals():
        user, token = users.add(db, new.model_dump())
    return _made(user, token)


@router.put("/{uuid}")
def edit_user(uuid: UUID, edit: schemas.UserEdit, db: Db) -> schemas.UserOut:
    with _refusals():
        user = users.edit(db, _get(db, uuid), edit.model_dump())
    return schemas.UserOut.model_validate(user)


@router.post("/{uuid}/token")
def new_user_token(uuid: UUID, db: Db) -> schemas.UserMadeOut:
    """A new token for this person. The old one, and their sessions, stop working."""
    user = _get(db, uuid)
    return _made(user, users.new_token(user))


@router.delete("/{uuid}", status_code=204)
def delete_user(uuid: UUID, db: Db) -> None:
    users.delete(db, _get(db, uuid))


def _get(db: Db, uuid: UUID) -> User:
    return found(users_db.get(db, uuid), "person", uuid)


def _made(user: User, token: str) -> schemas.UserMadeOut:
    return schemas.UserMadeOut(user=schemas.UserOut.model_validate(user), token=token)


@contextlib.contextmanager
def _refusals() -> Iterator[None]:
    try:
        yield
    except (users.NameTaken, users.Full) as err:
        raise HTTPException(409, str(err)) from err
