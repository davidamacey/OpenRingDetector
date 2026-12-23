"""The people of the house and their personal tokens.

A token is `ord.<user uuid>.<256 random bits>`: the uuid finds the row, and only a salted scrypt
hash of the random part is kept. https://docs.python.org/3/library/hashlib.html#hashlib.scrypt
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Callable
from typing import Any, Literal
from uuid import UUID, uuid4

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ring_detector.db import users
from ring_detector.db.models import User

Role = Literal["owner", "viewer"]
Find = Callable[[UUID], User | None]
PREFIX = "ord"


class NameTaken(Exception):
    """Another person has this name."""


class Full(Exception):
    """There is no room for one more."""


def _hash(secret: str, salt: bytes) -> bytes:
    # The secret is random, not a password, so it cannot be guessed at any cost factor; these
    # parameters (16 MB, tens of milliseconds) are the ones of RFC 7914 for interactive use.
    return hashlib.scrypt(secret.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


def new_token(user: User) -> str:
    """Gives this person a new token, which ends the old one. The only time it can be read."""
    secret = secrets.token_urlsafe(32)
    user.token_salt = secrets.token_bytes(16)
    user.token_hash = _hash(secret, user.token_salt)
    return f"{PREFIX}.{user.uuid.hex}.{secret}"


def by_token(token: str, find: Find) -> User | None:
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != PREFIX:
        return None
    try:
        uuid = UUID(hex=parts[1])
    except ValueError:
        return None
    user = find(uuid)
    if user is None or not hmac.compare_digest(_hash(parts[2], user.token_salt), user.token_hash):
        return None
    return user


def add(db: Session, values: dict[str, Any]) -> tuple[User, str]:
    if len(users.everyone(db)) >= users.MAX_USERS:
        raise Full(f"At most {users.MAX_USERS} people")
    user = User(uuid=uuid4(), **values)
    token = new_token(user)
    db.add(user)
    _save(db, user)
    return user, token


def edit(db: Session, user: User, values: dict[str, Any]) -> User:
    for name, value in values.items():
        setattr(user, name, value)
    _save(db, user)
    return user


def delete(db: Session, user: User) -> None:
    db.delete(user)


def _save(db: Session, user: User) -> None:
    try:
        db.flush()
    except IntegrityError as err:
        raise NameTaken(f"There is already someone called {user.name}") from err
    db.refresh(user)
