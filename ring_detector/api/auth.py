"""Who is asking and what they may do. An owner does everything, a viewer only reads.

API_TOKEN is the first owner, READ_TOKEN a viewer, and each person added on Setup has a token of
their own. No API_TOKEN means a trusted local network.

The security model is in docs-site/docs/operations/security.md.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from functools import partial
from typing import Annotated, cast
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request

from ring_detector.api.deps import Db
from ring_detector.config import Settings, get_settings
from ring_detector.db import users as users_db
from ring_detector.db.models import User
from ring_detector.services import actions, users

COOKIE = "ring_session"
SAFE = {"GET", "HEAD"}
# This machine, the web container's proxy (`api`) and Open WebUI's alias on the shared network.
LOCAL_HOSTS = ("localhost", "127.0.0.1", "api", "ring-detector-api")


@dataclass(frozen=True)
class Caller:
    role: users.Role
    name: str = ""  # of a person added on Setup


OWNER = Caller("owner")


def user_finder(db: Db) -> users.Find:
    """The session connects only when a person's token or cookie is looked up."""
    return partial(users_db.get, db)


Finder = Annotated[users.Find, Depends(user_finder)]


def session_value(token: str) -> str:
    """The cookie holds a digest, so a leaked cookie does not reveal the API token."""
    return hmac.new(token.encode(), b"ring-session-v1", hashlib.sha256).hexdigest()


def _user_session(api_token: str, user: User) -> str:
    """Keyed with API_TOKEN, so the database alone cannot make one. A new token for the person,
    or removing them, ends it."""
    marked = b"ring-session-v1" + user.uuid.bytes + user.token_hash
    return f"{user.uuid.hex}.{hmac.new(api_token.encode(), marked, hashlib.sha256).hexdigest()}"


def _same(given: str | None, wanted: str) -> bool:
    return given is not None and hmac.compare_digest(given.encode(), wanted.encode())


def _caller(user: User) -> Caller:
    return Caller(cast("users.Role", user.role), user.name)


def from_cookie(request: Request, settings: Settings, find: users.Find) -> Caller | None:
    """Whom this browser is signed in as."""
    if settings.api_token is None:
        return OWNER
    token, cookie = settings.api_token.get_secret_value(), request.cookies.get(COOKIE, "")
    if _same(cookie, session_value(token)):
        return OWNER
    try:
        user = find(UUID(hex=cookie.partition(".")[0]))
    except ValueError:
        return None
    if user is None or not _same(cookie, _user_session(token, user)):
        return None
    return _caller(user)


def sign_in_with(token: str, api_token: str, find: users.Find) -> tuple[Caller, str] | None:
    """Whose token this is and the cookie that keeps them signed in. READ_TOKEN is for programs."""
    if _same(token, api_token):
        return OWNER, session_value(api_token)
    user = users.by_token(token, find)
    if user is None:
        return None
    return _caller(user), _user_session(api_token, user)


def identify(
    request: Request, settings: Settings, find: users.Find, authorization: str | None
) -> Caller | None:
    bearer = authorization[7:] if authorization and authorization[:7] == "Bearer " else None
    if settings.read_token and _same(bearer, settings.read_token.get_secret_value()):
        return Caller("viewer")
    user = users.by_token(bearer, find) if bearer else None
    # A token that only reads holds even beside an owner's cookie.
    if user and user.role == "viewer":
        return _caller(user)
    if settings.api_token and _same(bearer, settings.api_token.get_secret_value()):
        return OWNER
    return _caller(user) if user else from_cookie(request, settings, find)


def require_token(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    find: Finder,
    authorization: Annotated[str | None, Header()] = None,
) -> Caller:
    caller = identify(request, settings, find, authorization)
    if caller is None:
        raise HTTPException(401, "Sign in first", headers={"WWW-Authenticate": "Bearer"})
    if caller.role != "owner" and request.method not in SAFE:
        raise HTTPException(
            403, "You can look, but not change" if caller.name else "This token can only read"
        )
    return caller


def require_owner(caller: Annotated[Caller, Depends(require_token)]) -> None:
    """For what a viewer may not even read."""
    if caller.role != "owner":
        raise HTTPException(403, "Only an owner can do this")


def allowed_hosts(settings: Settings) -> list[str]:
    """The names the API answers to. Any other Host is a DNS rebinding page or a mistake."""
    public = urlsplit(settings.public_url).hostname
    return [*LOCAL_HOSTS, *([public] if public else []), *settings.extra_hosts]


def same_origin(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> None:
    """Refuses changes sent by another website from the owner's browser.

    Sec-Fetch-Site comes only to HTTPS and localhost addresses; over plain HTTP on the LAN the
    Origin that every browser sends with a POST is compared instead. A request with neither comes
    from a program, not a page. OWASP CSRF Prevention Cheat Sheet, "Fetch Metadata headers" and
    "Using Standard Headers to Verify Origin".
    """
    if request.method in SAFE or request.url.path == actions.PATH:
        return  # an alert's button carries its own signed token, not the owner's sign-in
    site = request.headers.get("sec-fetch-site")
    origin = request.headers.get("origin")
    if site is not None:
        allowed = site in ("same-origin", "none")
    elif origin is not None:
        allowed = _from_here(origin, request, settings)
    else:
        allowed = True
    if not allowed:
        raise HTTPException(403, "Cross-site request refused")


def _from_here(origin: str, request: Request, settings: Settings) -> bool:
    """`null` and any other site fail. The web container forwards Host without the port, and a
    page on another port of the same name is the same site to a browser anyway."""
    public = urlsplit(settings.public_url)
    if origin == f"{public.scheme}://{public.netloc}":
        return True
    name = urlsplit(origin).hostname
    return name is not None and name == request.url.hostname
