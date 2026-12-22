"""One token for everything, one that only reads. No token set means a trusted local network."""

from __future__ import annotations

import hashlib
import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request

from ring_detector.config import Settings, get_settings

COOKIE = "ring_session"
SAFE = {"GET", "HEAD"}


def session_value(token: str) -> str:
    """The cookie holds a digest, so a leaked cookie does not reveal the API token."""
    return hmac.new(token.encode(), b"ring-session-v1", hashlib.sha256).hexdigest()


def _same(given: str | None, wanted: str) -> bool:
    return given is not None and hmac.compare_digest(given.encode(), wanted.encode())


def signed_in(request: Request, settings: Settings) -> bool:
    if settings.api_token is None:
        return True
    return _same(request.cookies.get(COOKIE), session_value(settings.api_token.get_secret_value()))


def require_token(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    bearer = authorization[7:] if authorization and authorization[:7] == "Bearer " else None
    if settings.read_token and _same(bearer, settings.read_token.get_secret_value()):
        if request.method not in SAFE:
            raise HTTPException(403, "This token can only read")
        return
    if signed_in(request, settings):
        return
    if settings.api_token and _same(bearer, settings.api_token.get_secret_value()):
        return
    raise HTTPException(401, "Sign in first", headers={"WWW-Authenticate": "Bearer"})


def same_origin(request: Request) -> None:
    """Refuses changes sent by another website from the owner's browser."""
    site = request.headers.get("sec-fetch-site")
    if request.method not in SAFE and site not in (None, "same-origin", "none"):
        raise HTTPException(403, "Cross-site request refused")
