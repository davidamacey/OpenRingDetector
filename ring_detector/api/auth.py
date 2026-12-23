"""One token for everything, one that only reads. No token set means a trusted local network.

The security model is in docs-site/docs/operations/security.md.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, Header, HTTPException, Request

from ring_detector.config import Settings, get_settings
from ring_detector.services import actions

COOKIE = "ring_session"
SAFE = {"GET", "HEAD"}
# This machine, the web container's proxy (`api`) and Open WebUI's alias on the shared network.
LOCAL_HOSTS = ("localhost", "127.0.0.1", "api", "ring-detector-api")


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
