"""The HTTP API. The web app and Open WebUI both use it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ring_detector import __version__
from ring_detector.api import (
    actions,
    activity,
    drawn,
    events,
    explain,
    house,
    settings,
    users,
    wildlife,
)
from ring_detector.api.auth import allowed_hosts, require_owner, require_token, same_origin
from ring_detector.api.deps import Db
from ring_detector.config import get_settings
from ring_detector.db.session import ping

MAX_BODY = 100_000  # nothing here takes more than a few lines of JSON


def refuse_input(_: Request, err: RequestValidationError) -> JSONResponse:
    """FastAPI's own answer repeats what was sent, which can be a password."""
    shown = [{k: e[k] for k in ("type", "loc", "msg")} for e in err.errors()]
    return JSONResponse({"detail": shown}, status_code=422)


def create_app() -> FastAPI:
    app = FastAPI(
        title="OpenRingDetector",
        version=__version__,
        generate_unique_id_function=lambda route: route.name,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        dependencies=[Depends(same_origin)],
    )
    app.exception_handler(RequestValidationError)(refuse_input)
    # DNS rebinding: a page whose name now points here still sends its own name as Host.
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=allowed_hosts(get_settings()), www_redirect=False
    )

    @app.middleware("http")
    async def bounded(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """The body is read before the token is checked, so its size is checked first."""
        size = request.headers.get("content-length", "0")
        if "transfer-encoding" in request.headers or not size.isdigit() or int(size) > MAX_BODY:
            return JSONResponse({"detail": "The request is too large"}, 413)
        return await call_next(request)

    api = APIRouter(prefix="/api")
    api.include_router(settings.open_router)
    api.include_router(actions.router)  # each request carries its own signed token
    routers = (house, events, activity, wildlife, settings, explain, drawn)
    for module in routers:
        api.include_router(module.router, dependencies=[Depends(require_token)])
    api.include_router(users.router, dependencies=[Depends(require_owner)])

    @api.get("/health", tags=["system"])
    def health(db: Db) -> dict[str, str]:
        ping(db)
        return {"status": "ok"}

    app.include_router(api)
    return app
