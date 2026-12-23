"""The HTTP API. The web app and Open WebUI both use it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import text

from ring_detector import __version__
from ring_detector.api import events, house, settings
from ring_detector.api.auth import require_token, same_origin
from ring_detector.api.deps import Db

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
    for router in (house.router, events.router, settings.router):
        api.include_router(router, dependencies=[Depends(require_token)])

    @api.get("/health", tags=["system"])
    def health(db: Db) -> dict[str, str]:
        db.execute(text("SELECT 1"))
        return {"status": "ok"}

    app.include_router(api)
    return app
