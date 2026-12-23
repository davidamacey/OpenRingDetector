"""What an alert's button does. The signed token in the body is the only credential."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ring_detector.api import schemas
from ring_detector.api.deps import Config, Db, Files
from ring_detector.services import actions
from ring_detector.services.days import now

router = APIRouter(tags=["actions"])


async def _token(request: Request) -> str:
    """The body as it is: ntfy's apps send it with no content type."""
    return (await request.body())[:500].decode("ascii", "replace").strip()


@router.post(
    "/actions",
    responses={
        403: {"model": schemas.Problem, "description": "Not a valid token, or an expired one"},
        404: {"model": schemas.Problem, "description": "The visit or alert is gone"},
        409: {"model": schemas.Problem, "description": "Already used"},
    },
    openapi_extra={
        "requestBody": {"required": True, "content": {"text/plain": {"schema": {"type": "string"}}}}
    },
)
def act(
    token: Annotated[str, Depends(_token)],
    db: Db,
    settings: Config,
    archive: Files,
    response: Response,
) -> schemas.ActionOut:
    """Marks a visit paid, or snoozes an alert for an hour, once per token."""
    try:
        claim = actions.read(settings, token, now())
        actions.run(db, settings, archive, claim)
    except actions.Used as err:
        raise HTTPException(409, str(err)) from err
    except actions.Gone as err:
        raise HTTPException(404, str(err)) from err
    except actions.Refused as err:
        raise HTTPException(403, str(err)) from err
    # The ntfy web app posts from its own address; no cookie counts here, so any may read this.
    response.headers["Access-Control-Allow-Origin"] = "*"
    return schemas.ActionOut(done=claim.kind)
