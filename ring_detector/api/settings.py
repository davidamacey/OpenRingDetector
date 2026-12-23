"""Alerts, channels and the state of the system."""

from __future__ import annotations

import logging
from typing import Annotated
from uuid import UUID

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, Response
from sqlalchemy.exc import IntegrityError

from ring_detector import __version__
from ring_detector.api import present, schemas
from ring_detector.api.auth import COOKIE, session_value, signed_in
from ring_detector.api.deps import Config, Db, SignInLimit, Text, found
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.db.models import Watch
from ring_detector.services import describe, notify, pipeline, ring_sign_in, status

log = logging.getLogger(__name__)
router = APIRouter()
open_router = APIRouter(tags=["session"])

TRY_FRAMES = 3000
SCENE_QUESTION = ("kind", "prompt", "contrast", "threshold")


@open_router.get("/session")
def session(request: Request, settings: Config) -> schemas.SessionOut:
    return schemas.SessionOut(
        required=settings.api_token is not None, signed_in=signed_in(request, settings)
    )


@open_router.post("/session")
def sign_in(
    given: schemas.SessionIn, request: Request, response: Response, settings: Config
) -> schemas.SessionOut:
    if settings.api_token is None:
        return schemas.SessionOut(required=False, signed_in=True)
    wanted = session_value(settings.api_token.get_secret_value())
    if session_value(given.token.strip()) != wanted:
        raise HTTPException(401, "That is not the token")
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(
        COOKIE, wanted, max_age=90 * 86400, httponly=True, samesite="lax", secure=secure
    )
    return schemas.SessionOut(required=True, signed_in=True)


@open_router.delete("/session", status_code=204)
def sign_out(response: Response) -> None:
    response.delete_cookie(COOKIE)


# --- Watches ---


@router.get("/watches", tags=["alerts"])
def list_watches(db: Db) -> list[schemas.WatchOut]:
    return [schemas.WatchOut.model_validate(w) for w in alerts.watches(db)]


@router.post("/watches", status_code=201, tags=["alerts"])
def add_watch(new: schemas.WatchEdit, db: Db) -> schemas.WatchOut:
    _check(new)
    return _save(db, Watch(**new.model_dump()))


@router.put("/watches/{uuid}", tags=["alerts"])
def edit_watch(uuid: UUID, edit: schemas.WatchEdit, db: Db) -> schemas.WatchOut:
    _check(edit)
    watch = found(alerts.get_watch(db, uuid), "alert", uuid)
    values = edit.model_dump()
    # "True now" belongs to the old question; the new one starts from false.
    if any(values[k] != getattr(watch, k) for k in SCENE_QUESTION):
        watch.scene_on = False
    for key, value in values.items():
        setattr(watch, key, value)
    return _save(db, watch)


@router.delete("/watches/{uuid}", status_code=204, tags=["alerts"])
def delete_watch(uuid: UUID, db: Db) -> None:
    db.delete(found(alerts.get_watch(db, uuid), "alert", uuid))


@router.post("/watches/try", tags=["alerts"])
def try_watch(given: schemas.WatchTry, db: Db, text: Text) -> list[schemas.WatchTryHit]:
    """How the words score on recent clips, best first, to choose a threshold before saving."""
    texts = pipeline.watch_texts(Watch(**given.model_dump()), text())
    frames: dict[int, list[np.ndarray]] = {}
    for event_id, vector in ev.recent_vectors(db, TRY_FRAMES, crops=given.kind == "object"):
        frames.setdefault(event_id, []).append(vector)
    score = pipeline.scene_score if given.kind == "scene" else pipeline.thing_score
    scored = [(score(np.stack(v), texts), event_id) for event_id, v in frames.items()]
    best = sorted(scored, reverse=True)[:12]
    rows = ev.events_by_id(db, [i for _, i in best])
    shown = present.events(db, [rows[i] for _, i in best])
    return [schemas.WatchTryHit(score=s, event=e) for (s, _), e in zip(best, shown, strict=True)]


def _check(watch: schemas.WatchEdit) -> None:
    if watch.kind == "scene" and not watch.prompt:
        raise HTTPException(422, "Describe what the picture should show")
    if watch.kind == "object" and not (watch.label or watch.prompt):
        raise HTTPException(422, "Say what to look for")


def _save(db: Db, watch: Watch) -> schemas.WatchOut:
    db.add(watch)
    try:
        db.flush()
    except IntegrityError as err:
        raise HTTPException(409, f"There is already an alert called {watch.name}") from err
    db.refresh(watch)
    return schemas.WatchOut.model_validate(watch)


# --- Channels ---


@router.get("/notifications", tags=["alerts"])
def list_notifications(
    db: Db, limit: Annotated[int, Query(ge=1, le=100)] = 30
) -> list[schemas.NotificationOut]:
    return [schemas.NotificationOut.model_validate(n) for n in alerts.notifications(db, limit)]


@router.post("/notifications/test", tags=["alerts"])
def send_test(settings: Config) -> schemas.Sent:
    """Sends a test on every channel now, and says what went wrong."""
    message = notify.Message(
        "Test from OpenRingDetector",
        "If you can read this, alerts reach you.",
        tags="white_check_mark",
        link=settings.public_url,
    )
    result = schemas.Sent(sent=[], errors={})
    for channel in notify.channels(settings):
        try:
            notify.send(settings, channel, message)
            result.sent.append(channel)
        except notify.SendError as err:
            result.errors[channel] = str(err)
    return result


# --- System ---


@router.get("/system", tags=["system"])
def system(db: Db, settings: Config) -> schemas.SystemOut:
    return schemas.SystemOut(
        version=__version__,
        ring=status.ring_step(db, settings),
        checks=[schemas.CheckOut(**vars(c)) for c in status.checks(db, settings)],
        clip_bytes=ev.clip_bytes(db),
        clip_limit_bytes=int(settings.archive_max_gb * 1e9),
        disk_free_bytes=status.disk_free(settings),
        waiting=ev.pending_count(db),
        backlog=schemas.BacklogOut(**vars(found)) if (found := status.backlog(db)) else None,
        keep_routine_days=settings.keep_routine_days,
        keep_important_days=settings.keep_important_days,
        describer=" then ".join(p.name for p in describe.providers(settings)),
        timezone=settings.timezone,
        public_url=settings.public_url,
    )


@router.post(
    "/ring/sign-in",
    tags=["system"],
    responses={
        400: {"model": schemas.Problem, "description": "Wrong email, password or code"},
        403: {"model": schemas.Problem, "description": "Not allowed with this token, or without"},
        429: {"model": schemas.Problem, "description": "Too many tries; see Retry-After"},
        500: {"model": schemas.Problem, "description": "The sign-in could not be saved"},
        503: {"model": schemas.Problem, "description": "Ring cannot be reached"},
    },
)
def sign_in_to_ring(
    given: schemas.RingSignInIn, settings: Config, limit: SignInLimit
) -> schemas.RingSignInOut:
    """Signs in to the owner's Ring account. The password and the code go to Ring and are not kept.

    Call it with the email and the password. If the answer is `code_needed`, Ring has sent a code:
    call it again with all three. Without API_TOKEN it only works while no sign-in is working.
    """
    try:
        outcome = ring_sign_in.sign_in(
            settings,
            limit,
            given.email,
            given.password.get_secret_value(),
            given.code.get_secret_value() if given.code else None,
        )
    except ring_sign_in.Refused as err:
        raise HTTPException(400, str(err)) from err
    except ring_sign_in.NotAllowed as err:
        raise HTTPException(403, str(err)) from err
    except ring_sign_in.TooManyTries as err:
        raise HTTPException(429, str(err), headers={"Retry-After": str(err.wait_s)}) from err
    except ring_sign_in.NotSaved as err:
        raise HTTPException(500, str(err)) from err
    except ring_sign_in.Unreachable as err:
        raise HTTPException(503, str(err)) from err
    return schemas.RingSignInOut(outcome=outcome)
