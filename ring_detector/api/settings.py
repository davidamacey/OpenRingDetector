"""Alerts, channels and the state of the system."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, Response

from ring_detector import __version__
from ring_detector.api import present, schemas
from ring_detector.api.auth import COOKIE, OWNER, Caller, Finder, from_cookie, sign_in_with
from ring_detector.api.deps import Config, Db, SignInLimit, Text, found
from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.services import describers, notify, ring_sign_in, status, watches
from ring_detector.services.days import now

log = logging.getLogger(__name__)
router = APIRouter()
open_router = APIRouter(tags=["session"])


def _session(settings: Settings, caller: Caller | None) -> schemas.SessionOut:
    return schemas.SessionOut(
        required=settings.api_token is not None,
        signed_in=caller is not None,
        role=caller.role if caller else None,
        name=caller.name if caller else "",
    )


@open_router.get("/session")
def session(request: Request, settings: Config, find: Finder) -> schemas.SessionOut:
    return _session(settings, from_cookie(request, settings, find))


@open_router.post("/session")
def sign_in(
    given: schemas.SessionIn,
    request: Request,
    response: Response,
    settings: Config,
    find: Finder,
) -> schemas.SessionOut:
    """Takes API_TOKEN or a person's own token."""
    if settings.api_token is None:
        return _session(settings, OWNER)
    taken = sign_in_with(given.token.strip(), settings.api_token.get_secret_value(), find)
    if taken is None:
        raise HTTPException(401, "That is not the token")
    caller, cookie = taken
    secure = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(
        COOKIE, cookie, max_age=90 * 86400, httponly=True, samesite="lax", secure=secure
    )
    return _session(settings, caller)


@open_router.delete("/session", status_code=204)
def sign_out(response: Response) -> None:
    response.delete_cookie(COOKIE)


# --- Watches ---


@router.get("/watches", tags=["alerts"])
def list_watches(db: Db) -> list[schemas.WatchOut]:
    return [schemas.WatchOut.model_validate(w) for w in alerts.watches(db)]


@router.post("/watches", status_code=201, tags=["alerts"])
def add_watch(new: schemas.WatchEdit, db: Db) -> schemas.WatchOut:
    with _refusals():
        watch = watches.add(db, new.model_dump())
    return schemas.WatchOut.model_validate(watch)


@router.put("/watches/{uuid}", tags=["alerts"])
def edit_watch(uuid: UUID, edit: schemas.WatchEdit, db: Db) -> schemas.WatchOut:
    watch = found(alerts.get_watch(db, uuid), "alert", uuid)
    with _refusals():
        watch = watches.edit(db, watch, edit.model_dump())
    return schemas.WatchOut.model_validate(watch)


@router.delete("/watches/{uuid}", status_code=204, tags=["alerts"])
def delete_watch(uuid: UUID, db: Db) -> None:
    watches.delete(db, found(alerts.get_watch(db, uuid), "alert", uuid))


@router.post("/watches/try", tags=["alerts"])
def try_watch(given: schemas.WatchTry, db: Db, text: Text) -> list[schemas.WatchTryHit]:
    """How the words score on recent clips, best first, to choose a threshold before saving."""
    hits = watches.try_words(db, given.model_dump(), text())
    shown = present.events(db, [e for _, e in hits])
    return [schemas.WatchTryHit(score=s, event=e) for (s, _), e in zip(hits, shown, strict=True)]


@contextlib.contextmanager
def _refusals() -> Iterator[None]:
    try:
        yield
    except watches.Incomplete as err:
        raise HTTPException(422, str(err)) from err
    except watches.NameTaken as err:
        raise HTTPException(409, str(err)) from err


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
        waiting=status.due_count(db),
        backlog=schemas.BacklogOut(**vars(found)) if (found := status.backlog(db)) else None,
        keep_routine_days=settings.keep_routine_days,
        keep_important_days=settings.keep_important_days,
        describer=" then ".join(c.model for c in describers.ready(db, settings)),
        describer_state=status.describer_state(db, settings),
        describe_waiting=ev.describe_waiting(db),
        undescribed=ev.undescribed(db, now() - status.DESCRIBE_BACK),
        timezone=settings.timezone,
        public_url=settings.public_url,
    )


# --- Describing models ---


@router.get("/llm-providers", tags=["system"])
def llm_providers(db: Db, settings: Config) -> schemas.LlmProvidersOut:
    """The describing models in the order they are asked, and who wrote the newest descriptions."""
    shown, recent = describers.view(db, settings)
    return schemas.LlmProvidersOut(
        providers=[schemas.LlmProviderOut.model_validate(v) for v in shown],
        recent=[schemas.RecentDescriptionOut.model_validate(r) for r in recent],
    )


@router.put("/llm-providers", tags=["system"])
def save_llm_providers(
    edit: schemas.LlmProvidersEdit, db: Db, settings: Config
) -> schemas.LlmProvidersOut:
    """Order, on or off, model and local address. The worker uses them within 15 s. Keys stay
    in .env and are refused here."""
    describers.save(db, settings, [p.model_dump(mode="json") for p in edit.providers])
    db.flush()
    return llm_providers(db, settings)


@router.post(
    "/llm-providers/{name}/test",
    tags=["system"],
    responses={409: {"model": schemas.Problem, "description": "Not set up yet"}},
)
def test_llm_provider(name: schemas.ProviderName, settings: Config) -> schemas.LlmTestOut:
    """One small real request with a made-up 64 px picture, 30 s at most. No camera picture is
    sent. A failure is an answer here, not an error: `ok` is false and `error` says why."""
    try:
        tried = describers.try_one(settings, name)
    except describers.NotSetUp as err:
        raise HTTPException(409, str(err)) from err
    return schemas.LlmTestOut(**vars(tried))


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
