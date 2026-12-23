"""The owner's choice of describing models: stored in the database, over the .env defaults.

Keys never pass through here or the API: they are read from .env where a client is built, and
only "set" or "not set" is shown. Everything else (order, on or off, model, the local address)
can be changed in the web app and reaches the worker within CACHE_S, without a restart.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import llm
from ring_detector.db.models import LlmProvider
from ring_detector.db.session import session_scope
from ring_detector.services import describe

CACHE_S = 15.0
TEST_TIMEOUT_S = 30.0
RECENT = 5

LABELS = {"local": "Local model", "claude": "Claude", "openai": "ChatGPT"}
KEY_ENV = {"local": "VLM_API_KEY", "claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


class NotSetUp(Exception):
    """It cannot be asked yet: no key in .env, or no local address and model."""


def choices(db: Session, settings: Settings) -> list[describe.Choice]:
    """The .env defaults with the owner's choices over them, in the owner's order."""
    return _merge(describe.defaults(settings), llm.stored(db))


def _merge(base: list[describe.Choice], rows: dict[str, LlmProvider]) -> list[describe.Choice]:
    merged: list[tuple[int, describe.Choice]] = []
    for i, choice in enumerate(base):
        row = rows.get(choice.name)
        if row is None:
            merged.append((len(base) + i, choice))
            continue
        local = choice.name == "local"
        merged.append(
            (
                len(base) + i if row.position is None else row.position,
                replace(
                    choice,
                    enabled=choice.enabled if row.enabled is None else row.enabled,
                    model=row.model or choice.model,
                    url=(row.url or choice.url) if local else "",
                ),
            )
        )
    return [c for _, c in sorted(merged, key=lambda p: p[0])]


def ready(db: Session, settings: Settings) -> list[describe.Choice]:
    """Those the worker asks, in order."""
    return describe.ready(settings, choices(db, settings))


def save(db: Session, settings: Settings, given: list[dict[str, Any]]) -> None:
    """The whole list in its new order. A model or address equal to .env's is stored as null,
    so a later change to .env still counts."""
    base = {c.name: c for c in describe.defaults(settings)}
    rows = []
    for position, choice in enumerate(given):
        default = base[choice["name"]]
        model = (choice.get("model") or "").strip()
        url = (choice.get("url") or "").strip() if choice["name"] == "local" else ""
        rows.append(
            {
                "name": choice["name"],
                "position": position,
                "enabled": choice["enabled"],
                "model": model if model and model != default.model else None,
                "url": url if url and url != default.url else None,
            }
        )
    llm.save(db, rows)


@dataclass(frozen=True)
class View:
    """One provider as the settings page shows it."""

    name: str
    label: str
    enabled: bool
    set_up: bool
    key_set: bool
    key_env: str
    model: str
    default_model: str
    url: str | None
    default_url: str | None
    sends: str
    last_ok_at: datetime | None
    last_latency_ms: int | None
    last_error: str | None
    last_error_at: datetime | None


@dataclass(frozen=True)
class Recent:
    uuid: UUID
    occurred_at: datetime
    model: str
    provider: str | None


def view(db: Session, settings: Settings) -> tuple[list[View], list[Recent]]:
    rows = llm.stored(db)
    base = {c.name: c for c in describe.defaults(settings)}
    shown = []
    for choice in _merge(list(base.values()), rows):
        row = rows.get(choice.name)
        local = choice.name == "local"
        shown.append(
            View(
                name=choice.name,
                label=LABELS[choice.name],
                enabled=choice.enabled,
                set_up=describe.set_up(settings, choice),
                key_set=bool(describe.key(settings, choice.name)),
                key_env=KEY_ENV[choice.name],
                model=choice.model,
                default_model=base[choice.name].model,
                url=choice.url if local else None,
                default_url=base[choice.name].url if local else None,
                sends=_sends(choice),
                last_ok_at=row.last_ok_at if row else None,
                last_latency_ms=row.last_latency_ms if row else None,
                last_error=row.last_error if row else None,
                last_error_at=row.last_error_at if row else None,
            )
        )
    by_model = {v.model: v.name for v in shown}
    recent = [Recent(u, at, by, by_model.get(by)) for u, at, by in llm.recent(db, RECENT)]
    return shown, recent


def _sends(choice: describe.Choice) -> str:
    if choice.name == "local":
        return "The clip's frames go to the model at this address, on your own network"
    company = "Anthropic" if choice.name == "claude" else "OpenAI"
    return f"The clip's frames and the detector's notes leave the house, to {company}"


@dataclass(frozen=True)
class Tried:
    ok: bool
    latency_ms: int
    summary: str | None
    error: str | None


def try_one(settings: Settings, name: str) -> Tried:
    """One small real request with a made-up picture, kept as how it last went.

    No session is held during the request.
    """
    with session_scope() as db:
        choice = next(c for c in choices(db, settings) if c.name == name)
    if not describe.set_up(settings, choice):
        raise NotSetUp(_missing(choice))
    provider = describe.build(settings, choice, TEST_TIMEOUT_S)
    began = time.monotonic()
    summary, error = None, None
    try:
        summary = describe.clean(provider.describe(describe.test_picture(), "a test").summary)
    except describe.DescribeError as err:
        error = describe.plain(err)
    latency_ms = round((time.monotonic() - began) * 1000)
    with session_scope() as db:
        llm.record(db, name, datetime.now(UTC), latency_ms, error)
    return Tried(error is None, latency_ms, summary, error)


def _missing(choice: describe.Choice) -> str:
    if choice.name == "local":
        return "Give the local model's address and model name first"
    return f"Set {KEY_ENV[choice.name]} in .env and restart, then test again"


def record(results: list[tuple[str, float, describe.DescribeError | None]]) -> None:
    """How each provider asked for a clip went, after the asking."""
    if not results:
        return
    now = datetime.now(UTC)
    with session_scope() as db:
        for name, seconds, err in results:
            llm.record(db, name, now, round(seconds * 1000), describe.plain(err) if err else None)


class Chain:
    """The providers to ask, read from the database at most every CACHE_S."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._found: list[describe.Choice] | None = None
        self._providers: list[describe.Provider] = []
        self._read_at = -CACHE_S

    def __call__(self) -> list[describe.Provider]:
        if time.monotonic() - self._read_at >= CACHE_S:
            with session_scope() as db:
                found = ready(db, self._settings)
            if found != self._found:
                self._providers = [describe.build(self._settings, c) for c in found]
                self._found = found
            self._read_at = time.monotonic()
        return self._providers
