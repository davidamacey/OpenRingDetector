"""The buttons of an alert: what each may do, signed so that no sign-in is needed.

A token names one thing to do to one row until it expires, and works once. It is signed with a key
made from API_TOKEN, so without one there are no buttons, and a new one voids the old ones.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, cast
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import actions as used
from ring_detector.db import alerts, people
from ring_detector.services import notify, visit_edits
from ring_detector.services.days import now
from ring_detector.services.storage import Archive

PATH = "/api/actions"
SNOOZE = timedelta(hours=1)
Kind = Literal["paid", "snooze"]
# The button's words, and how long it works: a payment is often made days after the alert.
KINDS: dict[Kind, tuple[str, timedelta]] = {
    "paid": ("Mark paid", timedelta(days=7)),
    "snooze": ("Snooze 1 h", timedelta(days=1)),
}


class Refused(Exception):
    """The token is not one of ours, or no longer works."""


class Used(Refused):
    """Its one use is spent."""


class Gone(Refused):
    """What it was about was deleted."""


@dataclass(frozen=True)
class Claim:
    kind: Kind
    target: UUID
    token: UUID
    expires: datetime


def _sign(settings: Settings, payload: str) -> str:
    secret = (settings.api_token.get_secret_value() if settings.api_token else "").strip().encode()
    if not secret:
        raise Refused("Buttons need API_TOKEN to be set")
    key = hmac.new(secret, b"ring-action-v1", hashlib.sha256).digest()
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()


def sign(settings: Settings, kind: Kind, target: UUID, at: datetime) -> str:
    expires = int((at + KINDS[kind][1]).timestamp())
    payload = f"v1.{kind}.{target.hex}.{expires}.{uuid4().hex}"
    return f"{payload}.{_sign(settings, payload)}"


def read(settings: Settings, token: str, at: datetime) -> Claim:
    """What a token allows. The signature is checked first; nothing else of it is believed."""
    payload, _, signature = token.rpartition(".")
    wrong = Refused("This button is not valid")
    if not token.isascii() or not hmac.compare_digest(signature, _sign(settings, payload)):
        raise wrong
    _, kind, target, expires, unique = payload.split(".")
    if kind not in KINDS:
        raise wrong
    claim = Claim(
        kind,
        UUID(target),
        UUID(unique),
        datetime.fromtimestamp(int(expires), UTC),
    )
    if at >= claim.expires:
        raise Refused("This button has expired")
    return claim


def buttons(settings: Settings, listed: list[str], at: datetime) -> tuple[notify.Button, ...]:
    """The buttons of an alert that goes out now, from its "kind:uuid" entries.

    None without API_TOKEN to sign with, or without an https PUBLIC_URL the phone can reach."""
    public = settings.public_url.rstrip("/")
    if settings.api_token is None or not public.startswith("https://"):
        return ()
    made = []
    for entry in listed:
        kind, _, target = entry.partition(":")
        token = sign(settings, cast(Kind, kind), UUID(target), at)
        made.append(notify.Button(KINDS[cast(Kind, kind)][0], public + PATH, token))
    return tuple(made)


def run(db: Session, settings: Settings, archive: Archive, claim: Claim) -> None:
    """Does what the token allows, once. A refusal rolls the use back with the rest."""
    if not used.use(db, claim.token, claim.expires):
        raise Used("This button was already used")
    if claim.kind == "paid":
        visit = people.get_visit(db, claim.target)
        if visit is None:
            raise Gone("That visit is no longer there")
        if visit.paid_at is None:
            visit_edits.edit(
                db, settings, archive, visit, departed=None, notes=None, amount=None, paid=True
            )
    else:
        watch = alerts.get_watch(db, claim.target)
        if watch is None:
            raise Gone("That alert is no longer there")
        watch.snoozed_until = now() + SNOOZE
