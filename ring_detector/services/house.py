"""The state of the house, kept up to date: empty, guests or the owner.

Alerts and retention read it with `house_state`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Literal, cast

import httpx
from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import alerts, stays
from ring_detector.db.models import Stay
from ring_detector.services import bookings
from ring_detector.services.days import now
from ring_detector.services.stays import (
    LOOK_BACK,
    Booking,
    Held,
    Source,
    State,
    Verdict,
    resolve,
    stay_ended,
)

log = logging.getLogger(__name__)

STORED = "bookings"  # in the worker's state
KEPT_BOOKINGS = 500
CLIPS = 500  # the newest, which the parked-car rule reads
FETCH_TIMEOUT_S = 20
Ended = Callable[[Session, Stay], None]


@dataclass(frozen=True)
class HouseState:
    state: State
    source: Source
    since: datetime | None
    until: datetime | None  # a booking's check-out


def house_state(db: Session, moment: datetime) -> HouseState:
    """The one way to ask who has the house."""
    row = stays.at(db, moment)
    if row is None or (row.ends_at and row.ends_at <= moment):
        return HouseState("empty", "none", None, None)
    return HouseState(
        cast(State, row.state), cast(Source, row.source), row.starts_at, row.expected_end
    )


def refresh(
    db: Session, settings: Settings, moment: datetime, ended: Ended, *, release: bool = False
) -> None:
    """Applies the rules now. `release` drops a setting by hand."""
    row = stays.open_stay(db)
    held = _held(row)
    if release and held and held.source == "manual":
        held = None
    verdict = resolve(
        held,
        load_bookings(db) if settings.ical_url else [],
        stays.car_looks(db, moment - LOOK_BACK, CLIPS),
        moment,
        misses=settings.departure_misses,
    )
    _move(db, row, verdict, moment, ended)


def set_by_hand(
    db: Session,
    settings: Settings,
    choice: State | Literal["auto"],
    moment: datetime,
    ended: Ended,
) -> None:
    """A state holds until a booking begins or ends; `auto` goes back to the rules at once."""
    if choice == "auto":
        refresh(db, settings, moment, ended, release=True)
    else:
        _move(db, stays.open_stay(db), Verdict(choice, "manual"), moment, ended)


def _held(row: Stay | None) -> Held | None:
    if row is None:
        return None
    return Held(cast(State, row.state), cast(Source, row.source), row.ref, row.starts_at)


def _move(db: Session, row: Stay | None, new: Verdict, moment: datetime, ended: Ended) -> None:
    if row is None and new == Verdict("empty"):
        return  # a new house: nothing to record yet
    if row and (row.state, row.source, row.ref) == (new.state, new.source, new.ref):
        row.expected_end = new.until  # a booking may have been moved
        return
    held = _held(row)
    if row:
        row.ends_at = moment
        db.flush()  # the open row goes before the next one comes
    db.add(
        Stay(
            state=new.state,
            source=new.source,
            ref=new.ref,
            starts_at=moment,
            expected_end=new.until,
        )
    )
    db.flush()
    if row and stay_ended(held, new):
        ended(db, row)


# --- The calendar ---


def read_calendar(settings: Settings) -> list[Booking] | None:
    """The bookings behind ICAL_URL. None: not set up, or not readable now, so keep the last."""
    if settings.ical_url is None:
        return None
    try:
        with httpx.Client(timeout=FETCH_TIMEOUT_S) as client:
            data = bookings.fetch(client, settings.ical_url.get_secret_value())
        return bookings.parse(data, settings.tz)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as err:
        # Only the kind of error: its text holds the link, which is a secret.
        log.warning("The calendar could not be read: %s", type(err).__name__)
        return None


def save_bookings(db: Session, found: list[Booking]) -> None:
    recent = [b for b in found if b.end > now() - timedelta(days=1)][:KEPT_BOOKINGS]
    items = [asdict(b) | {"start": b.start.isoformat(), "end": b.end.isoformat()} for b in recent]
    alerts.set_state(db, STORED, {"items": items})


def load_bookings(db: Session) -> list[Booking]:
    saved = alerts.get_state(db, STORED)
    return [
        Booking(
            datetime.fromisoformat(b["start"]),
            datetime.fromisoformat(b["end"]),
            b["state"],
            b["ref"],
        )
        for b in (saved.value["items"] if saved else [])
    ]
