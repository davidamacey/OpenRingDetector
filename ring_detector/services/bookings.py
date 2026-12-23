"""Stays from an iCal calendar, such as a booking site's export link."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, time
from typing import cast
from zoneinfo import ZoneInfo

import httpx
from icalendar import Calendar, Event

from ring_detector.services.stays import Booking, State

log = logging.getLogger(__name__)

MAX_BYTES = 2_000_000
NOON = time(12)  # an all-day booking has no hours: check-in and check-out are taken as noon


def parse(data: bytes, tz: ZoneInfo) -> list[Booking]:
    """Oldest first. Cancelled and unreadable entries are left out; a repeating one counts once.

    https://icalendar.readthedocs.io/en/stable/how-to/usage.html
    """
    found = []
    for event in cast("list[Event]", Calendar.from_ical(data).walk("VEVENT")):
        if str(event.get("status", "")).upper() == "CANCELLED":
            continue
        try:
            start, end = _moment(event.start, tz), _moment(event.end, tz)
        except ValueError as err:  # no start, or an end that does not fit it
            log.warning("A calendar entry was left out: %s", type(err).__name__)
            continue
        if end <= start:
            continue
        state: State = "owner" if "owner" in str(event.get("summary", "")).lower() else "guests"
        # The id, not the dates: a booking moved during the stay is no check-out.
        ref = str(event.get("uid") or f"{start:%Y%m%dT%H%MZ}")
        found.append(Booking(start, end, state, ref))
    return sorted(found, key=lambda b: (b.start, b.ref))


def fetch(client: httpx.Client, url: str) -> bytes:
    """The calendar behind the link, up to a size no booking calendar reaches."""
    url = url.replace("webcal://", "https://", 1)
    data = bytearray()
    with client.stream("GET", url, follow_redirects=True) as answer:
        answer.raise_for_status()
        for chunk in answer.iter_bytes():
            data += chunk
            if len(data) > MAX_BYTES:
                raise ValueError("The calendar is too large")
    return bytes(data)


def _moment(value: date | datetime, tz: ZoneInfo) -> datetime:
    """In UTC. A time without a zone is the house's."""
    if not isinstance(value, datetime):
        value = datetime.combine(value, NOON, tz)
    elif value.tzinfo is None:
        value = value.replace(tzinfo=tz)
    return value.astimezone(UTC)
