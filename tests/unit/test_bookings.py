"""Stays read from an iCal calendar, with a fixture file."""

from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import SecretStr

from ring_detector.config import Settings
from ring_detector.services import bookings, house
from ring_detector.services.stays import Booking

HOUSE = ZoneInfo("America/New_York")
FIXTURE = Path("tests/unit/data/bookings.ics")


def utc(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 6, day, hour, minute, tzinfo=UTC)


def test_the_calendar_gives_the_stays_in_order() -> None:
    assert bookings.parse(FIXTURE.read_bytes(), HOUSE) == [
        # An all-day booking: noon on the first day to noon on the check-out day, at the house.
        Booking(utc(1, 16), utc(5, 16), "guests", "all-day@example.com"),
        Booking(utc(10, 20), utc(12, 15), "owner", "timed@example.com"),
        # Times without a zone are the house's.
        Booking(utc(20, 20), utc(22, 14), "guests", "floating@example.com"),
    ]


def test_a_booking_without_an_id_is_told_apart_by_its_start() -> None:
    data = FIXTURE.read_bytes().replace(b"UID:all-day@example.com", b"X-NONE:1")
    assert bookings.parse(data, HOUSE)[0].ref == "20260601T1600Z"


def test_what_is_not_a_calendar_is_refused() -> None:
    with pytest.raises(ValueError, match=r"."):
        bookings.parse(b"<html>Sign in</html>", HOUSE)


def client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler)


def test_the_link_is_read_and_webcal_means_https() -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, content=b"BEGIN:VCALENDAR")

    with client(httpx.MockTransport(answer)) as c:
        assert bookings.fetch(c, "webcal://cal.example.com/a.ics") == b"BEGIN:VCALENDAR"
    assert asked == ["https://cal.example.com/a.ics"]


def test_an_endless_answer_is_refused() -> None:
    big = httpx.MockTransport(lambda _: httpx.Response(200, content=b"x" * 3_000_000))
    with client(big) as c, pytest.raises(ValueError, match="too large"):
        bookings.fetch(c, "https://cal.example.com/a.ics")


def test_an_error_answer_is_raised() -> None:
    gone = httpx.MockTransport(lambda _: httpx.Response(404))
    with client(gone) as c, pytest.raises(httpx.HTTPStatusError):
        bookings.fetch(c, "https://cal.example.com/a.ics")


def test_no_link_means_no_calendar() -> None:
    assert house.read_calendar(Settings(ical_url=None)) is None


def test_an_unreadable_calendar_keeps_the_link_out_of_the_log(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    url = "https://cal.example.com/export.ics?key=private-part"

    def fail(client: httpx.Client, asked: str) -> bytes:
        raise httpx.ConnectError(f"cannot reach {asked}")

    monkeypatch.setattr(bookings, "fetch", fail)
    assert house.read_calendar(Settings(ical_url=SecretStr(url))) is None
    assert "ConnectError" in caplog.text
    assert "private-part" not in caplog.text
