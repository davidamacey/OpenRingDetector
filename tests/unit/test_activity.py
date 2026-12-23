"""Days at the house, and what an event is called."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from ring_detector.api.present import headline
from ring_detector.db.models import Event
from ring_detector.services.days import day_bounds

HOUSE = ZoneInfo("America/New_York")


@pytest.mark.parametrize(
    ("day", "starts", "hours"),
    [
        (date(2026, 3, 7), datetime(2026, 3, 7, 5, tzinfo=UTC), 24),
        (date(2026, 3, 8), datetime(2026, 3, 8, 5, tzinfo=UTC), 23),  # the clocks go forward
        (date(2026, 11, 1), datetime(2026, 11, 1, 4, tzinfo=UTC), 25),  # and back
    ],
)
def test_a_day_lasts_from_midnight_to_midnight_at_the_house(
    day: date, starts: datetime, hours: int
) -> None:
    since, until = day_bounds(day, HOUSE)
    assert (since, until - since) == (starts, timedelta(hours=hours))
    assert since.utcoffset() == until.utcoffset() == timedelta(0)


# The same cases as the web app's headline of an event (frontend/src/lib/events.ts).
@pytest.mark.parametrize(
    ("event", "names", "called"),
    [
        ({"category": "incident", "incident": "likely"}, [], "Likely accident or damage"),
        ({"category": "incident", "incident": "possible"}, [], "Possible accident or damage"),
        ({"category": "known", "labels": {"car": 1}}, ["Ann", "Bo"], "Ann and Bo"),
        ({"category": "wildlife", "labels": {"bear": 1}}, [], "1 bear"),
        ({"labels": {"car": 1, "person": 2}}, [], "Nothing new (2 people, 1 car parked)"),
        ({"category": "vehicle", "labels": {"bus": 2, "deer": 2}}, [], "2 buses, 2 deer"),
        ({}, [], "Motion only"),
        ({"kind": "ding"}, [], "Doorbell"),
        ({"alerts": ["Snow", "Ice"]}, [], "Snow and Ice"),
    ],
)
def test_an_event_is_called_what_the_web_app_calls_it(
    event: dict[str, object], names: list[str], called: str
) -> None:
    given = {"kind": "motion", "category": "quiet", "labels": {}, "alerts": []} | event
    assert headline(Event(**given), names) == called
