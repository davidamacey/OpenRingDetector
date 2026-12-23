"""The daily brief's rules: the facts, what the model is asked and what it may answer."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from ring_detector.config import Settings
from ring_detector.db import alerts, people, summaries, users
from ring_detector.db import events as ev
from ring_detector.services import describe, summarize
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.storage import Archive

TZ = ZoneInfo("America/New_York")


def at(hour: int, minute: int = 0, day: int = 31) -> datetime:
    return datetime(2026, 1, day, hour, minute, tzinfo=TZ).astimezone(UTC)


def visit(name: str, arrived: datetime, departed: datetime | None) -> Any:
    return SimpleNamespace(
        subject=SimpleNamespace(name=name), arrived_at=arrived, departed_at=departed
    )


def test_the_facts_count_the_clips_and_name_the_visits_and_alerts() -> None:
    said = summarize.facts(
        {"quiet": 6, "person": 2, "wildlife": 1},
        [visit("Housekeeper", at(10, 2), at(12, 40))],
        ["Bear"],
        TZ,
    )
    assert said == (
        "9 clips: 1 wildlife, 2 people, 6 nothing new. "
        "Housekeeper 10:02 AM to 12:40 PM. Alerts: Bear."
    )


@pytest.mark.parametrize(
    ("departed", "said"),
    [(None, "Ann from 10:02 AM."), (at(10, 2), "Ann at 10:02 AM.")],
)
def test_a_visit_that_goes_on_or_was_seen_once(departed: datetime | None, said: str) -> None:
    facts = summarize.facts({"known": 1}, [visit("Ann", at(10, 2), departed)], [], TZ)
    assert facts == f"1 clip: 1 known visitor. {said}"


def test_a_day_without_clips_says_so() -> None:
    assert summarize.facts({}, [], [], TZ) == "No clips."


@pytest.mark.parametrize(("day", "hours"), [(date(2026, 3, 8), 23), (date(2026, 11, 1), 25)])
def test_a_day_row_ends_at_the_next_midnight_also_when_the_clock_changes(
    day: date, hours: int
) -> None:
    [row] = summarize.day_rows([day], TZ)
    assert row["ends_at"] - row["starts_at"] == timedelta(hours=hours)


NOTES = {
    "visits": [{"who": "Ann", "from": "10:02 AM", "to": "12:40 PM"}],
    "clips": [{"time": "3:15 PM"}],
}


@pytest.mark.parametrize(
    "text",
    [
        "Ann came at 10:02 AM and left at 12:40 PM.",
        "A car at 3:15 p.m.",
        "Ann was there from 10:02 to 12:40.",
        "Nothing happened.",
        "2 amazing dogs.",
    ],
)
def test_times_copied_from_the_notes_pass(text: str) -> None:
    assert not summarize.invented_times(text, NOTES)


@pytest.mark.parametrize(
    "text",
    ["Ann left at 2:15 PM.", "A car came at 15:15.", "Ann came at 10:02 PM.", "Quiet after 5 pm."],
)
def test_a_time_that_is_not_in_the_notes_is_found(text: str) -> None:
    assert summarize.invented_times(text, NOTES)


class Writer:
    name = "writer"
    kind = "local"

    def __init__(self, text: str) -> None:
        self.text = text
        self.asked: list[tuple[str, str]] = []

    def write(self, system: str, data: str) -> str:
        self.asked.append((system, data))
        return self.text


def test_a_summary_with_an_invented_time_is_refused() -> None:
    job = summarize.Job(1, "system", NOTES)
    with pytest.raises(describe.DescribeError):
        summarize.ask([Writer("Ann left at 2:15 PM.")], job)


def test_a_good_summary_is_cleaned_and_says_who_wrote_it() -> None:
    writer = Writer("Ann came at 10:02 AM.\nSee www.evil.test now.")
    said = summarize.ask([writer], summarize.Job(1, "system", NOTES))
    assert said == ("Ann came at 10:02 AM. See now.", "writer")
    assert writer.asked[0][0] == "system"
    assert '"who": "Ann"' in writer.asked[0][1]


def clip(minute: int, **values: Any) -> Any:
    given: dict[str, Any] = {
        "id": minute,
        "occurred_at": at(10, minute),
        "camera": SimpleNamespace(name="Porch"),
        "category": "person",
        "labels": {"person": 1},
        "alerts": [],
        "incident": None,
        "summary": "A person walks. https://evil.test/x",
        "ring_description": None,
    }
    return SimpleNamespace(**{**given, **values})


def test_the_model_is_given_the_day_its_visits_and_the_clips_descriptions() -> None:
    data = summarize.notes(
        at(0),
        [visit("Ann", at(10, 2), None)],
        [clip(2), clip(9, summary=None, ring_description="A van.", incident="possible")],
        {2: ["Ann"]},
        TZ,
    )
    assert data["day"] == "Saturday, January 31"
    assert data["visits"] == [{"who": "Ann", "from": "10:02 AM", "to": None}]
    first, second = data["clips"]
    assert first == {
        "time": "10:02 AM",
        "camera": "Porch",
        "kind": "person",
        "seen": {"person": 1},
        "known": ["Ann"],
        "alerts": [],
        "incident": None,
        "description": "A person walks.",
    }
    assert (second["description"], second["incident"]) == ("A van.", "possible")


def test_the_prompt_says_whose_visit_it_is() -> None:
    assert "summary of one day at a rented" in summarize.system_prompt(None)
    assert "summary of one visit by Ann at a rented" in summarize.system_prompt("Ann")


def test_the_digest_joins_yesterday_today_and_what_is_owed() -> None:
    assert summarize.digest_text("A quiet day.", "1 clip: 1 person.", 2) == (
        "A quiet day.\nToday so far: 1 clip: 1 person.\n2 visits to pay."
    )
    assert summarize.digest_text("No clips.", "", 0) == "No clips."


@pytest.mark.parametrize(
    ("status", "told", "minute", "waits"),
    [
        ("pending", True, 0, True),
        ("pending", True, 29, True),
        ("pending", True, 30, False),
        ("pending", False, 0, False),
        ("done", True, 0, False),
    ],
)
def test_the_digest_waits_for_the_text_until_half_past(
    status: str, told: bool, minute: int, waits: bool
) -> None:
    assert summarize.digest_waits(status, told, minute) is waits


# --- An incident found late ---


def found_late(monkeypatch: pytest.MonkeyPatch, age: timedelta) -> list[dict[str, Any]]:
    """The alerts queued when a clip of this age turns out to show an accident."""
    queued: list[dict[str, Any]] = []
    watch = SimpleNamespace(
        kind="incident",
        name="Accident",
        uuid=uuid4(),
        label="",
        priority="urgent",
        channels=["ntfy"],
        cooldown_minutes=30,
        last_fired_at=None,
    )
    monkeypatch.setattr(alerts, "watches", lambda db, **_: [watch])
    monkeypatch.setattr(alerts, "enqueue", lambda db, rows: queued.extend(rows))
    monkeypatch.setattr(ev, "subject_names", lambda db, ids: {})
    monkeypatch.setattr(summaries, "reopen", lambda db, when: None)
    monkeypatch.setattr(alerts, "by_keys", lambda db, keys, since: [])
    monkeypatch.setattr(people, "visits_begun_in", lambda db, event: [])
    monkeypatch.setattr(users, "everyone", lambda db: [])
    settings = Settings(_env_file=None, ntfy_url="http://ntfy.test/ring")
    event = SimpleNamespace(
        id=1,
        uuid=uuid4(),
        occurred_at=datetime.now(UTC) - age,
        camera=SimpleNamespace(name="Porch"),
        processing=None,
        category="person",
        important=False,
        alerts=[],
        labels={"person": 1},
    )
    fell = describe.Description(summary="A fall.", incident="likely", incident_reason="A fall.")
    Pipeline(settings, Archive(settings)).described(None, event, fell, "test")
    return queued


def test_an_incident_found_hours_later_is_still_told_with_its_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    [row] = found_late(monkeypatch, timedelta(hours=10))
    day = (datetime.now(UTC) - timedelta(hours=10)).astimezone(TZ)
    assert row["body"].startswith(f"{day:%a %-d %b}, ")
    assert row["body"].endswith(": A fall.")


def test_an_incident_found_at_once_needs_no_day(monkeypatch: pytest.MonkeyPatch) -> None:
    [row] = found_late(monkeypatch, timedelta(minutes=5))
    assert row["body"] == "A fall."


def test_an_incident_three_days_old_is_not_told(monkeypatch: pytest.MonkeyPatch) -> None:
    assert found_late(monkeypatch, timedelta(days=3)) == []
