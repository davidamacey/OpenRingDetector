"""Days and visits told: the rows, when they are written and what the morning alert says."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ring_detector import worker as module
from ring_detector.config import Settings
from ring_detector.db import alerts, people, summaries
from ring_detector.db.models import Event, Notification, Subject, Summary, Visit
from ring_detector.db.session import session_scope
from ring_detector.services import summarize, visit_edits
from ring_detector.services.describe import DescribeError, Description, Unavailable
from ring_detector.services.pipeline import Pipeline
from ring_detector.worker import Worker

from .conftest import clip, thing, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]
TZ = ZoneInfo("America/New_York")


def noon(days_ago: int = 1) -> datetime:
    """Noon at the house on a finished day."""
    day = datetime.now(TZ).date() - timedelta(days=days_ago)
    return datetime.combine(day, time(12), TZ).astimezone(UTC)


class Writer:
    kind, name = "local", "writer"

    def __init__(self) -> None:
        self.trouble: Exception | None = None
        self.text = "A person walked by."
        self.asked: list[tuple[str, str]] = []
        self.meanwhile: Callable[[], object] | None = None

    def write(self, system: str, data: str) -> str:
        self.asked.append((system, data))
        if self.meanwhile:
            self.meanwhile()
        if self.trouble:
            raise self.trouble
        return self.text


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, config: Settings) -> Worker:
    monkeypatch.setattr(module, "Analyzer", lambda settings: None)  # no model is needed here
    return Worker(config)


@pytest.fixture
def writer(worker: Worker) -> Writer:
    writer = Writer()
    worker._chain = lambda: [writer]
    return writer


def prepare(settings: Settings) -> None:
    with session_scope() as db:
        summarize.prepare(db, settings, datetime.now(UTC))


def day_rows() -> list[Summary]:
    with session_scope() as db:
        query = select(Summary).where(Summary.day.is_not(None)).order_by(Summary.day)
        return list(db.scalars(query))


def walk(happen: Happen, db: Session, days_ago: int = 1, minutes: float = 0) -> Event:
    return happen(db, minutes, clip([thing("person")]), at=noon(days_ago))


def test_a_day_with_waiting_clips_is_not_written_then_written_once(
    worker: Worker, writer: Writer, happen: Happen, config: Settings
) -> None:
    with session_scope() as db:
        walk(happen, db).describe_status = "pending"
    prepare(config)
    assert [r.facts for r in day_rows()] == ["1 clip: 1 person."]
    assert not worker._summarize()
    assert writer.asked == []
    with session_scope() as db:
        event = db.scalars(select(Event)).one()
        walked = Description(summary="A person walks.", incident="none", incident_reason="")
        Pipeline(config, worker._archive).described(db, event, walked, "test")
    assert worker._summarize()
    assert not worker._summarize()
    [row] = day_rows()
    assert (row.status, row.text, row.written_by) == ("done", "A person walked by.", "writer")
    assert "A person walks." in writer.asked[0][1]


def test_a_late_clip_reopens_its_day_and_no_other(
    worker: Worker, writer: Writer, happen: Happen, config: Settings
) -> None:
    with session_scope() as db:
        walk(happen, db, 1)
        walk(happen, db, 2)
    prepare(config)
    assert worker._summarize()
    assert worker._summarize()
    with session_scope() as db:
        walk(happen, db, 2, minutes=10)
    before, last = day_rows()
    assert (before.status, before.text) == ("pending", "A person walked by.")
    assert last.status == "done"


def test_a_clip_that_comes_while_the_model_writes_is_not_lost(
    worker: Worker, writer: Writer, happen: Happen, config: Settings
) -> None:
    with session_scope() as db:
        walk(happen, db)
    prepare(config)

    def arrive() -> None:
        with session_scope() as db:
            walk(happen, db, minutes=10)

    writer.meanwhile = arrive
    assert worker._summarize()
    [row] = day_rows()
    assert (row.status, row.text) == ("pending", "A person walked by.")


def test_three_bad_answers_leave_the_facts(
    worker: Worker, writer: Writer, happen: Happen, config: Settings
) -> None:
    with session_scope() as db:
        walk(happen, db)
    prepare(config)
    writer.trouble = DescribeError("broken")
    for _ in range(5):
        worker._summarize()
    assert len(writer.asked) == summarize.MAX_ANSWERS
    [row] = day_rows()
    assert (row.status, row.text, row.facts) == ("done", None, "1 clip: 1 person.")


def test_a_model_that_is_away_costs_the_summary_no_try(
    worker: Worker, writer: Writer, happen: Happen, config: Settings
) -> None:
    with session_scope() as db:
        walk(happen, db)
    prepare(config)
    writer.trouble = Unavailable("connection refused")
    assert not worker._summarize()
    assert not worker._summarize()  # it rests a minute
    assert len(writer.asked) == 1
    [row] = day_rows()
    assert (row.status, row.attempts) == ("pending", 0)
    with session_scope() as db:
        state = alerts.get_state(db, "describer")
        assert state
        assert state.value["state"] == "waiting"


@pytest.mark.parametrize("things", [[], [thing("person")]])
def test_without_a_model_or_anything_to_tell_the_facts_stand(
    worker: Worker, happen: Happen, config: Settings, things: list[Any]
) -> None:
    worker._chain = list
    with session_scope() as db:
        happen(db, 0, clip(things), at=noon())
    prepare(config)
    assert worker._summarize()
    [row] = day_rows()
    assert (row.status, row.text) == ("done", None)


def test_a_visit_is_told_and_deleting_it_removes_that_and_reopens_its_day(
    worker: Worker, happen: Happen, config: Settings
) -> None:
    worker._chain = list
    with session_scope() as db:
        her = Subject(name="Ann", kind="vehicle")
        db.add(her)
        db.flush()
        here = [vehicle(subject=her.id)]
        happen(db, 0, clip(here, here))
        happen(db, 60, clip(here, here, [], []))
    with session_scope() as db:
        visit = db.scalars(select(Visit)).one()
        row = db.scalars(select(Summary).where(Summary.visit_id == visit.id)).one()
        assert (row.starts_at, row.ends_at) == (
            visit.arrived_at,
            visit.departed_at + summarize.VISIT_TAIL,
        )
        day = visit.arrived_at.astimezone(TZ).date()
        starts = datetime.combine(day, time(), TZ)
        summaries.add(
            db, [{"day": day, "starts_at": starts, "ends_at": starts + timedelta(days=1)}]
        )
        db.scalars(select(Summary).where(Summary.day == day)).one().status = "done"
    with session_scope() as db:
        visit = people.visits(db)[0]
        visit_edits.delete(db, visit)
    with session_scope() as db:
        assert [(r.day, r.status) for r in db.scalars(select(Summary))] == [(day, "pending")]


def digests() -> list[str]:
    with session_scope() as db:
        query = select(Notification.body).where(Notification.dedupe_key.like("digest:%"))
        return list(db.scalars(query))


def morning(minute: int) -> datetime:
    day = datetime.now(TZ).date()
    return datetime.combine(day, time(8, minute), TZ).astimezone(UTC)


def test_the_digest_waits_for_the_text_and_is_sent_once(
    worker: Worker, writer: Writer, happen: Happen, config: Settings
) -> None:
    with session_scope() as db:
        walk(happen, db)
    prepare(config)
    pipeline = Pipeline(
        config.model_copy(update={"vlm_url": "http://llm.test", "vlm_model": "m"}), worker._archive
    )
    with session_scope() as db:
        pipeline.digest(db, morning(5))
    assert digests() == []
    assert worker._summarize()
    with session_scope() as db:
        pipeline.digest(db, morning(10))
        pipeline.digest(db, morning(15))
    [body] = digests()
    assert body.startswith("A person walked by.")
    with session_scope() as db:
        assert db.scalars(select(Notification.title)).all()[-1] == "Yesterday at the house"


def test_the_digest_gives_up_on_the_text_at_half_past(
    happen: Happen, config: Settings, worker: Worker
) -> None:
    with session_scope() as db:
        walk(happen, db)
    prepare(config)
    pipeline = Pipeline(
        config.model_copy(update={"vlm_url": "http://llm.test", "vlm_model": "m"}), worker._archive
    )
    with session_scope() as db:
        pipeline.digest(db, morning(30))
    assert digests() == ["1 clip: 1 person."]


@pytest.mark.parametrize(("hours", "told"), [(10, 1), (72, 0)])
def test_an_incident_found_late(
    happen: Happen, config: Settings, worker: Worker, hours: int, told: int
) -> None:
    with session_scope() as db:
        at = datetime.now(UTC) - timedelta(hours=hours)
        event = happen(db, 0, clip([thing("person")]), at=at)
        fell = Description(summary="A fall.", incident="likely", incident_reason="A fall.")
        Pipeline(config, worker._archive).described(db, event, fell, "test")
        assert len(db.scalars(select(Notification)).all()) == told


def test_the_app_reads_the_days_the_visits_and_what_waits(
    client: TestClient, config: Settings, happen: Happen, worker: Worker, writer: Writer
) -> None:
    with session_scope() as db:
        walk(happen, db)
    prepare(config)
    assert worker._summarize()
    day = (datetime.now(TZ).date() - timedelta(days=1)).isoformat()
    [listed] = client.get("/api/summaries", params={"from": day, "to": day}).json()
    assert (listed["day"], listed["text"]) == (day, "A person walked by.")
    assert "id" not in listed
    assert client.get("/api/overview").json()["summary"] == listed
    system = client.get("/api/system").json()
    assert (system["describer_state"], system["describe_waiting"]) == ("off", 0)
    assert system["undescribed"] == 1
