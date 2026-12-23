"""Alert buttons, the replacing description and the health checks, against the database."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select

from ring_detector.config import Settings
from ring_detector.db import actions as used
from ring_detector.db import events as ev
from ring_detector.db.models import Event, Notification, Subject, Visit, Watch, WorkerState
from ring_detector.db.session import session_scope
from ring_detector.services import actions, health
from ring_detector.services.describe import Description
from ring_detector.services.pipeline import Pipeline

from .conftest import clip, thing, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]
NOW = datetime.now(UTC)


@pytest.fixture
def config(config: Settings) -> Settings:
    return config.model_copy(
        update={"api_token": SecretStr("sesame"), "public_url": "https://ring.test"}
    )


def sent(*columns: str) -> list[tuple[object, ...]]:
    with session_scope() as db:
        rows = db.scalars(select(Notification).order_by(Notification.id))
        return [tuple(getattr(r, c) for c in columns) for r in rows]


def owed_visit(happen: Happen, pipeline: Pipeline) -> UUID:
    with session_scope() as db:
        her = Subject(
            name="Housekeeper", kind="vehicle", pay_on_departure=True, pay_amount=Decimal("150")
        )
        db.add(her)
        db.flush()
        happen(db, 0, clip([vehicle(subject=her.id)]))
        visit = db.scalars(select(Visit)).one()
        pipeline.depart(db, visit, NOW, "manual", None)
        return visit.uuid


def test_mark_paid_works_once_and_without_a_sign_in(
    happen: Happen, pipeline: Pipeline, client: TestClient, config: Settings
) -> None:
    visit = owed_visit(happen, pipeline)
    assert sent("buttons")[-1] == ([f"paid:{visit}"],)
    token = actions.sign(config, "paid", visit, datetime.now(UTC))
    first = client.post("/api/actions", content=token)
    assert (first.status_code, first.json()) == (200, {"done": "paid"})
    with session_scope() as db:
        assert db.scalars(select(Visit.paid_at)).one() is not None
    assert client.post("/api/actions", content=token).status_code == 409


def test_an_expired_button_changes_nothing(
    happen: Happen, pipeline: Pipeline, client: TestClient, config: Settings
) -> None:
    visit = owed_visit(happen, pipeline)
    token = actions.sign(config, "paid", visit, datetime.now(UTC) - timedelta(days=8))
    assert client.post("/api/actions", content=token).status_code == 403
    with session_scope() as db:
        assert db.scalars(select(Visit.paid_at)).one() is None


def test_a_button_for_something_deleted_is_not_used_up(
    client: TestClient, config: Settings
) -> None:
    token = actions.sign(config, "snooze", uuid4(), datetime.now(UTC))
    for _ in range(2):
        assert client.post("/api/actions", content=token).status_code == 404


def test_a_snoozed_alert_stays_quiet(happen: Happen, client: TestClient, config: Settings) -> None:
    with session_scope() as db:
        bear = db.scalars(select(Watch).where(Watch.name == "Bear")).one().uuid
    token = actions.sign(config, "snooze", bear, datetime.now(UTC))
    assert client.post("/api/actions", content=token).status_code == 200
    with session_scope() as db:
        event = happen(db, 0, clip([thing("bear")]))
        assert event.alerts == ["Bear"]
    assert sent("title") == []


def test_old_used_tokens_are_forgotten(database: None) -> None:
    old, new = uuid4(), uuid4()
    with session_scope() as db:
        assert used.use(db, old, NOW - timedelta(days=1))
        assert used.use(db, new, NOW + timedelta(days=1))
        used.prune(db, NOW)
    with session_scope() as db:
        assert used.use(db, old, NOW)
        assert not used.use(db, new, NOW)


def test_the_description_replaces_the_alerts_of_the_clip(
    happen: Happen, pipeline: Pipeline
) -> None:
    said = Description(summary="A bear walks to the bins.", incident="none", incident_reason="")
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle")
        db.add(her)
        db.flush()
        event = happen(db, 0, clip([vehicle(subject=her.id), thing("bear")]), at=datetime.now(UTC))
        for row in db.scalars(select(Notification)):
            row.status, row.attempts = "sent", 1
        db.flush()
        pipeline.described(db, event, said, "test")
        pipeline.described(db, event, said, "test")  # a second time adds nothing
    rows = sent("title", "body", "priority", "replaces", "uuid")
    first, updates = rows[:2], rows[2:]
    assert {r[0] for r in first} == {"Housekeeper arrived at Porch", "Bear at Porch"}
    assert {(r[0], r[1], r[2], r[3]) for r in updates} == {
        (r[0], said.summary, "low", r[4]) for r in first
    }


def test_health_problems_are_told_once(
    database: None, pipeline: Pipeline, config: Settings
) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch", battery=5)
        ev.add_event(db, camera.id, 1, "motion", NOW - timedelta(days=9))
    for _ in range(2):
        with session_scope() as db:
            health.look_around(db, pipeline, config, NOW, ring_is_read=True)
    assert [r[0] for r in sent("title")] == ["No events for 7 days", "Low battery at Porch"]
    with session_scope() as db:
        ev.upsert_camera(db, 1, "Porch", battery=100)
    with session_scope() as db:
        health.look_around(db, pipeline, config, NOW, ring_is_read=True)
        keys = db.scalars(select(WorkerState.key).where(WorkerState.key.like("health:%")))
        assert len(list(keys)) == 2
