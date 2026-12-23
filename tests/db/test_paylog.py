"""The pay log download on PostgreSQL."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from ring_detector.config import Settings
from ring_detector.db import events as ev
from ring_detector.db.models import Event, Subject, Visit
from ring_detector.db.session import session_scope
from ring_detector.services import paylog

from .conftest import clip, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]


def now() -> datetime:
    return datetime.now(UTC)


def test_the_pay_log_downloads_as_csv(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle", pay_on_departure=True, pay_amount=150)
        db.add(her)
        db.flush()
        here = [vehicle(subject=her.id)]
        happen(db, 0, clip(here, here))
        happen(db, 90, clip(here, here, [], []))
    got = client.get("/api/visits.csv")
    assert got.headers["content-type"].startswith("text/csv")
    assert got.headers["content-disposition"] == 'attachment; filename="pay-log.csv"'
    lines = got.text.splitlines()
    assert lines[0].startswith("Visitor,Arrived,Left,Minutes,Amount,Status,Paid on")
    assert len(lines) == 2
    assert ",90,150.00,to pay,," in lines[1]
    assert client.get("/api/visits.csv", params={"unpaid": True}).text == got.text


def test_the_pay_log_reads_every_page_and_stops_at_its_bound(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, config: Settings
) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        her = Subject(name="Housekeeper", kind="vehicle")
        db.add(her)
        db.flush()
        for n in range(5):
            at = now() - timedelta(days=n)
            db.add(
                Visit(
                    subject_id=her.id,
                    camera_id=camera.id,
                    arrived_at=at,
                    last_seen_at=at,
                    departed_at=at + timedelta(hours=1),
                )
            )
    monkeypatch.setattr(paylog, "PAGE", 2)
    assert len(client.get("/api/visits.csv").text.splitlines()) == 6
    monkeypatch.setattr(paylog, "MAX_ROWS", 3)
    assert len(client.get("/api/visits.csv").text.splitlines()) == 4
