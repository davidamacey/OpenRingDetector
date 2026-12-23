"""The worker's loops, with Ring, the models and the clock replaced."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select

from ring_detector import worker as module
from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db.models import Event, Notification
from ring_detector.db.session import session_scope
from ring_detector.services import notify
from ring_detector.services.describe import DescribeError, Description
from ring_detector.worker import Worker

from .conftest import Words, clip, thing

pytestmark = pytest.mark.db


class Clock:
    def __init__(self) -> None:
        self.at = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.at

    def forward(self, **by: float) -> None:
        self.at += timedelta(**by)


class Models:
    """Stands in for the Analyzer."""

    text = Words()

    def __init__(self, settings: Settings) -> None: ...


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(module, "now", clock)
    return clock


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, config: Settings, clock: Clock) -> Worker:
    monkeypatch.setattr(module, "Analyzer", Models)
    return Worker(config)


def test_a_clip_is_described_once_the_vision_model_is_back(
    worker: Worker, clock: Clock, happen: Callable[..., Event]
) -> None:
    class Vision:
        name = "vision"
        down = True

        def describe(self, sheet: bytes, notes: str) -> Description:
            if self.down:
                raise DescribeError("connection refused")
            return Description(summary="A crash.", incident="likely", incident_reason="A crash.")

    vision = Vision()
    worker._providers = [vision]
    with session_scope() as db:
        happen(db, 60, clip([thing("person")])).describe_status = "pending"
    for _ in range(10):
        clock.forward(minutes=1)
        worker._describe()
    vision.down = False
    clock.forward(minutes=30)
    worker._describe()
    with session_scope() as db:
        assert db.scalars(select(Event.incident)).one() == "likely"
        assert db.scalars(select(Notification.title)).one() == "Accident or damage"


def test_an_alert_waits_out_a_long_outage(
    worker: Worker, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = True

    def send(*_: Any) -> None:
        if down:
            raise notify.SendError("no route to host")

    monkeypatch.setattr(notify, "send", send)
    with session_scope() as db:
        row = {"channel": "ntfy", "dedupe_key": "a", "title": "Time to pay", "body": ""}
        alerts.enqueue(db, [row])
    for _ in range(5 * 60):
        worker._send_one()
        clock.forward(minutes=1)
    down = False
    clock.forward(minutes=30)
    assert worker._send_one()
    with session_scope() as db:
        assert db.scalars(select(Notification.status)).one() == "sent"
