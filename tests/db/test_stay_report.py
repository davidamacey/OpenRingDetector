"""The end-of-stay report on PostgreSQL: the row, its facts, one alert and the API."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from ring_detector.config import Settings
from ring_detector.db import events as ev
from ring_detector.db.models import Event, Notification, Stay, Subject, Summary, Visit
from ring_detector.db.session import session_scope
from ring_detector.services import summarize
from ring_detector.services.pipeline import Pipeline

from .conftest import clip, thing

pytestmark = pytest.mark.db
Happen = Callable[..., Event]


def now() -> datetime:
    return datetime.now(UTC)


def guests(pipeline: Pipeline, start: float, end: float) -> None:
    """A stay that ran between these hours ago, and the hook run."""
    with session_scope() as db:
        stay = Stay(
            state="guests",
            source="ical",
            ref=f"{start}",
            starts_at=now() - timedelta(hours=start),
            ends_at=now() - timedelta(hours=end),
        )
        db.add(stay)
        db.flush()
        pipeline.stay_ended(db, stay)


def cleaner(hours_ago: float, *, left: bool) -> None:
    with session_scope() as db:
        sam = Subject(name="Sam", kind="vehicle", pay_on_departure=True, pay_amount=Decimal(150))
        at = now() - timedelta(hours=hours_ago)
        db.add(
            Visit(
                subject=sam,
                camera=ev.upsert_camera(db, 1, "Porch"),
                arrived_at=at,
                last_seen_at=at,
                departed_at=at + timedelta(minutes=30) if left else None,
                departure_reason="seen_leaving" if left else None,
                payment_due=left,
                amount=Decimal(150) if left else None,
            )
        )


def report(pipeline: Pipeline, settings: Settings) -> list[Notification]:
    """One upkeep, and the stay alerts queued so far."""
    with session_scope() as db:
        summarize.prepare(db, settings, now())
        pipeline.stay_reports(db, now())
    with session_scope() as db:
        query = select(Notification).where(Notification.dedupe_key.like("stay:%"))
        return list(db.scalars(query))


def test_the_report_waits_for_the_clean_and_goes_once(
    happen: Happen, pipeline: Pipeline, config: Settings
) -> None:
    with session_scope() as db:
        happen(db, 0, clip([thing("bear")]), at=now() - timedelta(hours=30))
    guests(pipeline, 48, 3)
    assert report(pipeline, config) == []
    cleaner(2, left=True)
    (alert,) = report(pipeline, config)
    assert alert.title == "Guests have left"
    assert "Wildlife: bear (1 clip)." in alert.body
    assert "Came: nobody you named." in alert.body
    assert "Turnover: Sam " in alert.body
    assert "$150.00, not paid." in alert.body
    assert alert.link == "http://ring.test/visits?show=stays"
    assert len(report(pipeline, config)) == 1


def test_without_a_clean_it_goes_after_the_wait(pipeline: Pipeline, config: Settings) -> None:
    guests(pipeline, 72, 25)
    (alert,) = report(pipeline, config)
    assert "Turnover" not in alert.body  # nobody is paid per visit


def test_guests_who_came_back_get_one_report(pipeline: Pipeline, config: Settings) -> None:
    with session_scope() as db:
        for state, start, end in (("guests", 10, 8), ("empty", 8, 6), ("guests", 6, None)):
            db.add(
                Stay(
                    state=state,
                    source="none" if state == "empty" else "car",
                    starts_at=now() - timedelta(hours=start),
                    ends_at=None if end is None else now() - timedelta(hours=end),
                )
            )
        db.flush()
        first = db.scalars(select(Stay).order_by(Stay.id)).first()
        assert first
        pipeline.stay_ended(db, first)
    assert report(pipeline, config) == []
    with session_scope() as db:
        assert db.scalars(select(Summary).where(Summary.stay_id.is_not(None))).all() == []


def test_the_stays_are_listed_with_their_turnover(
    client: TestClient, pipeline: Pipeline, config: Settings
) -> None:
    guests(pipeline, 100, 80)
    guests(pipeline, 50, 3)
    cleaner(2, left=False)
    report(pipeline, config)
    page = client.get("/api/stays", params={"limit": 1}).json()
    (newest,) = page["items"]
    assert newest["state"] == "guests"
    assert [v["subject"] for v in newest["turnover"]] == ["Sam"]
    assert newest["facts"].startswith("Guests from ")
    older = client.get("/api/stays", params={"limit": 1, "cursor": page["next"]}).json()
    assert older["next"] is None
    assert older["items"][0]["turnover"] == []
