"""The house state on PostgreSQL, through the pipeline and the API."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select

from ring_detector.config import Settings
from ring_detector.db.models import Event, Stay, Subject
from ring_detector.db.session import session_scope
from ring_detector.services import house
from ring_detector.services.stays import Booking

from .conftest import clip, thing, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]


def now() -> datetime:
    return datetime.now(UTC)


def an_unknown_car_arrives(happen: Happen) -> None:
    with session_scope() as db:
        happen(db, 0, clip([thing("bird")]))
        happen(db, 1, clip([vehicle()], [vehicle()]))
        happen(db, 5, clip([vehicle()], [vehicle()]))


def refresh(settings: Settings, at: datetime) -> list[str]:
    ended: list[str] = []
    with session_scope() as db:
        house.refresh(db, settings, at, lambda _, stay: ended.append(stay.state))
    return ended


def test_a_new_house_is_empty(config: Settings) -> None:
    with session_scope() as db:
        assert house.house_state(db, now()) == house.HouseState("empty", "none", None, None)
    assert refresh(config, now()) == []
    with session_scope() as db:
        assert db.scalars(select(Stay)).all() == []


def test_an_unknown_car_makes_guests_and_its_going_ends_the_stay(
    config: Settings, happen: Happen
) -> None:
    an_unknown_car_arrives(happen)
    assert refresh(config, now()) == []
    with session_scope() as db:
        state = house.house_state(db, now())
        assert (state.state, state.source) == ("guests", "car")
    with session_scope() as db:
        happen(db, 100, clip([]))
        happen(db, 101, clip([]))
    assert refresh(config, now()) == ["guests"]
    with session_scope() as db:
        assert house.house_state(db, now()).state == "empty"
        rows = db.scalars(select(Stay).order_by(Stay.id)).all()
        assert [(r.state, r.ends_at is None) for r in rows] == [("guests", False), ("empty", True)]


def test_a_car_outside_the_parking_areas_is_not_a_guest(config: Settings, happen: Happen) -> None:
    passing = replace(vehicle(), counts=False)
    with session_scope() as db:
        happen(db, 1, clip([passing], [passing]))
        happen(db, 5, clip([passing], [passing]))
    refresh(config, now())
    with session_scope() as db:
        assert house.house_state(db, now()).state == "empty"


def test_a_known_car_is_not_a_guest(config: Settings, happen: Happen) -> None:
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle")
        db.add(her)
        db.flush()
        happen(db, 0, clip([vehicle(subject=her.id)]))
        happen(db, 5, clip([vehicle(subject=her.id)]))
    refresh(config, now())
    with session_scope() as db:
        assert house.house_state(db, now()).state == "empty"


def test_the_owner_sets_it_by_hand_and_back(client: TestClient, happen: Happen) -> None:
    an_unknown_car_arrives(happen)
    assert client.get("/api/overview").json()["house"] == {
        "state": "empty",
        "source": "none",
        "since": None,
        "until": None,
        "calendar": False,
    }
    answer = client.put("/api/house", json={"state": "owner"}).json()
    assert (answer["state"], answer["source"]) == ("owner", "manual")
    assert client.get("/api/overview").json()["house"]["state"] == "owner"
    # Automatic lets the car decide again.
    answer = client.put("/api/house", json={"state": "auto"}).json()
    assert (answer["state"], answer["source"]) == ("guests", "car")
    assert client.put("/api/house", json={"state": "party"}).status_code == 422


def test_a_booking_that_is_over_ends_the_stay(config: Settings) -> None:
    config.ical_url = SecretStr("https://cal.example.com/a.ics")
    start = now() - timedelta(days=2)
    with session_scope() as db:
        house.save_bookings(db, [Booking(start, start + timedelta(days=3), "guests", "a")])
    assert refresh(config, now()) == []
    with session_scope() as db:
        state = house.house_state(db, now())
        assert (state.state, state.source, state.until) == (
            "guests",
            "ical",
            start + timedelta(days=3),
        )
    assert refresh(config, now() + timedelta(days=2)) == ["guests"]
