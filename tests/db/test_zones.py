"""Areas drawn on a camera, and what they do to visits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from ring_detector.config import Settings
from ring_detector.db import zones
from ring_detector.db.models import Detection, Event, Subject, Visit
from ring_detector.db.session import session_scope
from ring_detector.services import past_visits
from ring_detector.services.analysis import Zones
from ring_detector.services.visits import Rules

from .conftest import clip, vehicle

pytestmark = pytest.mark.db

SQUARE = [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]]


def camera_uuid(client: TestClient, happen: Callable[..., Event]) -> str:
    with session_scope() as db:
        happen(db, 0, clip([vehicle()]))
    [camera] = client.get("/api/cameras").json()
    return str(camera["uuid"])


def test_areas_are_saved_read_and_replaced(
    client: TestClient, happen: Callable[..., Event]
) -> None:
    url = f"/api/cameras/{camera_uuid(client, happen)}/zones"
    empty = client.get(url).json()
    assert empty["zones"] == []
    assert empty["picture"]["event"] is not None

    drawn = [{"kind": "ignore", "points": SQUARE}, {"kind": "parking", "points": SQUARE}]
    saved = client.put(url, json={"zones": drawn})
    assert saved.status_code == 200, saved.text
    assert [(z["kind"], z["points"]) for z in client.get(url).json()["zones"]] == [
        ("ignore", SQUARE),
        ("parking", SQUARE),
    ]
    with session_scope() as db:
        areas = zones.load(db, 1)
    corners = tuple((x, y) for x, y in SQUARE)
    assert areas == Zones(ignore=(corners,), parking=(corners,))

    assert client.put(url, json={"zones": []}).json()["zones"] == []


@pytest.mark.parametrize(
    "zone",
    [
        {"kind": "parking", "points": SQUARE[:2]},  # two corners enclose nothing
        {"kind": "parking", "points": [[0, 0], [1.2, 0], [1, 1]]},
        {"kind": "garden", "points": SQUARE},
    ],
)
def test_an_area_that_cannot_be_is_refused(
    client: TestClient, happen: Callable[..., Event], zone: dict[str, Any]
) -> None:
    url = f"/api/cameras/{camera_uuid(client, happen)}/zones"
    assert client.put(url, json={"zones": [zone]}).status_code == 422
    assert client.get(url).json()["zones"] == []


def test_the_how_it_works_page_lists_the_areas(
    client: TestClient, happen: Callable[..., Event]
) -> None:
    url = f"/api/cameras/{camera_uuid(client, happen)}/zones"
    client.put(url, json={"zones": [{"kind": "parking", "points": SQUARE}]})
    stages = {s["key"]: s for s in client.get("/api/pipeline").json()["stages"]}
    assert (
        "Only a vehicle standing in a parking area counts: Porch (1 area)"
        in (stages["visits"]["facts"])
    )


def test_a_known_car_outside_the_parking_area_makes_no_visit(
    happen: Callable[..., Event], config: Settings
) -> None:
    with session_scope() as db:
        subject = Subject(name="Housekeeper", kind="vehicle")
        db.add(subject)
        db.flush()
        passing = vehicle(subject=subject.id)
        passing.counts = False
        happen(db, 0, clip([passing], [passing]))
        assert db.scalars(select(Visit)).all() == []
        assert db.scalars(select(Detection.counts_for_visits)).all() == [False, False]

        # Nor when the past visits are worked out again, days later.
        happen(db, 0, clip([passing]), days_ago=3)
        past_visits.rebuild(db, Rules.of(config))
        assert db.scalars(select(Visit)).all() == []
