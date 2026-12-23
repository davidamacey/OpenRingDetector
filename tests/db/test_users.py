"""People on a real database: managed by owners, told what they chose, found by index."""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select

from ring_detector.config import Settings
from ring_detector.db import alerts, users
from ring_detector.db.models import Notification
from ring_detector.db.session import session_scope
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.storage import Archive

from .test_schema import plan

pytestmark = pytest.mark.db

SAM = {"name": "Sam", "role": "viewer", "kinds": ["trouble"], "ntfy_topic": "sam-alerts"}


@pytest.fixture
def owner(config: Settings) -> dict[str, str]:
    config.api_token = SecretStr("full")
    return {"Authorization": "Bearer full"}


def test_an_owner_manages_people(client: TestClient, owner: dict[str, str]) -> None:
    made = client.post("/api/users", json=SAM, headers=owner)
    assert made.status_code == 201
    token, sam = made.json()["token"], made.json()["user"]
    assert token not in client.get("/api/users", headers=owner).text
    assert client.post("/api/users", json=SAM, headers=owner).status_code == 409

    theirs = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/overview", headers=theirs).status_code == 200
    assert client.get("/api/users", headers=theirs).status_code == 403
    assert client.post("/api/users", json=SAM, headers=theirs).status_code == 403

    url = f"/api/users/{sam['uuid']}"
    edited = client.put(url, json=SAM | {"role": "owner"}, headers=owner)
    assert edited.json()["role"] == "owner"
    assert client.get("/api/users", headers=theirs).status_code == 200

    again = client.post(f"{url}/token", headers=owner).json()["token"]
    assert client.get("/api/overview", headers=theirs).status_code == 401
    renewed = {"Authorization": f"Bearer {again}"}
    assert client.get("/api/overview", headers=renewed).status_code == 200

    assert client.delete(url, headers=owner).status_code == 204
    assert client.get("/api/overview", headers=renewed).status_code == 401
    assert client.delete(url, headers=owner).status_code == 404


@pytest.mark.parametrize(
    "bad",
    [
        {"ntfy_topic": "has/slash"},
        {"email": "a@b.test, c@d.test"},
        {"email": "not an address"},
        {"kinds": ["everything"]},
        {"role": "admin"},
        {"name": " "},
    ],
)
def test_a_bad_person_is_refused(
    client: TestClient, owner: dict[str, str], bad: dict[str, object]
) -> None:
    assert client.post("/api/users", json=SAM | bad, headers=owner).status_code == 422


def test_there_is_a_most(
    client: TestClient, owner: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(users, "MAX_USERS", 1)
    assert client.post("/api/users", json=SAM, headers=owner).status_code == 201
    more = client.post("/api/users", json=SAM | {"name": "Kim"}, headers=owner)
    assert more.status_code == 409


def test_alerts_fan_out_once_and_go_with_the_person(
    client: TestClient, owner: dict[str, str], config: Settings, archive: Archive
) -> None:
    sam = client.post("/api/users", json=SAM, headers=owner).json()["user"]
    for _ in range(2):  # a repeat queues nothing
        with session_scope() as db:
            Pipeline(config, archive).trouble(db, "Ring is signed out", "Sign in again")
    listed = client.get("/api/notifications", headers=owner).json()
    assert sorted(n["person"] for n in listed) == ["", "Sam"]
    assert client.delete(f"/api/users/{sam['uuid']}", headers=owner).status_code == 204
    with session_scope() as db:
        assert [n.user_id for n in alerts.notifications(db, 10)] == [None]


@pytest.mark.parametrize(
    ("run", "match", "index"),
    [
        (lambda db: users.get(db, uuid4()), "FROM users", "uq_users_uuid"),
        (lambda db: users.everyone(db), "FROM users", "pk_users"),
        (
            lambda db: db.execute(select(Notification.id).where(Notification.user_id == 1)),
            "notifications.user_id =",
            "ix_notifications_user_id",
        ),
    ],
)
def test_query_uses_its_index(database: None, run: object, match: str, index: str) -> None:
    assert callable(run)
    shown = plan(run, match=match)
    assert index in shown, shown
