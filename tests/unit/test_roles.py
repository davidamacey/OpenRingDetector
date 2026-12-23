"""What each role may do: the owner everything, a viewer only look. No database."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ring_detector.api.app import create_app
from ring_detector.api.auth import COOKIE, user_finder
from ring_detector.config import Settings, get_settings
from ring_detector.db import users as users_db
from ring_detector.db.models import User
from ring_detector.services import users

# An alert button carries its own signed one-use token instead.
OPEN = {"/api/session", "/api/health", "/api/actions"}
CHANGES = ("POST", "PUT", "PATCH", "DELETE")


class Household:
    """The users table, in memory."""

    def __init__(self) -> None:
        self.people: dict[UUID, User] = {}

    def add(self, name: str, role: str) -> str:
        user = User(uuid=uuid4(), name=name, role=role, kinds=[], ntfy_topic="", email="")
        self.people[user.uuid] = user
        return users.new_token(user)


@pytest.fixture
def household() -> Household:
    return Household()


@pytest.fixture
def config() -> Settings:
    return Settings(api_token=SecretStr("full"), read_token=SecretStr("read"))


@pytest.fixture
def client(household: Household, config: Settings) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: config
    app.dependency_overrides[user_finder] = lambda: household.people.get
    with TestClient(app, base_url="http://ring.test") as made:
        yield made


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def changing_routes() -> list[tuple[str, str]]:
    """Every route that can change something, from the contract."""
    paths = create_app().openapi()["paths"]
    return [
        (method.upper(), path)
        for path, item in paths.items()
        for method in item
        if method.upper() in CHANGES and path not in OPEN
    ]


def filled(path: str) -> str:
    return path.replace("{uuid}", str(uuid4())).replace("{name}", "claude")


def test_the_contract_has_changing_routes() -> None:
    """Or the two tests below would check nothing."""
    assert len(changing_routes()) > 10
    assert ("POST", "/api/users") in changing_routes()


@pytest.mark.parametrize(("method", "path"), changing_routes())
def test_a_viewer_can_change_nothing(
    client: TestClient, household: Household, method: str, path: str
) -> None:
    viewer = household.add("Guest", "viewer")
    for token in (viewer, "read"):
        got = client.request(method, filled(path), headers=bearer(token))
        assert got.status_code == 403, (method, path, got.text)
    assert client.post("/api/session", json={"token": viewer}).status_code == 200
    assert client.request(method, filled(path)).status_code == 403


@pytest.mark.parametrize(("method", "path"), changing_routes())
def test_nobody_gets_in_without_a_token(client: TestClient, method: str, path: str) -> None:
    assert client.request(method, filled(path)).status_code == 401
    wrong = bearer(f"ord.{uuid4().hex}.guess")
    assert client.request(method, filled(path), headers=wrong).status_code == 401


def test_an_owner_can_change_things(client: TestClient, household: Household) -> None:
    owner = household.add("Sam", "owner")
    assert client.post("/api/notifications/test", headers=bearer(owner)).status_code == 200
    assert client.post("/api/notifications/test", headers=bearer("full")).status_code == 200
    assert client.post("/api/session", json={"token": owner}).status_code == 200
    assert client.post("/api/notifications/test").status_code == 200


def test_only_an_owner_sees_the_people(
    client: TestClient, household: Household, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(users_db, "everyone", lambda db: [])
    owner, viewer = household.add("Sam", "owner"), household.add("Guest", "viewer")
    seen = [client.get("/api/users", headers=bearer(t)) for t in ("full", owner, viewer, "read")]
    assert [r.status_code for r in seen] == [200, 200, 403, 403]
    assert client.get("/api/users").status_code == 401


def test_a_session_says_who_it_is(client: TestClient, household: Household) -> None:
    token = household.add("Guest", "viewer")
    assert client.get("/api/session").json() == {
        "required": True,
        "signed_in": False,
        "role": None,
        "name": "",
    }
    made = client.post("/api/session", json={"token": token})
    assert made.json()["role"] == "viewer"
    assert token not in made.headers["set-cookie"]
    assert client.get("/api/session").json()["name"] == "Guest"
    assert client.post("/api/session", json={"token": "full"}).json() == {
        "required": True,
        "signed_in": True,
        "role": "owner",
        "name": "",
    }


def test_a_new_token_or_removal_ends_the_session(client: TestClient, household: Household) -> None:
    token = household.add("Sam", "owner")
    (user,) = household.people.values()
    client.post("/api/session", json={"token": token})
    cookie = client.cookies[COOKIE]
    assert client.post("/api/notifications/test").status_code == 200
    users.new_token(user)
    assert client.post("/api/notifications/test").status_code == 401
    assert client.post("/api/session", json={"token": token}).status_code == 401
    household.people.clear()
    client.cookies.set(COOKIE, cookie)
    assert client.post("/api/notifications/test").status_code == 401


def test_a_session_cannot_be_made_without_the_api_token(
    client: TestClient, household: Household
) -> None:
    household.add("Guest", "viewer")
    (user,) = household.people.values()
    for forged in (user.uuid.hex, f"{user.uuid.hex}.{user.token_hash.hex()}", "x.y"):
        client.cookies.clear()
        client.cookies.set(COOKIE, forged)
        assert client.post("/api/notifications/test").status_code == 401


@pytest.mark.parametrize("given", ["ord.", "ord.zz.secret", "ord..", "ord.a.b.c", "full."])
def test_a_malformed_token_is_refused(client: TestClient, given: str) -> None:
    assert client.post("/api/notifications/test", headers=bearer(given)).status_code == 401


def test_a_viewer_token_restricts_even_beside_an_owners_session(
    client: TestClient, household: Household
) -> None:
    viewer = household.add("Guest", "viewer")
    client.post("/api/session", json={"token": "full"})
    got = client.post("/api/notifications/test", headers=bearer(viewer))
    assert got.status_code == 403


def test_the_token_is_stored_only_as_a_salted_hash(household: Household) -> None:
    first, second = household.add("A", "viewer"), household.add("B", "viewer")
    a, b = household.people.values()
    assert first.split(".")[2] not in (a.token_hash.hex(), a.token_salt.hex())
    assert (a.token_salt != b.token_salt, a.token_hash != b.token_hash) == (True, True)
    assert users.by_token(first, household.people.get) is a
    mixed = ".".join([*first.split(".")[:2], second.split(".")[2]])
    assert users.by_token(mixed, household.people.get) is None
