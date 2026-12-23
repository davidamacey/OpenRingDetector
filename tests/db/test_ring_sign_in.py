"""Signing in to Ring from the web app, with Ring's server replaced below the library."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import ClientConnectionError, ClientResponseError
from fastapi.testclient import TestClient
from pydantic import SecretStr
from ring_doorbell import Auth

from ring_detector.api.app import create_app
from ring_detector.api.deps import get_sign_in_limit
from ring_detector.config import Settings, get_settings
from ring_detector.db import alerts
from ring_detector.db.session import session_scope
from ring_detector.services import ring_sign_in

pytestmark = pytest.mark.db

EMAIL, PASSWORD, CODE = "owner@example.com", "hunter2-secret", "482913"
URL = "/api/ring/sign-in"
TOKEN = {"access_token": "at-secret", "refresh_token": "rt-secret", "expires_in": 3600}


class RingServer:
    """Answers the token request as Ring does."""

    def __init__(self) -> None:
        self.calls = 0
        self.wants_code = True
        self.trouble: int | Exception | None = None
        self.hangs = False

    def answer(self, data: dict[str, str], headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
        self.calls += 1
        if isinstance(self.trouble, Exception):
            raise self.trouble
        if self.trouble:
            return self.trouble, {}
        if (data["username"], data["password"]) != (EMAIL, PASSWORD):
            return 401, {"error": "access_denied", "error_description": "invalid user credentials"}
        code = headers.get("2fa-code")
        if self.wants_code and code is None:
            return 412, {"phone": "+1xxxxxxx12"}
        if self.wants_code and code != CODE:
            return 400, {"error": "Verification Code is invalid or expired"}
        return 200, TOKEN

    async def close(self) -> None: ...

    def request(self, _: str, __: str, *, data: Any, headers: Any, auth: Any) -> Response:
        return Response(self, data, headers)


class Response:
    def __init__(self, server: RingServer, data: Any, headers: Any) -> None:
        self._server, self._data, self._headers = server, data, headers

    async def __aenter__(self) -> Response:
        if self._server.hangs:
            await asyncio.Event().wait()
        self.status, self._body = self._server.answer(self._data, self._headers)
        return self

    async def __aexit__(self, *_: object) -> None: ...

    async def text(self) -> str:
        return json.dumps(self._body)

    def raise_for_status(self) -> None:
        asked: Any = SimpleNamespace(real_url="https://ring.test")
        raise ClientResponseError(asked, (), status=self.status)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> RingServer:
    server = RingServer()
    monkeypatch.setattr(Auth, "session", server)
    return server


@pytest.fixture
def config(config: Settings, tmp_path: Path) -> Settings:
    return config.model_copy(update={"ring_token_path": tmp_path / "tokens" / "token.cache"})


@pytest.fixture
def client(
    config: Settings, server: RingServer, caplog: pytest.LogCaptureFixture
) -> Iterator[TestClient]:
    app = create_app()
    limit = ring_sign_in.Limit()
    app.dependency_overrides |= {
        get_settings: lambda: config,
        get_sign_in_limit: lambda: limit,
    }
    told: list[str] = []
    caplog.set_level(logging.DEBUG)
    with TestClient(app, base_url="http://ring.test", raise_server_exceptions=False) as c:
        c.event_hooks["response"] = [lambda r: told.append(r.read().decode())]
        yield c
    written = "\n".join([*told, caplog.text])
    for secret in (EMAIL, PASSWORD, CODE, "at-secret", "rt-secret"):
        assert secret not in written


def body(password: str = PASSWORD, code: str | None = None) -> dict[str, str | None]:
    return {"email": EMAIL, "password": password, "code": code}


def ring_state(client: TestClient) -> str:
    return str(client.get("/api/system").json()["ring"])


def set_ring(state: str, **more: Any) -> None:
    with session_scope() as db:
        alerts.set_state(db, "ring", {"state": state, **more})


def test_password_then_code_signs_in(client: TestClient, config: Settings) -> None:
    assert ring_state(client) == "sign_in"
    first = client.post(URL, json=body())
    assert (first.status_code, first.json()) == (200, {"outcome": "code_needed"})
    assert not config.ring_token_path.exists()
    second = client.post(URL, json=body(code=f" {CODE} "))
    assert (second.status_code, second.json()) == (200, {"outcome": "signed_in"})
    saved = config.ring_token_path.read_text()
    assert json.loads(saved)["refresh_token"] == "rt-secret"
    assert PASSWORD not in saved
    assert CODE not in saved
    assert ring_state(client) == "connecting"


def test_an_account_without_a_code(client: TestClient, server: RingServer) -> None:
    server.wants_code = False
    assert client.post(URL, json=body()).json() == {"outcome": "signed_in"}


def test_wrong_password_and_wrong_code(client: TestClient, config: Settings) -> None:
    wrong = client.post(URL, json=body("not-the-one"))
    assert wrong.status_code == 400
    assert "password" in wrong.json()["detail"]
    assert "not-the-one" not in wrong.text
    wrong = client.post(URL, json=body(code="000000"))
    assert wrong.status_code == 400
    assert "code" in wrong.json()["detail"]
    assert not config.ring_token_path.exists()


def test_ring_asks_to_wait(client: TestClient, server: RingServer) -> None:
    server.trouble = 429
    answer = client.post(URL, json=body())
    assert answer.status_code == 429
    assert int(answer.headers["retry-after"]) > 0


@pytest.mark.parametrize("trouble", [503, ClientConnectionError("no route"), "hangs"])
def test_ring_is_not_reachable(
    client: TestClient, server: RingServer, monkeypatch: pytest.MonkeyPatch, trouble: Any
) -> None:
    if trouble == "hangs":
        monkeypatch.setattr("ring_detector.ring_client.SIGN_IN_TIMEOUT_S", 0.05)
        server.hangs = True
    else:
        server.trouble = trouble
    answer = client.post(URL, json=body())
    assert answer.status_code == 503
    assert "Ring" in answer.json()["detail"]


def test_a_tokens_folder_that_cannot_be_written(
    client: TestClient, server: RingServer, config: Settings
) -> None:
    server.wants_code = False
    config.ring_token_path.parent.write_text("a file where the folder should be")
    answer = client.post(URL, json=body())
    assert answer.status_code == 500
    assert "tokens" in answer.json()["detail"]
    assert ring_state(client) == "sign_in"


def test_repeated_tries_do_not_reach_ring(
    client: TestClient, server: RingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = 1000.0
    monkeypatch.setattr(ring_sign_in, "monotonic", lambda: at)
    codes = [client.post(URL, json=body("wrong-one")).status_code for _ in range(10)]
    assert codes == [400] * ring_sign_in.TRIES + [429] * (10 - ring_sign_in.TRIES)
    assert server.calls == ring_sign_in.TRIES
    blocked = client.post(URL, json=body())
    at += int(blocked.headers["retry-after"])
    assert client.post(URL, json=body()).json() == {"outcome": "code_needed"}


@pytest.mark.parametrize(
    "given",
    [
        {"password": PASSWORD, "code": CODE},
        {"email": EMAIL, "password": PASSWORD * 100},
        {"email": EMAIL, "password": [PASSWORD]},
        {"email": EMAIL, "password": PASSWORD, "code": CODE * 9},
        {"email": EMAIL, "password": PASSWORD, "code": f"{CODE}\r\nX-Evil: 1"},
        {"email": [EMAIL], "password": PASSWORD},
    ],
)
def test_a_refused_form_does_not_repeat_what_was_typed(
    client: TestClient, server: RingServer, given: dict[str, Any]
) -> None:
    answer = client.post(URL, json=given)
    assert answer.status_code == 422
    assert answer.json()["detail"][0]["msg"]
    assert server.calls == 0


@pytest.mark.parametrize("api_token", [None, "full"])
def test_the_read_token_cannot_sign_in(
    client: TestClient, server: RingServer, config: Settings, api_token: str | None
) -> None:
    config.api_token = SecretStr(api_token) if api_token else None
    config.read_token = SecretStr("read")
    headers = {"Authorization": "Bearer read"}
    assert client.post(URL, json=body(), headers=headers).status_code == 403
    assert server.calls == 0


def test_another_website_cannot_sign_in(client: TestClient, server: RingServer) -> None:
    evil = {"Sec-Fetch-Site": "cross-site"}
    assert client.post(URL, json=body(), headers=evil).status_code == 403
    other = {"Origin": "http://evil.example"}
    assert client.post(URL, json=body(), headers=other).status_code == 403
    # Browsers leave that header out for plain-HTTP addresses. What a page can then send without
    # asking first is a form or plain text.
    plain = {"Content-Type": "text/plain"}
    assert client.post(URL, content=json.dumps(body()), headers=plain).status_code == 422
    assert server.calls == 0


def test_without_an_api_token_a_working_sign_in_cannot_be_replaced(
    client: TestClient, server: RingServer, config: Settings
) -> None:
    server.wants_code = False
    assert client.post(URL, json=body()).status_code == 200
    for state in ("connecting", "listening", "polling", "offline"):
        set_ring(state)
        refused = client.post(URL, json=body())
        assert refused.status_code == 403, state
        assert "API_TOKEN" in refused.json()["detail"]
    assert server.calls == 1
    set_ring("signed_out")
    assert ring_state(client) == "sign_in_again"
    assert client.post(URL, json=body()).status_code == 200
    set_ring("listening")
    config.api_token = SecretStr("full")
    headers = {"Authorization": "Bearer full"}
    assert client.post(URL, json=body(), headers=headers).status_code == 200


def test_setup_names_the_cameras(client: TestClient) -> None:
    def ring() -> dict[str, str]:
        checks = client.get("/api/system").json()["checks"]
        return next(c for c in checks if c["key"] == "ring")

    set_ring("listening", cameras=["Porch", "Drive"])
    assert ring()["state"] == "ok"
    assert "Porch, Drive" in ring()["detail"]
    assert ring_state(client) == "connected"
    set_ring("listening", cameras=[])
    assert "no camera" in ring()["detail"].lower()
