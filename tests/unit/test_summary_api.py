"""The routes and the checklist line of summaries. The queries are replaced: no database."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ring_detector.api.app import create_app
from ring_detector.api.deps import _session
from ring_detector.config import Settings, get_settings
from ring_detector.db import alerts, summaries
from ring_detector.db import events as ev
from ring_detector.services import describers, status

ROW = SimpleNamespace(
    id=4711,
    uuid=uuid4(),
    day=date(2026, 1, 31),
    starts_at=datetime(2026, 1, 31, 5, tzinfo=UTC),
    facts="No clips.",
    text=None,
    written_by=None,
    status="done",
)


def settings() -> Settings:
    return Settings(
        _env_file=None,
        public_url="http://ring.test",
        api_token=SecretStr("full"),
        read_token=SecretStr("read"),
        timezone="America/New_York",
    )


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides |= {get_settings: settings, _session: lambda: None}
    with TestClient(app, base_url="http://ring.test") as c:
        c.headers["Authorization"] = "Bearer full"
        yield c


def test_the_days_are_listed_without_their_keys(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[date, date]] = []

    def days(db: Any, first: date, last: date) -> list[Any]:
        asked.append((first, last))
        return [ROW]

    monkeypatch.setattr(summaries, "days", days)
    answer = client.get("/api/summaries", params={"from": "2026-01-01", "to": "2026-01-31"})
    assert answer.json() == [
        {
            "uuid": str(ROW.uuid),
            "day": "2026-01-31",
            "starts_at": "2026-01-31T05:00:00Z",
            "facts": "No clips.",
            "text": None,
            "written_by": None,
            "status": "done",
        }
    ]
    assert asked == [(date(2026, 1, 1), date(2026, 1, 31))]


@pytest.mark.parametrize(
    "params",
    [
        {"from": "2026-01-01", "to": "2026-04-03"},
        {"from": "2026-01-02", "to": "2026-01-01"},
        {"from": "2026-01-01"},
    ],
)
def test_more_than_92_days_or_half_a_span_is_refused(
    client: TestClient, params: dict[str, str]
) -> None:
    assert client.get("/api/summaries", params=params).status_code == 422


def test_older_clips_are_queued_only_with_a_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    since: list[datetime] = []

    def queue(db: Any, at: datetime) -> int:
        since.append(at)
        return 37

    monkeypatch.setattr(ev, "queue_descriptions", queue)
    monkeypatch.setattr(describers, "ready", lambda db, s: [])
    assert client.post("/api/events/describe", json={"days": 14}).status_code == 409
    assert since == []
    monkeypatch.setattr(describers, "ready", lambda db, s: ["one"])
    answer = client.post("/api/events/describe", json={"days": 14})
    assert (answer.status_code, answer.json()) == (202, {"queued": 37})
    assert (datetime.now(UTC) - since[0]).days == 14
    for days in (0, 366):
        assert client.post("/api/events/describe", json={"days": days}).status_code == 422


def test_the_read_token_cannot_queue(client: TestClient) -> None:
    client.headers["Authorization"] = "Bearer read"
    assert client.post("/api/events/describe", json={"days": 14}).status_code == 403


def checklist(monkeypatch: pytest.MonkeyPatch, names: list[str], state: str) -> status.Check:
    chosen = [SimpleNamespace(name=n) for n in names]
    monkeypatch.setattr(describers, "ready", lambda db, s: chosen)
    value = {"state": state, "since": "2026-01-31T14:14:00+00:00"}
    monkeypatch.setattr(alerts, "get_state", lambda db, key: SimpleNamespace(value=value))
    monkeypatch.setattr(ev, "describe_waiting", lambda db: 12)
    return status._descriptions(None, settings())


def test_a_model_that_does_not_answer_is_said_on_the_checklist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check = checklist(monkeypatch, ["local"], "waiting")
    assert check.state == "error"
    assert check.detail.startswith("Not answering since ")
    assert "9:14 AM" in check.detail
    assert check.detail.endswith("12 clips wait")


def test_a_model_that_answers_or_none_at_all_reads_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert checklist(monkeypatch, ["local"], "ok").detail == "Local model"
    assert checklist(monkeypatch, [], "waiting").state == "off"
