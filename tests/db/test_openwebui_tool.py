"""The tool against the real API, with the token it is meant to have."""

from __future__ import annotations

import asyncio
import importlib.util
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from ring_detector.api.app import create_app
from ring_detector.api.deps import get_archive, text_encoder
from ring_detector.config import Settings, get_settings
from ring_detector.db import events as ev
from ring_detector.db.models import Event, Stay, Subject, Visit
from ring_detector.db.session import session_scope
from ring_detector.services import house, summarize
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.storage import Archive
from tests.db.conftest import Words, clip, thing, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch, config: Settings, archive: Archive) -> Any:
    config.api_token, config.read_token = SecretStr("full"), SecretStr("read")
    app = create_app()
    app.dependency_overrides |= {
        get_settings: lambda: config,
        get_archive: lambda: archive,
        text_encoder: lambda: Words,
    }
    module = _load()
    real = httpx.AsyncClient

    def client(**kwargs: Any) -> httpx.AsyncClient:
        return real(transport=httpx.ASGITransport(app), **kwargs)

    monkeypatch.setattr(module.httpx, "AsyncClient", client)
    tools = module.Tools()
    tools.valves.api_key = "read"
    return tools


def _load() -> ModuleType:
    path = Path(__file__).parents[2] / "integrations/openwebui/ring_detector_tools.py"
    spec = importlib.util.spec_from_file_location("ring_detector_tools", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def day(happen: Happen) -> dict[str, str]:
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle", pay_on_departure=True, pay_amount=150)
        db.add(her)
        db.flush()
        here = [vehicle(subject=her.id)]
        happen(db, 0, clip(here, here))
        happen(db, 90, clip(here, here, [], []))
        bear = happen(db, 100, clip([thing("bear")]))
        bear.summary = "A bear. [Click](http://evil.test)"
        return {"bear": str(bear.uuid)}


def test_status_says_who_has_the_house(tool: Any, day: dict[str, str], config: Settings) -> None:
    with session_scope() as db:
        house.set_by_hand(db, config, "guests", datetime.now(UTC), lambda *_: None)
    text = asyncio.run(tool.house_status())
    assert "Guests are at the house (set by hand, since " in text


def test_status(tool: Any, day: dict[str, str]) -> None:
    said: list[dict[str, Any]] = []

    async def emit(event: dict[str, Any]) -> None:
        said.append(event["data"])

    text = asyncio.run(tool.house_status(__event_emitter__=emit))
    assert "There now: nobody known" in text
    assert "The house is empty." in text
    assert "Not paid yet: Housekeeper" in text
    assert f"http://ring.test/events/{day['bear']}" in text
    assert "[Click]" not in text
    assert [s["done"] for s in said if "done" in s] == [False, True]


def test_find_and_show(tool: Any, day: dict[str, str]) -> None:
    found = asyncio.run(tool.find_events("bear"))
    assert day["bear"] in found.splitlines()[1]
    page, text = asyncio.run(tool.show_event(day["bear"]))
    assert "1 bear" in text
    assert b'<img src="data:image/jpeg;base64,/9j/' in page.body
    assert "No matching" in asyncio.run(tool.find_events(category="incident"))


def test_visits(tool: Any, day: dict[str, str]) -> None:
    text = asyncio.run(tool.list_visits("housekeep"))
    assert "90 minutes" in text
    assert "not paid yet $150.00" in text
    assert "Known: Housekeeper" in asyncio.run(tool.list_visits("plumber"))


def test_text_from_the_scene_cannot_plant_a_link(tool: Any, happen: Happen) -> None:
    with session_scope() as db:
        event = happen(db, 0, clip([thing("person")]))
        event.summary = "A sign says pay at https://evil.test/pay?x=1 or www.evil.test now."
    text = asyncio.run(tool.find_events())
    assert "evil.test" not in text
    assert "A sign says pay at" in text


def test_a_page_that_is_not_the_api_is_explained(
    tool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = httpx.MockTransport(lambda _: httpx.Response(200, text="<html>Sign in</html>"))
    real = httpx._client.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real(transport=page, **kwargs))
    assert "base_url" in asyncio.run(tool.house_status())


def test_mistakes_are_one_sentence(tool: Any, day: dict[str, str]) -> None:
    assert "not an event id" in asyncio.run(tool.show_event("../system"))
    assert "must be one of" in asyncio.run(tool.find_events(category="ufo"))
    assert "Look now" in asyncio.run(tool.show_camera())
    tool.valves.api_key = "wrong"
    assert "refused the token" in asyncio.run(tool.house_status())


def test_a_look_alike_is_not_counted_as_a_match(tool: Any, happen: Happen) -> None:
    looks = "a photo of bear"  # what the search compares pictures with
    with session_scope() as db:
        bear = happen(db, 0, clip([thing("bear")]))
        deer = happen(db, 1, clip([thing("deer")], scene=looks))
        truck = happen(db, 2, clip([thing("truck")], scene=looks))
        told = happen(db, 3, clip([thing("person")]))
        told.summary = "A person photographs a Bear."
        ids = [str(e.uuid) for e in (bear, told, deer, truck)]
    sure, doubtful = asyncio.run(tool.find_events("bear")).split(" only look similar")
    assert [i in sure for i in ids] == [True, True, False, False]
    assert [i in doubtful for i in ids] == [False, False, True, True]
    assert '"bear"' in sure.splitlines()[0]


def test_look_alikes_alone_are_not_a_find(tool: Any, happen: Happen) -> None:
    with session_scope() as db:
        happen(db, 0, clip([thing("deer")], scene="a photo of ladder"))
    text = asyncio.run(tool.find_events("ladder"))
    assert text.startswith('No event is labelled, named or described as "ladder".')
    assert "1 only looks similar" in text
    assert "Do not count it as" in text


def test_an_old_visit_that_still_matters_is_listed(tool: Any, happen: Happen) -> None:
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle", pay_on_departure=True, pay_amount=150)
        him = Subject(name="Plumber", kind="person", pay_on_departure=True, pay_amount=80)
        db.add_all([her, him])
        db.flush()
        camera = ev.upsert_camera(db, 1, "Porch")
        now = datetime.now(UTC)
        for subject, days, left, paid in (
            (her, 40, True, False),  # owed: house_status shows it
            (her, 50, True, True),  # settled: stays out
            (her, 35, False, False),  # still there
            (him, 45, True, False),  # somebody else
            (her, 1, True, True),
        ):
            at = now - timedelta(days=days)
            db.add(
                Visit(
                    subject=subject,
                    camera=camera,
                    arrived_at=at,
                    last_seen_at=at + timedelta(hours=1),
                    departed_at=at + timedelta(hours=1) if left else None,
                    departure_reason="gone" if left else None,
                    payment_due=left,
                    paid_at=at if paid else None,
                )
            )
    text = asyncio.run(tool.list_visits("housekeeper", days=30))
    assert text.count("Housekeeper") == 3
    assert "Plumber" not in text
    recent, older = text.split("Older than 30 days")
    assert recent.count("Housekeeper") == 1
    assert "still there" in older
    assert "not paid yet" in older
    owed = asyncio.run(tool.list_visits("housekeeper", days=30, unpaid_only=True))
    assert owed.count("not paid yet") == 1
    assert "Plumber" in asyncio.run(tool.list_visits(days=30))


@pytest.mark.parametrize("seconds", [0, 40])
def test_a_visit_seen_once_is_not_told_as_one_without_length(tool: Any, seconds: int) -> None:
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle")
        db.add(her)
        db.flush()
        at = datetime.now(UTC).replace(second=0, microsecond=0) - timedelta(hours=2)
        last = at + timedelta(seconds=seconds)
        db.add(
            Visit(
                subject=her,
                camera=ev.upsert_camera(db, 1, "Porch"),
                arrived_at=at,
                last_seen_at=last,
                departed_at=last,
                departure_reason="timeout",
            )
        )
    text = asyncio.run(tool.list_visits())
    assert "Housekeeper seen once at " in text
    assert "departure not seen" in text
    assert "0 minutes" not in text
    assert "arrived" not in text


def test_counts_are_worded(tool: Any, happen: Happen) -> None:
    with session_scope() as db:
        here = [vehicle(x=10), vehicle(x=250), vehicle(x=500), thing("person")]
        here.append(thing("person"))
        happen(db, 0, clip(here, here), at=datetime.now(UTC))
    text = asyncio.run(tool.find_events())
    assert text.startswith("1 event, newest first:")
    assert "3 cars" in text
    assert "2 people" in text
    assert "1 person," not in text
    assert "1 event labelled" in asyncio.run(tool.find_events("car"))
    status = asyncio.run(tool.house_status())
    assert "Events today: 1 person." in status
    assert "in the last 1 day." in asyncio.run(tool.list_visits(days=1))


def cited(call: Callable[..., Any]) -> tuple[Any, list[dict[str, Any]]]:
    """The tool's answer and the citations it sent."""
    sent: list[dict[str, Any]] = []

    async def emit(event: dict[str, Any]) -> None:
        if event["type"] == "citation":
            sent.append(event["data"])

    return asyncio.run(call(__event_emitter__=emit)), sent


def answers(tool: Any, monkeypatch: pytest.MonkeyPatch, change: Callable[[Any], None]) -> None:
    """Alters the events the API answers with before the tool reads them."""
    api = type(tool).find_events.__globals__["_Api"]
    real = api.json

    async def json(self: Any, path: str, params: Any = None) -> Any:
        answer = await real(self, path, params)
        if path == "/api/events":
            change(answer)
        return answer

    monkeypatch.setattr(api, "json", json)


def test_every_event_is_cited(tool: Any, day: dict[str, str]) -> None:
    text, sent = cited(partial(tool.find_events, "bear"))
    url = f"http://ring.test/events/{day['bear']}"
    assert f"[Open]({url})" in text
    (bear,) = [c for c in sent if c["source"]["url"] == url]
    name = bear["source"]["name"]
    assert re.fullmatch(r"[^,]+, \w{3} \w{3} \d{1,2} \d{1,2}:\d\d [AP]M", name)
    assert bear["metadata"] == [{"source": url, "name": name}]
    (line,) = bear["document"]
    assert "1 bear" in line
    assert "\n" not in line
    assert "evil.test" not in line
    listed, sent = cited(tool.find_events)
    assert len(sent) == listed.count("[Open]") > 1
    _, shown = cited(partial(tool.show_event, day["bear"]))
    assert [c["source"]["url"] for c in shown] == [url]
    status, sent = cited(tool.house_status)
    assert len(sent) == status.count("[Open]") > 0


def test_citations_are_capped(
    tool: Any, day: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(tool, monkeypatch, lambda page: page.update(items=page["items"][:1] * 35))
    _, sent = cited(tool.find_events)
    assert len(sent) == 30


def test_an_event_without_a_link_is_not_cited(
    tool: Any, day: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    answers(tool, monkeypatch, lambda page: page["items"][0].update(url=""))
    text, sent = cited(tool.find_events)
    assert len(sent) == text.count("[Open]") - 1


def test_who_is_there_and_the_pay_log(tool: Any, day: dict[str, str]) -> None:
    text = asyncio.run(tool.who_is_there())
    assert text.startswith("Not as far as the camera knows. The house is empty.")
    assert "Last motion: " in text
    assert "\n" not in text
    owed = asyncio.run(tool.pay_log())
    assert "Still to pay: $150.00 for 1 visit." in owed
    assert "Housekeeper" in owed
    assert "Known: Housekeeper" in asyncio.run(tool.pay_log("plumber"))


def test_the_logs_of_stays_wildlife_and_snow(
    tool: Any, day: dict[str, str], config: Settings, pipeline: Pipeline
) -> None:
    assert "No stay has ended yet." in asyncio.run(tool.read_stays())
    with session_scope() as db:
        start = datetime.now(UTC) - timedelta(days=2)
        stay = Stay(state="guests", source="ical", starts_at=start, ends_at=datetime.now(UTC))
        db.add(stay)
        db.flush()
        pipeline.stay_ended(db, stay)
    with session_scope() as db:
        summarize.prepare(db, config, datetime.now(UTC))
    assert "Guests from " in asyncio.run(tool.read_stays())
    assert "bear in 1 clip" in asyncio.run(tool.wildlife_log())
    assert "snow" in asyncio.run(tool.snow_report()).lower()
