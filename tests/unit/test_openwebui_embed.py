"""What the tool shows and says, with the API's answers canned. No database."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.responses import HTMLResponse

UUID = "0b7c3f0e-1c1a-4a7e-9d6b-2f6f4a1b9c10"
CAMERA = 'Front <b> & "Side"'
AT = "2026-01-05T17:30:00+00:00"
EVENT = {
    "uuid": UUID,
    "camera": CAMERA,
    "occurred_at": AT,
    "labels": {"bear": 1},
    "subjects": [],
    "alerts": [],
    "summary": "Salt & <pepper>",
    "url": "http://ring.test/events/1",
    "frames": [],
    "has_poster": True,
}
ANSWERS: dict[str, Any] = {
    "/api/system": {"public_url": "http://ring.test", "timezone": "UTC"},
    "/api/cameras": [{"uuid": UUID, "name": CAMERA, "snapshot_at": AT}],
    f"/api/events/{UUID}": EVENT,
}


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch) -> Any:
    path = Path(__file__).parents[2] / "integrations/openwebui/ring_detector_tools.py"
    spec = importlib.util.spec_from_file_location("ring_detector_tools", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path in ANSWERS:
            return httpx.Response(200, json=ANSWERS[request.url.path])
        return httpx.Response(200, content=b"\xff\xd8\xff")

    real = httpx.AsyncClient
    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(answer), **kwargs),
    )
    return module.Tools()


def shown(answer: Any) -> tuple[str, str]:
    """The page the person sees and the text the model gets."""
    page, text = answer
    assert isinstance(page, HTMLResponse)
    assert page.headers["content-disposition"] == "inline"
    html = bytes(page.body).decode()
    assert '<img src="data:image/jpeg;base64,/9j/"' in html
    assert "prefers-color-scheme" in html
    assert "iframe:height" in html
    assert "<b>" not in html
    return html, text


def test_the_camera_picture_is_embedded(tool: Any) -> None:
    html, text = shown(asyncio.run(tool.show_camera()))
    assert "Front &lt;b&gt; &amp; &quot;Side&quot;" in html
    assert "Mon Jan 05 2026, 5:30 PM" in html
    assert text.startswith(f"{CAMERA}, picture taken Mon Jan 05 2026")


def test_the_event_picture_is_embedded_with_its_summary(tool: Any) -> None:
    html, text = shown(asyncio.run(tool.show_event(UUID)))
    assert "Front &lt;b&gt; &amp; &quot;Side&quot;" in html
    assert "Salt &amp; pepper" in html  # the angle brackets are cleaned away before escaping
    assert "1 bear" in text
    assert "base64" not in text


SUMMARY = {
    "uuid": UUID,
    "day": "2026-01-05",
    "starts_at": "2026-01-05T00:00:00+00:00",
    "facts": "3 clips: 3 people.",
    "text": "A van came. [Pay](http://evil.test) at www.evil.test",
    "written_by": "small",
    "status": "done",
}
VISIT = {
    "uuid": UUID,
    "subject": "Ann",
    "subject_uuid": UUID,
    "arrived_at": AT,
    "departed_at": None,
    "departure_reason": None,
    "minutes": 5,
    "payment_due": False,
    "amount": None,
    "paid_at": None,
    "summary": "Ann carried boxes in. See https://evil.test/x",
}
OVERVIEW = {
    "here_now": [],
    "scenes": [],
    "to_pay": [],
    "today": {"counts": {}},
    "last_event_at": None,
    "notable": [],
    "summary": SUMMARY,
    "house": {"state": "guests", "source": "ical", "since": None, "until": None},
}


def test_the_status_starts_with_the_newest_summary(
    tool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(ANSWERS, "/api/overview", OVERVIEW)
    text = asyncio.run(tool.house_status())
    assert text.splitlines()[0].startswith("Mon Jan 05 2026: A van came.")
    assert "evil.test" not in text
    assert "Guests are at the house (the booking calendar)." in text
    assert "[Pay]" not in text


def test_the_days_are_read_with_their_facts_and_a_link(
    tool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(ANSWERS, "/api/summaries", [SUMMARY, {**SUMMARY, "text": None}])
    told, bare = asyncio.run(tool.read_summaries(3)).splitlines()[1:]
    assert "A van came." in told
    assert "3 clips: 3 people." in told
    assert "[Open](http://ring.test/activity?day=2026-01-05)" in told
    assert "evil.test" not in told
    assert "A van came." not in bare
    assert "3 clips: 3 people." in bare
    monkeypatch.setitem(ANSWERS, "/api/summaries", [])
    assert asyncio.run(tool.read_summaries()) == "No summaries for the last 7 days."


def test_a_visit_says_what_happened_in_it(tool: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ANSWERS, "/api/visits", {"items": [VISIT], "next": None})
    monkeypatch.setitem(ANSWERS, "/api/overview", OVERVIEW)
    text = asyncio.run(tool.list_visits())
    assert "Ann carried boxes in." in text
    assert "evil.test" not in text


HERE = {**VISIT, "arrived_at": AT}


def test_who_is_there_is_one_line(tool: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    view = OVERVIEW | {"here_now": [HERE], "last_event_at": AT}
    monkeypatch.setitem(ANSWERS, "/api/overview", view)
    text = asyncio.run(tool.who_is_there())
    assert "\n" not in text
    assert text.startswith("Yes. Guests are at the house (the booking calendar).")
    assert "Ann since Mon Jan 05 2026, 5:30 PM" in text
    assert "Last motion: Mon Jan 05 2026, 5:30 PM." in text
    empty = {"state": "empty", "source": "none", "since": AT, "until": None}
    monkeypatch.setitem(ANSWERS, "/api/overview", OVERVIEW | {"house": empty})
    text = asyncio.run(tool.who_is_there())
    assert text.startswith("Not as far as the camera knows. The house is empty (since Mon Jan 05")
    assert "No motion is stored." in text


REPORT = {
    "uuid": UUID,
    "state": "guests",
    "starts_at": AT,
    "ends_at": "2026-01-07T15:00:00+00:00",
    "facts": "Guests from Mon 5 Jan to Wed 7 Jan (2 nights). Wildlife: bear (2 clips).",
    "text": "A bear came by. See www.evil.test",
    "written_by": "small",
    "status": "done",
    "turnover": [
        VISIT
        | {
            "subject": "Sam",
            "departed_at": "2026-01-07T18:00:00+00:00",
            "departure_reason": "seen_leaving",
            "minutes": 120,
            "payment_due": True,
            "amount": "150.00",
            "summary": None,
        }
    ],
}


def test_the_stays_are_read_with_their_turnover(tool: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(ANSWERS, "/api/overview", OVERVIEW)
    monkeypatch.setitem(ANSWERS, "/api/stays", {"items": [REPORT], "next": None})
    text = asyncio.run(tool.read_stays())
    assert text.splitlines()[0] == "Now: Guests are at the house (the booking calendar)."
    assert "A bear came by." in text
    assert "bear (2 clips)" in text
    assert "Sam arrived" in text
    assert "not paid yet $150.00" in text
    assert "evil.test" not in text
    monkeypatch.setitem(ANSWERS, "/api/stays", {"items": [], "next": None})
    assert "No stay has ended yet." in asyncio.run(tool.read_stays())


def test_the_pay_log_adds_up(tool: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    owed = REPORT["turnover"][0]
    paid = owed | {"uuid": "1" * 32, "paid_at": AT, "amount": "100.50"}

    def answer(path: str, params: Any) -> Any:
        return [owed] if params.get("unpaid") == "true" else [paid]

    visits(tool, monkeypatch, answer)
    text = asyncio.run(tool.pay_log())
    assert "Still to pay: $150.00 for 1 visit." in text
    assert "Paid in the last 90 days: $100.50 for 1 visit." in text
    assert "Sam arrived" in text
    visits(tool, monkeypatch, lambda path, params: [])
    assert asyncio.run(tool.pay_log()) == "Nothing to pay, and nothing paid in the last 90 days."


def visits(tool: Any, monkeypatch: pytest.MonkeyPatch, items: Any) -> None:
    """Answers /api/visits by its parameters."""
    api = type(tool).house_status.__globals__["_Api"]
    real = api.json

    async def json(self: Any, path: str, params: Any = None) -> Any:
        if path != "/api/visits":
            return await real(self, path, params)
        sent = {k: str(v).lower() for k, v in (params or {}).items()}
        return {"items": items(path, sent), "next": None}

    monkeypatch.setattr(api, "json", json)


def test_the_wildlife_log_says_each_month(tool: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    shot = {"event": UUID, "at": AT, "score": 0.9, "frame": None, "has_clip": True}
    species = [
        {"label": "bear", "clips": 4, "best": [shot]},
        {"label": "deer", "clips": 1, "best": []},
    ]
    page = {"items": [{"month": "2026-01", "species": species}], "next": None}
    monkeypatch.setitem(ANSWERS, "/api/wildlife", page)
    text = asyncio.run(tool.wildlife_log())
    assert "January 2026: bear in 4 clips, deer in 1 clip." in text
    assert f"[Open](http://ring.test/events/{UUID}) (id {UUID})" in text
    monkeypatch.setitem(ANSWERS, "/api/wildlife", {"items": [], "next": None})
    assert asyncio.run(tool.wildlife_log()) == "No wild animal is in the log."


def test_the_snow_picture_is_embedded(tool: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    picture = {"uuid": UUID, "day": "2026-01-05", "at": AT, "camera": CAMERA}
    snow = {"on": True, "line": "Snow on the ground.", "items": [picture], "next": None}
    monkeypatch.setitem(ANSWERS, "/api/snow", snow)
    html, text = shown(asyncio.run(tool.snow_report()))
    assert "Front &lt;b&gt;" in html
    assert text.startswith("Snow on the ground.")
    monkeypatch.setitem(ANSWERS, "/api/snow", snow | {"on": False, "items": []})
    assert asyncio.run(tool.snow_report()) == "Snow on the ground."
