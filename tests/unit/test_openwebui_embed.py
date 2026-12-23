"""The picture the person in the chat sees. No database: the API's answers are canned."""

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
