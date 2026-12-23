"""The vision model client. No server is called."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from ring_detector.config import Settings
from ring_detector.services import describe


def reply(content: str) -> Any:
    body = {"choices": [{"message": {"content": content}}]}
    return lambda url, **_: httpx.Response(200, json=body, request=httpx.Request("POST", url))


GOOD = json.dumps({"summary": "A car came.", "incident": "none", "incident_reason": ""})


def test_the_next_provider_answers_when_the_first_cannot(monkeypatch: pytest.MonkeyPatch) -> None:
    class Down:
        name = "down"

        def describe(self, sheet: bytes, notes: str) -> describe.Description:
            raise describe.DescribeError("down")

    monkeypatch.setattr(httpx, "post", reply(GOOD))
    up = describe.OpenAICompatible("http://llm.test/v1", "small", "")
    text, by = describe.describe([Down(), up], b"jpg", "")
    assert (text.incident, by) == ("none", "small")


@pytest.mark.parametrize("bad", ["", "not json", '{"summary": "x", "incident": "maybe"}'])
def test_an_answer_outside_the_schema_is_refused(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setattr(httpx, "post", reply(bad))
    with pytest.raises(describe.DescribeError):
        describe.OpenAICompatible("http://llm.test/v1", "small", "").describe(b"jpg", "")


def test_nothing_is_described_unless_set_up() -> None:
    settings = Settings(_env_file=None, vlm_url="", anthropic_api_key=None)
    assert describe.providers(settings) == []
