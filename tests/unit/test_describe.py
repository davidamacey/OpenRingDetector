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


def answer(
    monkeypatch: pytest.MonkeyPatch, message: dict[str, Any], finish: str = "stop"
) -> list[dict[str, Any]]:
    """The server answers with this message; returns the request bodies it got."""
    sent: list[dict[str, Any]] = []
    body = {"choices": [{"message": message, "finish_reason": finish}]}

    def post(url: str, json: dict[str, Any], **_: Any) -> httpx.Response:
        sent.append(json)
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return sent


def call(arguments: str) -> dict[str, Any]:
    function = {"name": "describe", "arguments": arguments}
    return {"content": None, "tool_calls": [{"type": "function", "function": function}]}


def small() -> describe.OpenAICompatible:
    return describe.OpenAICompatible("http://llm.test/v1", "small", "")


def test_the_answer_is_a_forced_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = answer(monkeypatch, call(GOOD), "tool_calls")
    assert small().describe(b"jpg", "").summary == "A car came."
    [body] = sent
    assert body["tool_choice"] == {"type": "function", "function": {"name": "describe"}}
    [tool] = body["tools"]
    assert tool["function"]["name"] == "describe"
    assert tool["function"]["parameters"] == describe.Description.model_json_schema()
    assert (body["reasoning_effort"], body["max_tokens"]) == ("low", 4000)
    assert "response_format" not in body


@pytest.mark.parametrize("content", [GOOD, f"```json\n{GOOD}\n```", f"```\n{GOOD}\n```\n"])
def test_an_answer_written_as_text_is_read_too(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    answer(monkeypatch, {"content": content, "tool_calls": []})
    assert small().describe(b"jpg", "").summary == "A car came."


@pytest.mark.parametrize("message", [call(GOOD), {"content": GOOD}, {"content": None}])
def test_an_answer_cut_off_by_the_token_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch, message: dict[str, Any]
) -> None:
    answer(monkeypatch, message, "length")
    with pytest.raises(describe.DescribeError, match="length"):
        small().describe(b"jpg", "")
