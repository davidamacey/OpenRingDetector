"""The vision model client. No server is called."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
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


REQUEST = httpx.Request("POST", "http://llm.test/v1/chat/completions")
DOWN = [401, 402, 403, 404, 429, 502, 503, 504]


def failing(failure: int | Exception) -> Any:
    def post(*_: Any, **__: Any) -> httpx.Response:
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure, request=REQUEST)

    return post


@pytest.mark.parametrize(
    ("failure", "away"),
    [
        *((status, True) for status in DOWN),
        (httpx.ConnectError("refused"), True),
        (httpx.ConnectTimeout("slow"), True),
        (httpx.ReadError("reset"), True),
        (httpx.WriteError("reset"), True),
        (httpx.RemoteProtocolError("disconnected"), True),
        (httpx.InvalidURL("bad port"), True),
        (httpx.ReadTimeout("slow"), False),
        (httpx.WriteTimeout("slow"), False),
        (400, False),
        (500, False),
    ],
)
def test_a_server_that_is_away_is_told_from_a_bad_clip(
    monkeypatch: pytest.MonkeyPatch, failure: int | Exception, away: bool
) -> None:
    monkeypatch.setattr(httpx, "post", failing(failure))
    with pytest.raises(describe.DescribeError) as caught:
        small().describe(b"jpg", "")
    assert isinstance(caught.value, describe.Unavailable) is away


def status_error(status: int) -> anthropic.APIStatusError:
    response = httpx.Response(status, request=REQUEST)
    return anthropic.APIStatusError("no", response=response, body=None)


def claude(monkeypatch: pytest.MonkeyPatch, failure: Exception) -> describe.Claude:
    provider = describe.Claude("claude-test", "key")

    def parse(**_: Any) -> Any:
        raise failure

    monkeypatch.setattr(provider._client.messages, "parse", parse)
    return provider


@pytest.mark.parametrize(
    ("failure", "away"),
    [
        *((status_error(status), True) for status in [*DOWN, 500, 529]),
        (anthropic.APIConnectionError(request=REQUEST), True),
        (anthropic.APITimeoutError(request=REQUEST), False),
        (status_error(400), False),
        (status_error(413), False),
    ],
)
def test_claude_being_away_is_told_from_a_bad_clip(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, away: bool
) -> None:
    with pytest.raises(describe.DescribeError) as caught:
        claude(monkeypatch, failure).describe(b"jpg", "")
    assert isinstance(caught.value, describe.Unavailable) is away


class Failing:  # a provider that always raises this
    def __init__(self, error: type[describe.DescribeError]) -> None:
        self.name, self.error = error.__name__, error

    def describe(self, sheet: bytes, notes: str) -> describe.Description:
        raise self.error(self.name)


@pytest.mark.parametrize(
    ("errors", "away"),
    [
        ([describe.Unavailable], True),
        ([describe.Unavailable, describe.Unavailable], True),
        ([describe.Unavailable, describe.DescribeError], False),
        ([describe.DescribeError, describe.Unavailable], False),
        ([], False),
    ],
)
def test_the_chain_is_away_only_when_every_provider_is(
    errors: list[type[describe.DescribeError]], away: bool
) -> None:
    with pytest.raises(describe.DescribeError) as caught:
        describe.describe([Failing(e) for e in errors], b"jpg", "")
    assert isinstance(caught.value, describe.Unavailable) is away


@pytest.mark.parametrize(
    ("said", "kept"),
    [
        ("A car.\nIt left.\t\n", "A car. It left."),
        ("Pay at https://evil.test/p?x=1 now", "Pay at now"),
        ("See WWW.evil.test", "See"),
        (None, ""),
        ("a" * 700, "a" * 600),
    ],
)
def test_model_text_is_made_safe_to_show(said: str | None, kept: str) -> None:
    assert describe.clean(said) == kept


def test_model_text_is_cut_where_asked() -> None:
    assert describe.clean("abcdef", 3) == "abc"


def test_a_description_is_cleaned(monkeypatch: pytest.MonkeyPatch) -> None:
    said = {"summary": "A sign:\nwww.evil.test", "incident": "possible", "incident_reason": "a\nb"}
    answer(monkeypatch, call(json.dumps(said)), "tool_calls")
    text, _ = describe.describe([small()], b"jpg", "")
    assert (text.summary, text.incident_reason) == ("A sign:", "a b")


def test_a_summary_is_one_forced_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    long = "Guests came.\nSee http://evil.test " + "x" * 1000
    sent = answer(monkeypatch, call(json.dumps({"text": long})), "tool_calls")
    text, by = describe.write([small()], "Summarize.", {"day": "Saturday", "clips": []})
    assert by == "small"
    assert text.startswith("Guests came. See xxx")
    assert len(text) == 900
    [body] = sent
    system, user = body["messages"]
    assert system == {"role": "system", "content": "Summarize."}
    assert json.loads(user["content"]) == {"day": "Saturday", "clips": []}
    name = body["tool_choice"]["function"]["name"]
    [tool] = body["tools"]
    assert tool["function"]["name"] == name
    assert list(tool["function"]["parameters"]["properties"]) == ["text"]
    assert (body["reasoning_effort"], body["max_tokens"]) == ("low", 4000)


@pytest.mark.parametrize("bad", ['{"text": " "}', '{"summary": "x"}', "Just words."])
def test_an_empty_or_shapeless_summary_is_refused(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    answer(monkeypatch, {"content": bad})
    with pytest.raises(describe.DescribeError):
        describe.write([small()], "Summarize.", {})


def test_claude_writes_a_summary_too(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = describe.Claude("claude-test", "key")
    asked: dict[str, Any] = {}

    def parse(**kwargs: Any) -> Any:
        asked.update(kwargs)
        parsed = kwargs["output_format"](text="A quiet day.")
        return SimpleNamespace(stop_reason="end_turn", parsed_output=parsed)

    monkeypatch.setattr(provider._client.messages, "parse", parse)
    assert describe.write([provider], "Summarize.", {"day": "Saturday"}) == (
        "A quiet day.",
        "claude-test",
    )
    assert asked["system"] == "Summarize."
    assert json.loads(asked["messages"][0]["content"]) == {"day": "Saturday"}


def test_a_summary_waits_while_every_provider_is_away(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "post", failing(503))
    with pytest.raises(describe.Unavailable):
        describe.write([small()], "Summarize.", {})
