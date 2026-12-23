"""What leaves the machine: alerts, descriptions, files."""

from __future__ import annotations

import json
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import httpx
import pytest

from ring_detector.config import Settings
from ring_detector.services import describe, notify
from ring_detector.services.storage import Archive, OutsideArchive


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


class Put:
    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.headers: dict[str, str] = {}
        self.content = b""

    def __call__(self, url: str, content: bytes, headers: dict[str, str], timeout: float) -> Any:
        self.headers, self.content = headers, content
        status = 400 if content == b"unwanted" else self.status
        return httpx.Response(status, request=httpx.Request("PUT", url))


def test_ntfy_headers_survive_accents_and_newlines(monkeypatch: pytest.MonkeyPatch) -> None:
    put = Put()
    monkeypatch.setattr(httpx, "put", put)
    message = notify.Message(
        "José\narrived", "Here", picture=b"jpg", link="http://x/1", action_label="Pay, now",
        action_url="https://pay.test",
    )  # fmt: skip
    notify.send(settings(ntfy_url="http://ntfy.test/ring"), "ntfy", message)
    assert all(v.isascii() and "\n" not in v for v in put.headers.values())
    assert put.headers["Title"].startswith("=?UTF-8?B?")
    assert put.headers["Actions"] == "view, Open, http://x/1; view, Pay now, https://pay.test"
    assert put.content == b"jpg"


def test_a_server_without_attachments_gets_the_words(monkeypatch: pytest.MonkeyPatch) -> None:
    put = Put()
    monkeypatch.setattr(httpx, "put", put)
    message = notify.Message("Bear", "Porch, 9:14 PM", picture=b"unwanted")
    notify.send(settings(ntfy_url="http://ntfy.test/ring"), "ntfy", message)
    assert put.content == b"Porch, 9:14 PM"
    assert "Filename" not in put.headers


def test_a_payment_link_with_a_comma_stays_one_action(monkeypatch: pytest.MonkeyPatch) -> None:
    put = Put()
    monkeypatch.setattr(httpx, "put", put)
    message = notify.Message("a", "b", action_label="Pay", action_url="https://p.test/?n=a,b;c")
    notify.send(settings(ntfy_url="http://ntfy.test/ring"), "ntfy", message)
    assert put.headers["Actions"] == "view, Pay, https://p.test/?n=a%2Cb%3Bc"


def test_a_mistyped_address_is_reported() -> None:
    with pytest.raises(notify.SendError):
        notify.send(settings(ntfy_url="http://ntfy:port/x"), "ntfy", notify.Message("a", "b"))


def test_a_refused_alert_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "put", Put(500))
    with pytest.raises(notify.SendError):
        notify.send(settings(ntfy_url="http://ntfy.test/ring"), "ntfy", notify.Message("a", "b"))


def test_email_uses_tls_and_carries_the_picture(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    sent: list[EmailMessage] = []

    class Smtp:
        def __init__(self, host: str, port: int, timeout: float) -> None: ...
        def __enter__(self) -> Smtp:
            return self

        def __exit__(self, *_: object) -> None: ...
        def starttls(self, context: Any) -> None:
            calls.append("tls")

        def login(self, user: str, password: str) -> None:
            calls.append("login")

        def send_message(self, mail: EmailMessage) -> None:
            sent.append(mail)

    monkeypatch.setattr(smtplib, "SMTP", Smtp)
    s = settings(
        smtp_host="mail.test", smtp_user="u@x.test", smtp_password="p", email_to="o@x.test"
    )
    notify.send(s, "email", notify.Message("Arrived", "Now", picture=b"jpg"))
    assert calls == ["tls", "login"]
    assert [p.get_content_type() for p in sent[0].walk()][-1] == "image/jpeg"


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
    assert describe.providers(settings(vlm_url="", anthropic_api_key=None)) == []


def test_files_stay_inside_the_archive(tmp_path: Path) -> None:
    archive = Archive(settings(archive_dir=tmp_path / "archive"))
    archive.write("frames/a.jpg", b"x")
    assert archive.path("frames/a.jpg").read_bytes() == b"x"
    for bad in ("../tokens/token.cache", "/etc/passwd", "frames/../../x"):
        with pytest.raises(OutsideArchive):
            archive.path(bad)
