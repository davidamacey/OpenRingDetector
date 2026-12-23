"""What leaves the machine: alerts and files."""

from __future__ import annotations

import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import httpx
import pytest

from ring_detector.config import Settings
from ring_detector.services import notify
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
        "José\narrived", "Here", picture=b"jpg", link="https://x/1", action_label="Pay, now",
        action_url="https://pay.test",
    )  # fmt: skip
    notify.send(settings(ntfy_url="http://ntfy.test/ring"), "ntfy", message)
    assert all(v.isascii() and "\n" not in v for v in put.headers.values())
    assert put.headers["Title"].startswith("=?UTF-8?B?")
    assert put.headers["Actions"] == "view, Open, https://x/1; view, Pay now, https://pay.test"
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


@pytest.mark.parametrize(
    ("link", "opens"),
    [("http://localhost:9554/events/x", False), ("https://ring.example/events/x", True)],
)
def test_the_open_link_is_sent_only_over_https(
    monkeypatch: pytest.MonkeyPatch, link: str, opens: bool
) -> None:
    put = Put()
    monkeypatch.setattr(httpx, "put", put)
    message = notify.Message("a", "b", link=link, action_label="Pay", action_url="https://p.test")
    notify.send(settings(ntfy_url="http://ntfy.test/ring"), "ntfy", message)
    assert put.headers.get("Click") == (link if opens else None)
    actions = [f"view, Open clip, {link}"] if opens else []
    assert put.headers["Actions"] == "; ".join([*actions, "view, Pay, https://p.test"])


def test_a_token_is_sent_as_a_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    put = Put()
    monkeypatch.setattr(httpx, "put", put)
    config = settings(ntfy_url="http://ntfy.test/ring", ntfy_token="tk_example")
    notify.send(config, "ntfy", notify.Message("a", "b", picture=b"jpg"))
    assert put.headers["Authorization"] == "Bearer tk_example"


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


def test_files_stay_inside_the_archive(tmp_path: Path) -> None:
    archive = Archive(settings(archive_dir=tmp_path / "archive"))
    archive.write("frames/a.jpg", b"x")
    assert archive.path("frames/a.jpg").read_bytes() == b"x"
    for bad in ("../tokens/token.cache", "/etc/passwd", "frames/../../x"):
        with pytest.raises(OutsideArchive):
            archive.path(bad)
