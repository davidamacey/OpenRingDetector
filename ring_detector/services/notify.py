"""Sends one notification to ntfy or by email. The outbox decides what and when."""

from __future__ import annotations

import base64
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage

import httpx

from ring_detector.config import Settings

NTFY_PRIORITY = {"low": "2", "default": "3", "high": "4", "urgent": "5"}
MAX_ACTIONS = 3  # https://docs.ntfy.sh/publish/#action-buttons

# Attachments are off (ntfy's own default), too large or over quota: the words still go.
# https://github.com/binwiederhier/ntfy/blob/main/server/errors.go
NO_PICTURE = {400, 413, 429}


class SendError(Exception):
    """The channel refused or could not be reached."""


@dataclass(frozen=True)
class Button:
    """Does something without opening anything: the phone posts `body` to `url`. ntfy only."""

    label: str
    url: str
    body: str


@dataclass
class Message:
    title: str
    body: str
    priority: str = "default"
    tags: str = ""
    link: str = ""
    action_label: str = ""
    action_url: str = ""
    picture: bytes | None = None
    buttons: tuple[Button, ...] = ()
    sequence: str = ""  # a later message with the same one replaces this one


def channels(settings: Settings) -> list[str]:
    found = ["ntfy"] if settings.ntfy_url else []
    return [*found, "email"] if settings.email_enabled else found


def house_address(settings: Settings, channel: str) -> str:
    return settings.ntfy_url.rstrip("/") if channel == "ntfy" else settings.email_to


def address(settings: Settings, channel: str, topic: str, email: str) -> str:
    """Where a person's messages go on this channel; empty when they cannot be reached on it.

    A person's topic is on the same ntfy server as the house topic.
    """
    if channel == "email":
        return email if settings.smtp_host else ""
    if not (topic and settings.ntfy_url):
        return ""
    return f"{settings.ntfy_url.rstrip('/').rsplit('/', 1)[0]}/{topic}"


def _header(value: str) -> str:
    """ntfy reads RFC 2047 for anything outside ASCII. https://docs.ntfy.sh/publish/#message-title"""
    value = " ".join(value.split())
    if value.isascii():
        return value
    return f"=?UTF-8?B?{base64.b64encode(value.encode()).decode()}?="


def send(settings: Settings, channel: str, message: Message, to: str = "") -> None:
    """`to` is a person's address; without one the message goes to the house."""
    try:
        if channel == "ntfy":
            _ntfy(settings, message, to or settings.ntfy_url)
        elif channel == "email":
            _email(settings, message, to or settings.email_to)
        else:
            raise SendError(f"unknown channel {channel}")
    # httpx puts the URL, so the ntfy topic, into its messages; the topic is a secret.
    except httpx.HTTPStatusError as err:
        raise SendError(f"{channel} answered {err.response.status_code}") from err
    except (httpx.HTTPError, httpx.InvalidURL) as err:
        raise SendError(f"{channel} cannot be reached ({type(err).__name__})") from err
    except (smtplib.SMTPException, OSError) as err:
        raise SendError(f"{type(err).__name__}: {err}") from err


def _part(value: str) -> str:
    """Commas and semicolons separate actions, and ntfy refuses the whole message over one."""
    return value.replace(",", "%2C").replace(";", "%3B")


def _actions(m: Message) -> list[str]:
    """https://docs.ntfy.sh/publish/#action-buttons"""
    opens = []
    if m.link.startswith("https://"):
        label = "Open clip" if "/events/" in m.link else "Open"
        opens.append(f"view, {label}, {_part(m.link)}")
    acts = []
    if m.action_url:
        acts.append(f"view, {m.action_label.replace(',', ' ')}, {_part(m.action_url)}")
    acts += [f"http, {b.label}, {_part(b.url)}, body={b.body}, clear=true" for b in m.buttons]
    # A tap on the alert opens the link already, so its button is the one to leave out.
    return (opens + acts if len(opens + acts) <= MAX_ACTIONS else acts)[:MAX_ACTIONS]


def _ntfy(settings: Settings, m: Message, url: str) -> None:
    headers = {"Title": _header(m.title), "Priority": NTFY_PRIORITY.get(m.priority, "3")}
    if m.tags:
        headers["Tags"] = m.tags
    if m.sequence:  # https://docs.ntfy.sh/publish/#updating-notifications
        headers["X-Sequence-ID"] = m.sequence
    # A plain http address is usually one of the home network, and a dead tap away from it.
    if m.link.startswith("https://"):
        headers["Click"] = m.link
    if actions := _actions(m):
        headers["Actions"] = _header("; ".join(actions))
    if settings.ntfy_token:
        headers["Authorization"] = f"Bearer {settings.ntfy_token.get_secret_value()}"
    if m.picture:
        pictured = headers | {"Message": _header(m.body), "Filename": "camera.jpg"}
        sent = httpx.put(url, content=m.picture, headers=pictured, timeout=20)
        if sent.status_code not in NO_PICTURE:
            sent.raise_for_status()
            return
    httpx.put(url, content=m.body.encode(), headers=headers, timeout=20).raise_for_status()


def _email(settings: Settings, m: Message, to: str) -> None:
    mail = EmailMessage()
    mail["Subject"] = " ".join(m.title.split())
    mail["From"] = settings.email_from or settings.smtp_user
    mail["To"] = to
    lines = [m.body]
    if m.action_url:
        lines.append(f"{m.action_label}: {m.action_url}")
    if m.link:
        lines.append(f"Open: {m.link}")
    mail.set_content("\n\n".join(lines))
    if m.picture:
        mail.add_attachment(m.picture, maintype="image", subtype="jpeg", filename="camera.jpg")
    implicit_tls = settings.smtp_port == 465
    host, port = settings.smtp_host, settings.smtp_port
    context = ssl.create_default_context()
    connect = (
        smtplib.SMTP_SSL(host, port, timeout=20, context=context)
        if implicit_tls
        else smtplib.SMTP(host, port, timeout=20)
    )
    with connect as smtp:
        if not implicit_tls and settings.smtp_port != 25:
            smtp.starttls(context=context)
        if settings.smtp_user and settings.smtp_password:
            smtp.login(settings.smtp_user, settings.smtp_password.get_secret_value())
        smtp.send_message(mail)
