"""Sends one notification to ntfy or by email. The outbox decides what and when."""

from __future__ import annotations

import base64
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage

import httpx

from ring_detector.config import Settings

NTFY_PRIORITY = {"default": "3", "high": "4", "urgent": "5"}

# Attachments are off (ntfy's own default), too large or over quota: the words still go.
# https://github.com/binwiederhier/ntfy/blob/main/server/errors.go
NO_PICTURE = {400, 413, 429}


class SendError(Exception):
    """The channel refused or could not be reached."""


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


def channels(settings: Settings) -> list[str]:
    found = ["ntfy"] if settings.ntfy_url else []
    return [*found, "email"] if settings.email_enabled else found


def _header(value: str) -> str:
    """ntfy reads RFC 2047 for anything outside ASCII. https://docs.ntfy.sh/publish/#message-title"""
    value = " ".join(value.split())
    if value.isascii():
        return value
    return f"=?UTF-8?B?{base64.b64encode(value.encode()).decode()}?="


def send(settings: Settings, channel: str, message: Message) -> None:
    try:
        if channel == "ntfy":
            _ntfy(settings, message)
        elif channel == "email":
            _email(settings, message)
        else:
            raise SendError(f"unknown channel {channel}")
    # httpx puts the URL, so the ntfy topic, into its messages; the topic is a secret.
    except httpx.HTTPStatusError as err:
        raise SendError(f"{channel} answered {err.response.status_code}") from err
    except (httpx.HTTPError, httpx.InvalidURL) as err:
        raise SendError(f"{channel} cannot be reached ({type(err).__name__})") from err
    except (smtplib.SMTPException, OSError) as err:
        raise SendError(f"{type(err).__name__}: {err}") from err


def _ntfy(settings: Settings, m: Message) -> None:
    headers = {"Title": _header(m.title), "Priority": NTFY_PRIORITY.get(m.priority, "3")}
    if m.tags:
        headers["Tags"] = m.tags
    actions = []
    # A plain http address is usually one of the home network, and a dead tap away from it.
    if m.link.startswith("https://"):
        headers["Click"] = m.link
        actions.append(f"view, Open, {m.link}")
    if m.action_url:
        # Commas and semicolons separate actions, and ntfy refuses the whole message over one.
        url = m.action_url.replace(",", "%2C").replace(";", "%3B")
        actions.append(f"view, {m.action_label.replace(',', ' ')}, {url}")
    if actions:
        headers["Actions"] = _header("; ".join(actions))
    if settings.ntfy_token:
        headers["Authorization"] = f"Bearer {settings.ntfy_token.get_secret_value()}"
    if m.picture:
        pictured = headers | {"Message": _header(m.body), "Filename": "camera.jpg"}
        sent = httpx.put(settings.ntfy_url, content=m.picture, headers=pictured, timeout=20)
        if sent.status_code not in NO_PICTURE:
            sent.raise_for_status()
            return
    httpx.put(
        settings.ntfy_url, content=m.body.encode(), headers=headers, timeout=20
    ).raise_for_status()


def _email(settings: Settings, m: Message) -> None:
    mail = EmailMessage()
    mail["Subject"] = " ".join(m.title.split())
    mail["From"] = settings.email_from or settings.smtp_user
    mail["To"] = settings.email_to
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
