"""Is everything set up? The checklist on the System page."""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal
from urllib.parse import urlsplit

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import alerts, people
from ring_detector.db import events as ev
from ring_detector.services import describers, notify
from ring_detector.services.days import clock_time, now
from ring_detector.services.pipeline import span
from ring_detector.vision import clip, detector, onnx

State = Literal["ok", "todo", "off", "error"]
RingStep = Literal["sign_in", "sign_in_again", "connecting", "connected", "offline"]


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    state: State
    detail: str
    help: str = ""


EXAMPLE_TOPIC = "ring_cam"  # what the first versions came with
DESCRIBE_BACK = timedelta(days=14)  # older clips the Setup page offers to describe
SHARED_NTFY = "homelab-ntfy"  # a shared server's name on its Docker network; it refuses strangers
RING: dict[str, tuple[State, str]] = {
    "listening": ("ok", "Signed in, receiving events as they happen"),
    "polling": ("ok", "Signed in. Push is down, so events arrive a few minutes late"),
    "connecting": ("todo", "Signed in. Connecting to your cameras"),
    "starting": ("ok", "Signed in. Turning on instant events"),
    "offline": ("error", "Ring cannot be reached; trying again every minute"),
    "signed_out": ("todo", "Not signed in to Ring"),
}


@dataclass(frozen=True)
class Backlog:
    waiting: int  # due within a day
    parked: int
    done: int
    failed: int
    seconds_left: int | None  # at the recent pace; None until the worker measured one


def checks(db: Session, settings: Settings) -> list[Check]:
    return [
        _worker(db),
        _ring(db, settings),
        *_backlog_line(db),
        _models(db, settings),
        _notifications(settings),
        _vehicle(db),
        _descriptions(db, settings),
        _access(settings),
    ]


def worker_alive(db: Session) -> bool:
    beat = alerts.get_state(db, "heartbeat")
    return bool(beat and (now() - beat.updated_at).total_seconds() < 90)


def _worker(db: Session) -> Check:
    if worker_alive(db):
        return Check("worker", "Monitor", "ok", "Running")
    return Check(
        "worker", "Monitor", "error", "The worker is not running", "docker compose up -d worker"
    )


def due_count(db: Session) -> int:
    """The clips that wait and are due within a day: what the header counts."""
    return ev.due_count(db, now())


def backlog(db: Session) -> Backlog | None:
    """The old events from Ring's history (`ringd history`), while any of them waits."""
    counts = ev.backlog(db, now())
    if counts is None:
        return None
    pace = alerts.get_state(db, "backfill")
    per_clip = pace.value.get("per_clip_s") if pace else None
    left = int(counts.waiting * per_clip) if per_clip and counts.waiting else None
    return Backlog(counts.waiting, counts.parked, counts.done, counts.failed, left)


def _backlog_line(db: Session) -> list[Check]:
    found = backlog(db)
    if found is None:
        return []
    detail = f"{found.waiting:,} waiting, {found.done:,} done, {found.failed:,} failed"
    if found.seconds_left is not None:
        detail += f". About {span(timedelta(minutes=math.ceil(found.seconds_left / 60)))} left"
    if found.parked:
        detail += f". {found.parked:,} parked (release them with ringd history --resume)"
    return [Check("backlog", "Old clips from Ring's history", "ok", detail)]


def _ring_state(db: Session) -> dict[str, Any]:
    saved = alerts.get_state(db, "ring")
    return saved.value if saved and saved.value.get("state") in RING else {"state": "signed_out"}


def ring_step(db: Session, settings: Settings) -> RingStep:
    """What the owner can do about Ring now."""
    state = _ring_state(db)["state"]
    if state == "signed_out":
        return "sign_in_again" if settings.ring_token_path.is_file() else "sign_in"
    if state in ("connecting", "offline"):
        return "offline" if state == "offline" else "connecting"
    return "connected"


def _ring(db: Session, settings: Settings) -> Check:
    saved, step = _ring_state(db), ring_step(db, settings)
    state, detail = RING[saved["state"]]
    if step == "sign_in_again":
        detail = "Ring no longer accepts the saved sign-in"
    elif step == "connected" and "cameras" in saved:
        names = ", ".join(saved["cameras"])
        detail += f". Cameras: {names}" if names else ". No camera found in this account"
    help_text = "docker compose run --rm worker auth" if step.startswith("sign_in") else ""
    return Check("ring", "Ring account", state, detail, help_text)


def _models(db: Session, settings: Settings) -> Check:
    names = [detector.MODEL, clip.VISION_MODEL, clip.TEXT_MODEL, clip.TOKENIZER]
    missing = [n for n in names if not (settings.models_dir / n).is_file()]
    if missing:
        return Check(
            "models",
            "Vision models",
            "error",
            "Missing: " + ", ".join(missing),
            "bash scripts/download_models.sh",
        )
    return _where_models_run(db)


def _where_models_run(db: Session) -> Check:
    """As the worker reported: the API opens none of them and has no ONNX_DEVICE of its own."""
    saved = alerts.get_state(db, "models")
    if saved is None:
        detail = "The monitor has not reported yet where they run"
        return Check("models", "Vision models", "todo", detail)
    if saved.value["device"] != "cuda":
        return Check("models", "Vision models", "ok", "Loaded on the processor, no graphics memory")
    got: dict[str, str] = saved.value["models"]
    fell_back = [name for name, provider in got.items() if provider != onnx.CUDA]
    if fell_back:
        return Check(
            "models",
            "Vision models",
            "error",
            "On the processor, not the graphics card: " + ", ".join(fell_back),
            "docker compose logs worker",
        )
    return Check("models", "Vision models", "ok", "Loaded on the graphics card")


def _phone_address(settings: Settings) -> str:
    """Where the phone gets its alerts from, as far as the settings tell.

    A public https publish address is where the phone goes too (ntfy.sh). Otherwise it is
    NTFY_BASE_URL, and without that the publish address unless it is a Docker-internal name.
    """
    publish = urlsplit(settings.ntfy_url)
    public = "." in (publish.hostname or "")
    if public and publish.scheme == "https":
        return settings.ntfy_url
    return settings.ntfy_base_url or (settings.ntfy_url if public else "")


def _ntfy_problem(settings: Settings) -> tuple[str, str] | None:
    """What is wrong with the ntfy settings, and how to fix it."""
    if settings.ntfy_url.rstrip("/").endswith("/" + EXAMPLE_TOPIC):
        return (
            f"The ntfy topic is {EXAMPLE_TOPIC}, which anyone can guess and then read your alerts",
            "Set NTFY_TOPIC in .env to a name of your own: openssl rand -hex 16",
        )
    if urlsplit(settings.ntfy_url).hostname == SHARED_NTFY and not settings.ntfy_token:
        return (
            "The shared ntfy server takes no alerts without a publish token",
            "Set NTFY_TOKEN in .env to the write token of this app",
        )
    phone = urlsplit(_phone_address(settings))
    if phone.scheme != "https" or phone.hostname in ("localhost", "127.0.0.1"):
        return (
            "Alerts work only at home: the ntfy address your phone uses is not https",
            "Set NTFY_BASE_URL in .env to the https address of your ntfy server (see the docs)",
        )
    return None


def _notifications(settings: Settings) -> Check:
    found = notify.channels(settings)
    if not found:
        return Check(
            "notifications",
            "Alerts to your phone",
            "todo",
            "No channel is set, so nothing can reach you",
            "Set NTFY_TOPIC, or SMTP_HOST and EMAIL_TO, in .env",
        )
    if "ntfy" in found and (problem := _ntfy_problem(settings)):
        return Check("notifications", "Alerts to your phone", "todo", *problem)
    return Check("notifications", "Alerts to your phone", "ok", "By " + " and ".join(found))


def _vehicle(db: Session) -> Check:
    counts = people.example_counts(db)
    known = people.subjects(db)
    if any(counts.get(s.id, (0, 0))[0] or s.plate for s in known):
        names = ", ".join(s.name for s in known)
        return Check("subjects", "Known vehicles and people", "ok", names)
    return Check(
        "subjects",
        "Known vehicles and people",
        "todo",
        "Nobody yet. Open a clip with the car in it, click the car and give it a name",
    )


def describer_state(db: Session, settings: Settings) -> Literal["off", "ok", "waiting"]:
    """As the worker last found it: whether the describing model answers."""
    if not describers.ready(db, settings):
        return "off"
    saved = alerts.get_state(db, "describer")
    return "waiting" if saved and saved.value.get("state") == "waiting" else "ok"


def _not_answering(db: Session, settings: Settings) -> str:
    saved = alerts.get_state(db, "describer")
    since = datetime.fromisoformat(saved.value["since"]) if saved else now()
    at = since.astimezone(settings.tz)
    day = "" if at.date() == now().astimezone(settings.tz).date() else f"{at:%a %-d %b}, "
    waiting = ev.describe_waiting(db)
    clips = "1 clip waits" if waiting == 1 else f"{waiting} clips wait"
    return f"Not answering since {day}{clock_time(since, settings.tz)}; {clips}"


def _descriptions(db: Session, settings: Settings) -> Check:
    names = [describers.LABELS[c.name] for c in describers.ready(db, settings)]
    if names and describer_state(db, settings) == "waiting":
        detail = _not_answering(db, settings)
        return Check("descriptions", "Descriptions and accidents", "error", detail)
    if names:
        return Check("descriptions", "Descriptions and accidents", "ok", " then ".join(names))
    return Check(
        "descriptions",
        "Descriptions and accidents",
        "off",
        "Off. Without a vision model no accident can be recognised",
        "Choose one under Clip descriptions: the local model's address, or set "
        "ANTHROPIC_API_KEY or OPENAI_API_KEY in .env",
    )


def _access(settings: Settings) -> Check:
    if settings.api_token:
        return Check("access", "Sign-in", "ok", "A token is needed to open this app")
    local = urlsplit(settings.public_url).hostname in ("localhost", "127.0.0.1")
    return Check(
        "access",
        "Sign-in",
        "off" if local else "error",
        "Anyone who can reach this address can use the app"
        + ("" if local else ", and PUBLIC_URL makes it reachable from the network"),
        "Set API_TOKEN in .env",
    )


def disk_free(settings: Settings) -> int:
    path = settings.archive_dir
    while not path.exists():
        path = path.resolve().parent
    return shutil.disk_usage(path).free
