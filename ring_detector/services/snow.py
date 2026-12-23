"""Snow on the ground: one picture a morning while the snow alert sees it, and a line about it."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.db import snow as q
from ring_detector.db.models import Camera, Watch
from ring_detector.services import pipeline
from ring_detector.services.storage import Archive
from ring_detector.vision.clip import TextEncoder

MORNING_HOURS = 3  # a camera that does not answer is asked again until then


def is_snow(watch: Watch) -> bool:
    """The owner may rename the built-in watch or write their own: a state of the place, snow."""
    return watch.kind == "scene" and "snow" in f"{watch.name} {watch.prompt}".lower()


def watch(db: Session) -> Watch | None:
    return next((w for w in alerts.watches(db, enabled_only=True) if is_snow(w)), None)


def morning(now: datetime, tz: ZoneInfo, hour: int) -> date | None:
    """Today's date at the house while the morning picture can be taken, else None."""
    local = now.astimezone(tz)
    if not hour <= local.hour < hour + MORNING_HOURS:
        return None
    return local.date()


def wanted(db: Session, settings: Settings, now: datetime) -> Camera | None:
    """The camera to take this morning's picture with, or None when none is wanted."""
    day = morning(now, settings.tz, settings.snow_picture_hour)
    found = watch(db)
    if day is None or found is None or not found.scene_on or q.has_day(db, day):
        return None
    return next((c for c in ev.cameras(db) if c.ring_id is not None), None)


def keep(
    db: Session,
    archive: Archive,
    tz: ZoneInfo,
    camera: Camera,
    picture: bytes,
    vectors: np.ndarray,
    text: TextEncoder,
    now: datetime,
) -> None:
    """Stores the morning's picture, if it still shows snow.

    Without motion nothing else looks at the place, so a picture that shows none ends the watch's
    "true now", with the same margin as a clip does."""
    found = watch(db)
    if found is None:
        return
    if pipeline.scene_score(vectors, pipeline.watch_texts(found, text)) < found.threshold * 0.5:
        found.scene_on = False
        return
    day = now.astimezone(tz).date()
    if q.has_day(db, day):
        return
    path = archive.snow(day)
    archive.write(path, picture)
    q.add(db, {"day": day, "taken_at": now, "camera_id": camera.id, "path": path})


def line(watching: bool, on: bool, pictured: datetime | None, now: datetime, tz: ZoneInfo) -> str:
    """One sentence for a person, or for the chat tool to pass on."""
    if not watching:
        return "Snow is not watched: the snow alert is off or missing."
    if not on:
        return "No snow on the ground."
    if pictured is None:
        return "Snow on the ground."
    at = pictured.astimezone(tz)
    clock = at.strftime("%-I:%M %p")
    if at.date() == now.astimezone(tz).date():
        return f"Snow on the ground, pictured at {clock} today."
    return f"Snow on the ground, last pictured {at:%a %-d %b} at {clock}."
