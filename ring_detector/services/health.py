"""Whether silence means quiet, or that something is broken. Each problem is told once."""

from __future__ import annotations

from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.services.pipeline import Pipeline

CLIPS_FAILING = 3  # different clips in a row, so that one bad recording says nothing
CHARGED = 10  # percent above the limit before a battery counts as fine again
FAILED_CLIPS = "clip_failures"


def look_around(
    db: Session, pipeline: Pipeline, settings: Settings, now: datetime, *, ring_is_read: bool
) -> None:
    """Silence and batteries. While Ring is not read, silence says nothing; losing Ring has its
    own alert."""
    days = settings.quiet_alert_days
    newest = ev.newest_from_ring(db) if days and ring_is_read else None
    if newest and now - newest >= timedelta(days=days):
        since = newest.astimezone(settings.tz)
        problem = (
            f"No events for {days} days",
            f"Nothing since {since:%a %-d %b}. Check that the camera is on, charged and online.",
        )
        pipeline.health(db, "quiet", problem)
    elif newest:
        pipeline.health(db, "quiet", None)
    limit = settings.low_battery_percent
    if not limit:
        return
    for camera in ev.cameras(db):
        if camera.ring_id is None or camera.battery is None:  # wired, or not Ring's
            continue
        key = f"battery:{camera.uuid}"
        if camera.battery <= limit:
            problem = (
                f"Low battery at {camera.name}",
                f"{camera.battery}% left. Charge or change the battery.",
            )
            pipeline.health(db, key, problem)
        elif camera.battery > min(limit + CHARGED, 99):
            pipeline.health(db, key, None)


def _failed(db: Session) -> list[str]:
    state = alerts.get_state(db, FAILED_CLIPS)
    return list(state.value.get("events", [])) if state else []


def clip_failed(db: Session, pipeline: Pipeline, event: UUID) -> None:
    failed = _failed(db)
    if str(event) in failed or len(failed) >= CLIPS_FAILING:
        return
    failed.append(str(event))
    alerts.set_state(db, FAILED_CLIPS, {"events": failed})
    if len(failed) == CLIPS_FAILING:
        body = f"The last {CLIPS_FAILING} clips could not be downloaded. Open System in the app."
        pipeline.health(db, "clips", ("Clips are not downloading", body))


def clip_fetched(db: Session, pipeline: Pipeline) -> None:
    if _failed(db):
        alerts.set_state(db, FAILED_CLIPS, {"events": []})
        pipeline.health(db, "clips", None)
