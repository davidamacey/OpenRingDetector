"""Old clips from Ring's history: how far ahead they are fetched, and how long they take."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.db.models import Event
from ring_detector.db.session import session_scope
from ring_detector.services.analysis import Analyzer
from ring_detector.vision.frames import ClipError, ClipFrames
from ring_detector.worker.base import Base

log = logging.getLogger(__name__)

HOLD = timedelta(minutes=10)  # how long a claimed event is this worker's
AHEAD_BYTES = 2 * 10**9  # old clips downloaded ahead of their analysis, at most
BACKFILL_IDLE = timedelta(minutes=30)  # a longer pause between old clips is not their pace


class Backfill(Base):
    def __init__(self, settings: Settings, analyzer: Analyzer) -> None:
        super().__init__(settings, analyzer)
        self._last_old_done: datetime | None = None
        # Old clips decoded while the models work on another; at most BACKFILL_AHEAD of them.
        self._decoded: dict[int, ClipFrames] = {}
        self._old_clip_s: float | None = None  # seconds per old clip, lately

    def _claim_backfill(self) -> Event | None:
        with session_scope() as db:
            return ev.claim_backfill(db, self._now(), HOLD)

    def _room_ahead(self) -> bool:
        if self._history_asked():
            return False
        with session_scope() as db:
            count, size = ev.fetched_ahead(db, self._now())
        return count < self._settings.backfill_ahead and size < AHEAD_BYTES

    def _history_to_come(self) -> bool:
        """For an old event no history read listed: whether a read that can list it is to come.

        Asks for one back to the oldest such event when none is."""
        with session_scope() as db:
            asked = alerts.get_state(db, "history_request")
            value = asked.value if asked else {}
            if "since" in value:
                return True
            oldest = ev.oldest_unlisted(db)
            covered = value.get("read_back_to")
            if oldest is None or (covered and datetime.fromisoformat(covered) <= oldest):
                return False
            since = oldest - timedelta(minutes=1)
            alerts.set_state(db, "history_request", {"since": since.isoformat()})
        log.info("Asked to read Ring's history back to %s for events it did not list yet", since)
        return True

    def _decode_ahead(self, event: Event, clip: Path) -> None:
        """Decoding takes about half of an old clip's time, and needs no model."""
        try:
            frames = self._analyzer.decode(clip)
        except ClipError:
            return  # its analysis says so, and ends the event
        self._decoded[event.id] = frames

    def _old_clip_done(self) -> None:
        """How long an old clip takes, from one to the next: what the backlog's estimate uses."""
        done, last = self._now(), self._last_old_done
        self._last_old_done = done
        if last is None or done - last > BACKFILL_IDLE:
            return
        took = (done - last).total_seconds()
        lately = self._old_clip_s
        self._old_clip_s = took if lately is None else 0.8 * lately + 0.2 * took
        self._save("backfill", {"per_clip_s": round(self._old_clip_s, 2)})
