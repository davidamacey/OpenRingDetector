"""The link to Ring: sign-in, connection, pushes, history and snapshots."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any

from ring_doorbell import RingError

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.db.models import Event
from ring_detector.db.session import session_scope
from ring_detector.ring_client import NotSignedIn, RingMoment
from ring_detector.services.analysis import Analyzer
from ring_detector.worker.base import Base

log = logging.getLogger(__name__)

LOST_CONTACT = timedelta(hours=6)
FIRST_LOOK_BACK = timedelta(days=14)  # a new install shows the last two weeks; old news is not sent
HISTORY_OVERLAP = timedelta(hours=1)


class RingLink(Base):
    def __init__(self, settings: Settings, analyzer: Analyzer) -> None:
        super().__init__(settings, analyzer)
        self._new_sign_in = asyncio.Event()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._last_contact = self._now()
        # Ring may know of clips that are not in the database yet.
        self._behind = True
        self._read_until: datetime | None = None  # the history is complete up to here

    async def _notice_sign_in(self) -> bool:
        """The owner signs in from the web app or a terminal, which are other processes."""
        if await asyncio.to_thread(self._account.replaced):
            log.info("There is a new Ring sign-in")
            self._connected.clear()
            self._behind = True
            self._new_sign_in.set()
            await self._account.close()
        return False

    async def _keep_connected(self) -> bool:
        if not self._connected.is_set():
            try:
                await self._account.connect()
            except (NotSignedIn, RingError, OSError, ValueError) as err:
                await asyncio.to_thread(self._no_contact, err)
                return False
            self._connected.set()
            await asyncio.to_thread(self._sync_cameras)
            await asyncio.to_thread(self._save_connection, "starting")
        if not self._account.listening:
            try:
                started = await self._account.listen(self._on_push)
                log.info("Push listener %s", "started" if started else "did not start")
            except Exception:
                log.exception("Push listener did not start; the history brings the events")
        if self._connected.is_set():  # not closed for a new sign-in meanwhile
            self._last_contact = self._now()
            state = "listening" if self._account.listening else "polling"
            await asyncio.to_thread(self._save_connection, state)
        return False

    def _save_connection(self, state: str) -> None:
        names = [c.name for c in self._account.cameras()]
        self._save("ring", {"state": state, "cameras": names})

    def _no_contact(self, err: Exception) -> None:
        signed_out = isinstance(err, NotSignedIn)
        self._save("ring", {"state": "signed_out" if signed_out else "offline", "detail": str(err)})
        with session_scope() as db:
            if signed_out:
                self._behind = False  # nothing more will come
                if self._settings.ring_token_path.is_file():
                    self._pipeline.trouble(
                        db,
                        "Ring needs you to sign in again",
                        "Nothing is watched until you do. Open Setup in the app.",
                    )
            elif self._now() - self._last_contact > LOST_CONTACT:
                self._pipeline.trouble(
                    db, "No contact with Ring", f"For more than 6 hours. The last answer: {err}"
                )

    def _sync_cameras(self) -> None:
        with session_scope() as db:
            for c in self._account.cameras():
                ev.upsert_camera(db, c.ring_id, c.name, c.model, c.battery)

    def _on_push(self, moment: RingMoment) -> None:
        log.info("Ring push: %s on camera %s", moment.kind, moment.camera_id)
        task = asyncio.get_running_loop().create_task(asyncio.to_thread(self._ingest, [moment]))
        self._tasks.add(task)
        task.add_done_callback(self._ingested)

    def _ingested(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            # The history loop brings the event in a few minutes.
            log.error("Could not store a push", exc_info=task.exception())
        self._new_event.set()

    def _ingest(self, moments: list[RingMoment]) -> int:
        new = 0
        wanted = self._settings.camera_names
        with session_scope() as db:
            by_ring_id = {c.ring_id: c for c in ev.cameras(db)}
            for m in moments:
                camera = by_ring_id.get(m.camera_id)
                if camera is None or camera.name not in (wanted or {camera.name}):
                    continue
                row = m.recording.row(m.kind, self._now()) if m.recording else None
                event_id = ev.add_event(db, camera.id, m.event_id, m.kind, m.at, m.description, row)
                if event_id is None:
                    continue
                new += 1
                if m.kind == "ding":
                    event = db.get(Event, event_id)
                    if event:
                        self._pipeline.ding(db, event)
        return new

    async def _read_history(self) -> bool:
        """Finds events whose push never came."""
        if self._read_until is None:  # before the first push can bring a newer event
            self._read_until = await asyncio.to_thread(self._last_known)
        try:
            await asyncio.wait_for(self._connected.wait(), timeout=30)
        except TimeoutError:
            return True
        try:
            cameras = await self._account.refresh()
            await asyncio.to_thread(self._sync_cameras)
            started = self._now()
            since = max(self._read_until - HISTORY_OVERLAP, started - FIRST_LOOK_BACK)
            asked = await asyncio.to_thread(self._history_asked)
            if asked:
                since = min(since, datetime.fromisoformat(asked))
            # All of it before the first is worked on, so that visits are followed in order.
            moments = [m for c in cameras for m in await self._account.history(c.ring_id, since)]
            new = await asyncio.to_thread(self._ingest, moments)
            await asyncio.to_thread(self._save, "history", {"until": started.isoformat()})
            if asked:
                await asyncio.to_thread(self._history_answered, asked, new)
                self._room.set()  # old events may wait for this read
            self._read_until, self._behind = started, False
            if new:
                log.info("%d event(s) found in the history", new)
                self._new_event.set()
        except (RingError, OSError) as err:
            log.warning("Ring history: %s", err)
            self._connected.clear()
            self._behind = True
            await self._account.close()
        return False

    def _history_answered(self, since: str, found: int) -> None:
        log.info("Read Ring's history back to %s as asked: %d new event(s)", since, found)
        with session_scope() as db:
            asked = alerts.get_state(db, "history_request")
            if asked and asked.value.get("since") == since:  # not asked again meanwhile
                alerts.set_state(db, "history_request", {"read_back_to": since, "found": found})

    def _last_known(self) -> datetime:
        """The mark survives a restart: a push may have brought a newer event across a gap."""
        with session_scope() as db:
            mark = alerts.get_state(db, "history")
            if mark:
                return datetime.fromisoformat(mark.value["until"])
            return ev.newest_from_ring(db) or self._now() - FIRST_LOOK_BACK

    async def _requested_snapshots(self) -> bool:
        for uuid, ring_id in await asyncio.to_thread(self._snapshot_requests):
            await self._take_snapshot(uuid, ring_id)
        return False

    def _snapshot_requests(self) -> list[tuple[Any, int]]:
        with session_scope() as db:
            return [
                (c.uuid, c.ring_id)
                for c in ev.cameras(db)
                if c.ring_id is not None and c.snapshot_requested_at is not None
            ]

    async def _take_snapshot(self, uuid: Any, ring_id: int) -> str | None:
        data, error = None, "The camera did not answer. Battery cameras refuse while recording."
        try:
            data = await self._account.snapshot(ring_id)
        except Exception as err:  # the request must end, or it is repeated every few seconds
            log.exception("No snapshot from camera %s", ring_id)
            error = str(err)
        return await asyncio.to_thread(self._save_snapshot, uuid, data, error)

    def _save_snapshot(self, uuid: Any, data: bytes | None, error: str) -> str | None:
        with session_scope() as db:
            camera = ev.get_camera(db, uuid)
            if camera is None:
                return None
            camera.snapshot_requested_at = None
            camera.snapshot_error = None if data else error
            if not data:
                return None
            camera.snapshot_path = self._archive.snapshot(camera.uuid)
            camera.snapshot_at = self._now()
            self._archive.write(camera.snapshot_path, data)
            return camera.snapshot_path
