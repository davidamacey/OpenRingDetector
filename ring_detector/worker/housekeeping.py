"""What no event asks for: looks at open visits, upkeep and the heartbeat."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from ring_detector.db import actions, people
from ring_detector.db import events as ev
from ring_detector.db.session import session_scope
from ring_detector.services import health, house, summarize
from ring_detector.services.visits import Look
from ring_detector.vision import onnx
from ring_detector.worker.ring_link import RingLink

log = logging.getLogger(__name__)

STUCK_S = 1800  # no step takes this long


class Housekeeping(RingLink):
    def _retain(self, db: Session) -> int:
        raise NotImplementedError  # the worker removes old footage

    async def _check_visits(self) -> bool:
        """While someone is there, look now and then: leaving does not always trigger motion."""
        if self._connected.is_set():
            for uuid, ring_id in await asyncio.to_thread(self._visited_cameras):
                asked = self._now()
                path = await self._take_snapshot(uuid, ring_id)
                if path:
                    await asyncio.to_thread(self._look_at_snapshot, uuid, path, asked)
        return False

    def _visited_cameras(self) -> list[tuple[Any, int]]:
        with session_scope() as db:
            cameras = {v.camera.uuid: v.camera.ring_id for v in people.open_visits(db)}
        return [(uuid, ring_id) for uuid, ring_id in cameras.items() if ring_id is not None]

    def _look_at_snapshot(self, uuid: Any, path: str, at: datetime) -> None:
        with session_scope() as db:
            known = people.load_known(db)
        with self._models:
            analysis = self._analyzer.snapshot(self._archive.path(path), known)
        seen = analysis.subject_ids()
        with session_scope() as db:
            for visit in people.open_visits(db):
                if visit.camera.uuid == uuid:
                    here = visit.subject_id in seen
                    look = Look(at, here, here)
                    self._pipeline.look(db, visit.subject, visit.camera_id, look, None)

    async def _check_house(self) -> bool:
        """Reads the booking calendar, then applies the stay rules."""
        await asyncio.to_thread(self._look_after_house)
        return False

    def _look_after_house(self) -> None:
        found = house.read_calendar(self._settings)
        with session_scope() as db:
            if found is not None:
                house.save_bookings(db, found)
            house.refresh(db, self._settings, self._now(), self._pipeline.stay_ended)

    async def _upkeep(self) -> bool:
        await asyncio.to_thread(self._tidy)
        return False

    def _tidy(self) -> None:
        with session_scope() as db:
            waiting = self._behind or ev.pending_count(db) > 0
            self._pipeline.sweep(db, self._now(), complete=not waiting)
            summarize.prepare(db, self._settings, self._now())
            self._pipeline.stay_reports(db, self._now())
            local = self._now().astimezone(self._settings.tz)
            if self._settings.digest_hour is not None and local.hour == self._settings.digest_hour:
                self._pipeline.digest(db, self._now())
            actions.prune(db, self._now())
            read = self._connected.is_set() and not self._behind
            health.look_around(db, self._pipeline, self._settings, self._now(), ring_is_read=read)
        with session_scope() as db:
            freed = self._retain(db)
        if freed:
            log.info("Removed %.1f GB of old footage", freed / 1e9)

    async def _heartbeat(self) -> bool:
        """Docker restarts a process that ended, not one that hangs."""
        time = asyncio.get_running_loop().time()
        stuck = [name for name, since in self._busy.items() if time - since > STUCK_S]
        if stuck:
            log.critical("Stuck, so ending the process: %s", ", ".join(stuck))
            os._exit(1)  # a normal exit would wait for the stuck thread
        await asyncio.to_thread(self._save, "heartbeat", {"at": self._now().isoformat()})
        # Faces are opened with the first person, so this is not only true at the start.
        models = {"device": self._settings.onnx_device, "models": dict(onnx.opened)}
        await asyncio.to_thread(self._save, "models", models)
        return False
