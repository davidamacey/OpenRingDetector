"""The background process: listens to Ring, analyses clips, sends alerts, tidies up.

Every loop reads its work from the database, so a restart picks up where the last run stopped.
Here are the process and its loops; each concern is a part of its own.
"""

from __future__ import annotations

import asyncio
import logging
import signal
from collections.abc import Awaitable, Callable
from datetime import datetime

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.services.analysis import Analyzer
from ring_detector.services.days import now
from ring_detector.services.pipeline import apply_retention
from ring_detector.services.visits import Look
from ring_detector.worker.events import Events
from ring_detector.worker.housekeeping import Housekeeping
from ring_detector.worker.outbox import MAX_DESCRIPTIONS, Outbox
from ring_detector.worker.ring_link import FIRST_LOOK_BACK
from ring_detector.worker.snow import Snow

__all__ = ["FIRST_LOOK_BACK", "MAX_DESCRIPTIONS", "Look", "Worker"]

log = logging.getLogger(__name__)


class Worker(Housekeeping, Events, Outbox, Snow):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings, Analyzer(settings))
        self._wakes = {"events": self._new_event, "ring": self._new_sign_in, "backfill": self._room}

    def _now(self) -> datetime:
        return now()

    def _retain(self, db: Session) -> int:
        return apply_retention(db, self._settings, self._archive, now())

    # --- Running ---

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._stop.set)
        async with asyncio.TaskGroup() as group:
            for name, step, every in (
                ("ring", self._keep_connected, 60),
                ("sign-in", self._notice_sign_in, 5),
                ("history", self._read_history, self._settings.history_minutes * 60),
                ("events", self._next_event, 5),
                ("backfill", self._next_backfill, 5),
                ("descriptions", self._next_description, 10),
                ("notifications", self._next_notification, 3),
                ("snapshots", self._requested_snapshots, 3),
                ("visits", self._check_visits, self._settings.snapshot_check_minutes * 60),
                ("house", self._check_house, 300),
                ("upkeep", self._upkeep, 300),
                ("snow", self._morning_snow, 600),
                ("heartbeat", self._heartbeat, 20),
            ):
                group.create_task(self._repeat(name, step, every), name=name)
        await self._account.close()

    async def _repeat(self, name: str, step: Callable[[], Awaitable[bool]], every: float) -> None:
        """Runs a step again at once while it reports work done, else after a pause."""
        while not self._stop.is_set():
            again = False
            self._busy[name] = asyncio.get_running_loop().time()
            try:
                again = await step()
            except Exception:  # one failing loop must not stop the others
                log.exception("%s failed; trying again", name)
            del self._busy[name]
            if not again:
                await self._pause(every, wake=self._wakes.get(name))

    async def _pause(self, seconds: float, wake: asyncio.Event | None = None) -> None:
        waits = [asyncio.create_task(e.wait()) for e in (self._stop, wake) if e]
        _, pending = await asyncio.wait(waits, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if wake:
            wake.clear()
