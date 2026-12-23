"""One event from its claim to its analysis: the clip, or a picture when no clip comes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import timedelta
from pathlib import PurePosixPath

from ring_doorbell import RingError

from ring_detector.db import events as ev
from ring_detector.db import people, zones
from ring_detector.db.models import Event
from ring_detector.db.session import session_scope
from ring_detector.ring_client import READY, RingRecording
from ring_detector.services import health
from ring_detector.services.analysis import Analysis, Known
from ring_detector.vision.frames import ClipError
from ring_detector.worker.backfill import HOLD, Backfill

log = logging.getLogger(__name__)

RETRY_CLIP = timedelta(seconds=15)
RETRY_MAX_DOUBLINGS = 5  # after errors a clip waits 30 s, then longer, at most 8 minutes
MAX_CRASHES = 3
KEEP_FETCHING = timedelta(hours=24)
PREPARING = timedelta(hours=1)  # the longest wait while Ring says it prepares a clip
RING_PICTURE = "ring.jpg"


class Events(Backfill):
    async def _next_event(self) -> bool:
        """New events, then old ones whose clip the backfill downloaded."""
        event = await asyncio.to_thread(self._claim)
        if event is None:
            return False
        await self._work(event, backfill=False)
        if event.occurred_at < self._now() - ev.STALE:
            self._room.set()
        return True

    async def _next_backfill(self) -> bool:
        """Downloads old clips ahead of their analysis, one at a time, at the backfill's pace.

        It waits while a history read it asked for is to come: that read says what Ring has."""
        if not await asyncio.to_thread(self._room_ahead):
            return False
        event = await asyncio.to_thread(self._claim_backfill)
        if event is None:
            return False
        await self._work(event, backfill=True)
        return True

    def _claim(self) -> Event | None:
        with session_scope() as db:
            return ev.claim_next(db, self._now(), HOLD)

    async def _work(self, event: Event, *, backfill: bool) -> None:
        try:
            if event.clip_path and event.attempts > MAX_CRASHES:
                raise ClipError("the worker stopped each time it analysed this clip")
            if event.clip_path:
                await asyncio.to_thread(self._analyze, event)
            elif await self._fetch(event, backfill=backfill):
                if backfill:
                    self._new_event.set()  # its analysis is the events loop's
                else:
                    await asyncio.to_thread(self._analyze, event)
        except ClipError as err:
            await asyncio.to_thread(self._fail, event, str(err))
        except Exception as err:
            why = f"{type(err).__name__}: {err}"
            old = self._now() - event.created_at > KEEP_FETCHING
            if event.attempts >= MAX_CRASHES if event.clip_path else old:
                log.exception("Event %s failed", event.uuid)
                await asyncio.to_thread(self._fail, event, why)
            else:
                await asyncio.to_thread(self._retry_later, event, why, HOLD, trouble=True)

    async def _fetch(self, event: Event, *, backfill: bool) -> bool:
        """Saves the clip, or ends the event on a picture when no clip comes.

        A history read keeps on the event what Ring says of its recording. Ring prepares a clip
        for a while after the motion, so a new event is looked for again on the newest history
        page; an old one (`backfill`) is decided on what was kept, without asking Ring per event.
        """
        ring_id, ring_event = event.camera.ring_id, event.ring_event_id
        if ring_id is None or ring_event is None:
            raise ClipError("this event has no recording")
        found = RingRecording.of(event.ring_row)
        try:
            await asyncio.wait_for(self._connected.wait(), timeout=5)
            if not backfill and (found is None or found.status != READY):
                looked = await self._account.recording(ring_id, ring_event, backfill=backfill)
                if looked:
                    found = looked
                    await asyncio.to_thread(self._listed, event, looked)
            if found and found.picture_url and event.poster_frame_id is None and not backfill:
                await self._ring_picture(event, found.picture_url)
            if not self._account.has_recordings(ring_id):
                wait, why = timedelta(0), "no Ring subscription"
            elif found is None:
                if backfill and await asyncio.to_thread(self._history_to_come):
                    pause = timedelta(minutes=self._settings.history_minutes)
                    why = "waiting for a read of Ring's history"
                    await asyncio.to_thread(self._retry_later, event, why, pause)
                    return False
                wait = timedelta(minutes=self._settings.clip_wait_minutes)
                why = "Ring's history does not list it"
            elif found.status == READY:
                path = self._archive.clip(event.camera.name, event.occurred_at, event.uuid)
                target = self._archive.path(path)
                size = await self._account.clip(ring_id, ring_event, target, backfill=backfill)
                if size:
                    if backfill:  # before the events loop can take it
                        await asyncio.to_thread(self._decode_ahead, event, target)
                    await asyncio.to_thread(self._clip_saved, event, path, size)
                    return True
                await asyncio.to_thread(self._download_failed, event)
                wait = timedelta(minutes=self._settings.clip_wait_minutes)
                why = "Ring did not serve the clip (404)"
            elif found.status:
                wait, why = PREPARING, f"Ring was still preparing it ({found.status})"
            else:
                wait, why = timedelta(minutes=self._settings.clip_wait_minutes), "Ring has none"
        except (RingError, OSError) as err:  # OSError: no connection yet, or a full disk
            # That says nothing about the clip, so it waits, longer after each error.
            why = f"Ring: {err}" if isinstance(err, RingError) else str(err)
            why = why if why.strip(": ") else "not connected to Ring"
            await asyncio.to_thread(self._download_failed, event)
            if self._now() - event.created_at > KEEP_FETCHING:
                raise ClipError(f"no recording: {why}") from err
            again = RETRY_CLIP * 2 ** min(event.attempts, RETRY_MAX_DOUBLINGS)
            await asyncio.to_thread(self._retry_later, event, why, again, trouble=True)
            return False
        if self._now() < event.occurred_at + wait:
            await asyncio.to_thread(self._retry_later, event, why, RETRY_CLIP)
            return False
        await self._picture_only(event, ring_id, why, found, backfill)
        return False

    def _listed(self, event: Event, found: RingRecording) -> None:
        row = found.row(event.kind, self._now())
        with session_scope() as db:
            db.get_one(Event, event.id).ring_row = event.ring_row = row

    async def _ring_picture(self, event: Event, url: str) -> None:
        """Ring's own picture of the event, shown until the clip is analysed."""
        path = self._picture_path(event)
        try:
            saved = await self._account.picture(url, self._archive.path(path))
        except RingError as err:
            log.warning("No picture of event %s from Ring: %s", event.uuid, err)
            return
        if saved:
            event.poster_frame_id = await asyncio.to_thread(self._show_picture, event, path)

    def _picture_path(self, event: Event) -> str:
        return str(
            PurePosixPath(self._archive.frame(event.occurred_at, event.uuid, 0)).parent
            / RING_PICTURE
        )

    def _show_picture(self, event: Event, path: str) -> int:
        # The frame needs its vector; matching waits for the full analysis.
        with self._models:
            [seen] = self._analyzer.snapshot(self._archive.path(path), Known()).frames
        height, width = seen.image.shape[:2]
        with session_scope() as db:
            return ev.show_picture(db, event.id, path, width, height, seen.embedding)

    async def _picture_only(
        self, event: Event, ring_id: int, why: str, found: RingRecording | None, backfill: bool
    ) -> None:
        path = self._picture_path(event)
        if event.poster_frame_id is None and not await self._picture(
            event, ring_id, path, found, backfill
        ):
            raise ClipError(f"no recording ({why}) and no picture")
        await asyncio.to_thread(self._analyze_picture, event, path)

    async def _picture(
        self, event: Event, ring_id: int, path: str, found: RingRecording | None, backfill: bool
    ) -> bool:
        """Ring's picture of the event, or one taken now while that still shows the same."""
        if found and found.picture_url:
            try:
                url = found.picture_url
                if await self._account.picture(url, self._archive.path(path), backfill=backfill):
                    return True
            except RingError as err:
                log.warning("No picture of event %s from Ring: %s", event.uuid, err)
        data = None
        fresh = timedelta(minutes=self._settings.clip_wait_minutes + 5)
        if self._now() - event.occurred_at < fresh:
            with contextlib.suppress(RingError, OSError):
                data = await self._account.snapshot(ring_id)
        if data:
            await asyncio.to_thread(self._archive.write, path, data)
        return bool(data)

    def _clip_saved(self, event: Event, path: str, size: int) -> None:
        with session_scope() as db:
            for row in (event, db.get_one(Event, event.id)):
                row.clip_path, row.clip_bytes = path, size
                row.attempts = 0  # from here they count analyses
                row.next_try_at = self._now()  # an old one is analysed by the events loop
                row.error = None
            health.clip_fetched(db, self._pipeline)

    def _download_failed(self, event: Event) -> None:
        if not self._connected.is_set():
            return  # without a connection, that is its own alert
        with session_scope() as db:
            health.clip_failed(db, self._pipeline, event.uuid)

    def _retry_later(
        self, event: Event, why: str, after: timedelta, *, trouble: bool = False
    ) -> None:
        """Says when it comes back, and why; the log says it once for each reason."""
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            if row.error != why[:500]:
                level = logging.WARNING if trouble else logging.INFO
                log.log(level, "Event %s: %s; trying again later", event.uuid, why)
            row.error, row.next_try_at = why[:500], self._now() + after

    def _fail(self, event: Event, why: str) -> None:
        self._decoded.pop(event.id, None)
        log.warning("Event %s: %s", event.uuid, why)
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            row.status, row.error = "failed", why[:500]

    def _analyze(self, event: Event) -> None:
        started = self._now()
        with session_scope() as db:
            known, areas = people.load_known(db), zones.load(db, event.camera_id)
        frames = self._decoded.pop(event.id, None)
        if frames is None:
            frames = self._analyzer.decode(self._archive.path(event.clip_path or ""))
        with self._models:
            analysis = self._analyzer.clip(frames, known, areas)
        self._record(event, analysis)
        tried, read = analysis.plates_tried, analysis.plates_read
        self._save("timings", self._lately.clip(analysis.stages_ms, tried, read))
        log.info(
            "%s: %s in %.1f s", event.uuid, analysis.labels, (self._now() - started).total_seconds()
        )
        if event.occurred_at < started - ev.STALE:
            self._old_clip_done()

    def _analyze_picture(self, event: Event, path: str) -> None:
        with session_scope() as db:
            known, areas = people.load_known(db), zones.load(db, event.camera_id)
        with self._models:
            analysis = self._analyzer.snapshot(self._archive.path(path), known, areas)
        self._record(event, analysis)
        self._archive.remove(path)  # a live snapshot has no frame of its own yet

    def _record(self, event: Event, analysis: Analysis) -> None:
        with session_scope() as db:
            early = ev.drop_frames(db, event.id)  # Ring's picture, until now
            self._pipeline.record(db, db.get_one(Event, event.id), analysis, self._analyzer.text)
        for path in early:
            self._archive.remove(path)
