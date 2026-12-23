"""The background process: listens to Ring, analyses clips, sends alerts, tidies up.

Every loop reads its work from the database, so a restart picks up where the last run stopped.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from ring_doorbell import RingError

from ring_detector.config import Settings
from ring_detector.db import alerts, people
from ring_detector.db import events as ev
from ring_detector.db.models import Event
from ring_detector.db.session import session_scope
from ring_detector.ring_client import NotSignedIn, RingAccount, RingMoment
from ring_detector.services import describe as desc
from ring_detector.services import notify
from ring_detector.services.analysis import Analysis, Analyzer
from ring_detector.services.pipeline import Pipeline, apply_retention
from ring_detector.services.storage import Archive
from ring_detector.services.visits import Look
from ring_detector.vision.frames import ClipError

log = logging.getLogger(__name__)

HOLD = timedelta(minutes=10)
RETRY_CLIP = timedelta(seconds=15)
MAX_CRASHES = 3
MAX_DESCRIPTIONS = 8  # over half a day
KEEP_SENDING = timedelta(hours=24)
FIRST_LOOK_BACK = timedelta(hours=48)
LONGEST_LOOK_BACK = timedelta(days=14)
HISTORY_OVERLAP = timedelta(hours=1)


def now() -> datetime:
    return datetime.now(UTC)


class Worker:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._archive = Archive(settings)
        self._pipeline = Pipeline(settings, self._archive)
        self._account = RingAccount(settings)
        self._analyzer = Analyzer(settings)
        self._providers = desc.providers(settings)
        self._stop = asyncio.Event()
        self._new_event = asyncio.Event()
        self._connected = asyncio.Event()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._crashes: dict[int, int] = {}
        self._read_until: datetime | None = None  # the history is complete up to here

    # --- Running ---

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, self._stop.set)
        async with asyncio.TaskGroup() as group:
            for name, step, every in (
                ("ring", self._keep_connected, 60),
                ("history", self._read_history, self._settings.history_minutes * 60),
                ("events", self._next_event, 5),
                ("descriptions", self._next_description, 10),
                ("notifications", self._next_notification, 3),
                ("snapshots", self._requested_snapshots, 3),
                ("visits", self._check_visits, self._settings.snapshot_check_minutes * 60),
                ("upkeep", self._upkeep, 300),
                ("heartbeat", self._heartbeat, 20),
            ):
                group.create_task(self._repeat(name, step, every), name=name)
        await self._account.close()

    async def _repeat(self, name: str, step: Callable[[], Awaitable[bool]], every: float) -> None:
        """Runs a step again at once while it reports work done, else after a pause."""
        while not self._stop.is_set():
            again = False
            try:
                again = await step()
            except Exception:  # one failing loop must not stop the others
                log.exception("%s failed; trying again", name)
            if not again:
                await self._pause(every, wake=self._new_event if name == "events" else None)

    async def _pause(self, seconds: float, wake: asyncio.Event | None = None) -> None:
        waits = [asyncio.create_task(e.wait()) for e in (self._stop, wake) if e]
        _, pending = await asyncio.wait(waits, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if wake:
            wake.clear()

    # --- Ring ---

    async def _keep_connected(self) -> bool:
        if not self._connected.is_set():
            try:
                await self._account.connect()
            except NotSignedIn as err:
                await asyncio.to_thread(
                    self._save, "ring", {"state": "signed_out", "detail": str(err)}
                )
                return False
            except (RingError, OSError) as err:
                await asyncio.to_thread(
                    self._save, "ring", {"state": "offline", "detail": str(err)}
                )
                return False
            self._connected.set()
            await asyncio.to_thread(self._sync_cameras)
        if not self._account.listening:
            started = await self._account.listen(self._on_push)
            log.info("Push listener %s", "started" if started else "did not start")
        state = "listening" if self._account.listening else "polling"
        await asyncio.to_thread(self._save, "ring", {"state": state, "detail": ""})
        return False

    def _save(self, key: str, value: dict[str, Any]) -> None:
        with session_scope() as db:
            alerts.set_state(db, key, value)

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
        with session_scope() as db:
            by_ring_id = {c.ring_id: c for c in ev.cameras(db)}
            for m in moments:
                camera = by_ring_id.get(m.camera_id)
                if camera is None:
                    continue
                event_id = ev.add_event(db, camera.id, m.event_id, m.kind, m.at, m.description)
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
            return False
        try:
            cameras = await self._account.refresh()
            await asyncio.to_thread(self._sync_cameras)
            started = now()
            since = max(self._read_until - HISTORY_OVERLAP, started - LONGEST_LOOK_BACK)
            # All of it before the first is worked on, so that visits are followed in order.
            moments = [m for c in cameras for m in await self._account.history(c.ring_id, since)]
            new = await asyncio.to_thread(self._ingest, moments)
            self._read_until = started
            if new:
                log.info("%d event(s) found in the history", new)
                self._new_event.set()
        except (RingError, OSError) as err:
            log.warning("Ring history: %s", err)
            self._connected.clear()
            await self._account.close()
        return False

    def _last_known(self) -> datetime:
        with session_scope() as db:
            return min(ev.newest_from_ring(db) or now(), now() - FIRST_LOOK_BACK)

    # --- Events ---

    async def _next_event(self) -> bool:
        event = await asyncio.to_thread(self._claim)
        if event is None:
            return False
        try:
            ready = event.clip_path is not None or await self._fetch(event)
            if ready:
                await asyncio.to_thread(self._analyze, event)
                self._crashes.pop(event.id, None)
        except ClipError as err:
            await asyncio.to_thread(self._fail, event, str(err))
        except Exception as err:
            log.exception("Event %s failed", event.uuid)
            crashes = self._crashes[event.id] = self._crashes.get(event.id, 0) + 1
            if crashes >= MAX_CRASHES:
                await asyncio.to_thread(self._fail, event, f"{type(err).__name__}: {err}")
        return True

    def _claim(self) -> Event | None:
        with session_scope() as db:
            return ev.claim_next(db, now(), HOLD)

    async def _fetch(self, event: Event) -> bool:
        """Saves the clip. Ring needs up to a minute or two after the motion to prepare it."""
        ring_id, ring_event = event.camera.ring_id, event.ring_event_id
        if ring_id is None or ring_event is None:
            raise ClipError("this event has no recording")
        give_up = event.occurred_at + timedelta(minutes=self._settings.clip_wait_minutes)
        why = "no Ring subscription"
        try:
            await asyncio.wait_for(self._connected.wait(), timeout=5)
            if self._account.has_recordings(ring_id):
                data = await self._account.clip(ring_id, ring_event)
                if data:
                    await asyncio.to_thread(self._save_clip, event, data)
                    return True
                why = "Ring sent an empty recording"
            else:
                give_up = now()
        except TimeoutError:
            why = "not connected to Ring"
            give_up = max(give_up, now() + RETRY_CLIP)
        except (RingError, OSError) as err:
            why = str(err)
        # After an outage an old clip still deserves a few tries.
        if now() < give_up or event.attempts < 4:
            await asyncio.to_thread(self._retry_later, event)
            return False
        if now() - event.occurred_at < timedelta(minutes=self._settings.clip_wait_minutes + 5):
            data = await self._account.snapshot(ring_id)
            if data:
                await asyncio.to_thread(self._analyze_snapshot_event, event, data)
                return False
        raise ClipError(f"no recording: {why}")

    def _save_clip(self, event: Event, data: bytes) -> None:
        path = self._archive.clip(event.camera.name, event.occurred_at, event.uuid)
        self._archive.write(path, data)
        event.clip_path, event.clip_bytes = path, len(data)
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            row.clip_path, row.clip_bytes = path, len(data)

    def _retry_later(self, event: Event) -> None:
        with session_scope() as db:
            db.get_one(Event, event.id).next_try_at = now() + RETRY_CLIP

    def _fail(self, event: Event, why: str) -> None:
        log.warning("Event %s: %s", event.uuid, why)
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            row.status, row.error = "failed", why[:500]

    def _analyze(self, event: Event) -> None:
        started = now()
        with session_scope() as db:
            known = people.load_known(db)
        analysis = self._analyzer.clip(self._archive.path(event.clip_path or ""), known)
        self._record(event, analysis)
        log.info("%s: %s in %.1f s", event.uuid, analysis.labels, (now() - started).total_seconds())

    def _analyze_snapshot_event(self, event: Event, data: bytes) -> None:
        path = self._archive.snapshot(event.camera.uuid)
        self._archive.write(path, data)
        with session_scope() as db:
            known = people.load_known(db)
        self._record(event, self._analyzer.snapshot(self._archive.path(path), known))

    def _record(self, event: Event, analysis: Analysis) -> None:
        with session_scope() as db:
            self._pipeline.record(db, db.get_one(Event, event.id), analysis, self._analyzer.text)

    # --- Descriptions and notifications ---

    async def _next_description(self) -> bool:
        return bool(self._providers) and await asyncio.to_thread(self._describe)

    def _describe(self) -> bool:
        with session_scope() as db:
            event = ev.next_to_describe(db, now())
            if event is None:
                return False
            sheet, notes = self._pipeline.sheet(event), self._pipeline.notes(db, event)
        answer: tuple[desc.Description, str] | None = None
        if sheet:
            with contextlib.suppress(desc.DescribeError):
                answer = desc.describe(self._providers, sheet, notes)
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            if answer:
                self._pipeline.described(db, row, *answer)
            elif not sheet or row.attempts >= MAX_DESCRIPTIONS:
                row.describe_status = "failed"
        return True

    async def _next_notification(self) -> bool:
        return await asyncio.to_thread(self._send_one)

    def _send_one(self) -> bool:
        with session_scope() as db:
            row = alerts.due(db, now())
            if row is None:
                return False
            event = db.get(Event, row.event_id) if row.event_id else None
            poster = ev.poster_path(db, event) if event else None
        picture = None
        if poster and self._archive.path(poster).is_file():
            picture = self._archive.path(poster).read_bytes()
        message = notify.Message(
            row.title,
            row.body,
            row.priority,
            row.tags,
            row.link,
            row.action_label,
            row.action_url,
            picture,
        )
        error = None
        try:
            notify.send(self._settings, row.channel, message)
        except notify.SendError as err:
            error = str(err)
            log.warning("Could not send to %s: %s", row.channel, error)
        with session_scope() as db:
            saved = db.get_one(type(row), row.id)
            saved.error = error
            if error is None:
                saved.status, saved.sent_at = "sent", now()
            elif now() - saved.created_at > KEEP_SENDING:
                saved.status = "failed"
        return True

    # --- Snapshots and visits ---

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
        except (RingError, NotSignedIn, OSError) as err:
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
            camera.snapshot_at = now()
            self._archive.write(camera.snapshot_path, data)
            return camera.snapshot_path

    async def _check_visits(self) -> bool:
        """While someone is there, look now and then: leaving does not always trigger motion."""
        if self._connected.is_set():
            for uuid, ring_id in await asyncio.to_thread(self._visited_cameras):
                path = await self._take_snapshot(uuid, ring_id)
                if path:
                    await asyncio.to_thread(self._look_at_snapshot, uuid, path)
        return False

    def _visited_cameras(self) -> list[tuple[Any, int]]:
        with session_scope() as db:
            cameras = {v.camera.uuid: v.camera.ring_id for v in people.open_visits(db)}
        return [(uuid, ring_id) for uuid, ring_id in cameras.items() if ring_id is not None]

    def _look_at_snapshot(self, uuid: Any, path: str) -> None:
        with session_scope() as db:
            known = people.load_known(db)
        analysis = self._analyzer.snapshot(self._archive.path(path), known)
        seen = analysis.subject_ids()
        with session_scope() as db:
            for visit in people.open_visits(db):
                if visit.camera.uuid == uuid:
                    here = visit.subject_id in seen
                    look = Look(now(), here, here)
                    self._pipeline.look(db, visit.subject, visit.camera_id, look, None)

    # --- Upkeep ---

    async def _upkeep(self) -> bool:
        await asyncio.to_thread(self._tidy)
        return False

    def _tidy(self) -> None:
        with session_scope() as db:
            self._pipeline.sweep(db, now())
            freed = apply_retention(db, self._settings, self._archive, now())
            local = now().astimezone(self._settings.tz)
            if self._settings.digest_hour is not None and local.hour == self._settings.digest_hour:
                self._pipeline.digest(db, now())
        if freed:
            log.info("Removed %.1f GB of old footage", freed / 1e9)

    async def _heartbeat(self) -> bool:
        await asyncio.to_thread(self._save, "heartbeat", {"at": now().isoformat()})
        return False
