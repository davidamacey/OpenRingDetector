"""The background process: listens to Ring, analyses clips, sends alerts, tidies up.

Every loop reads its work from the database, so a restart picks up where the last run stopped.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import threading
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from ring_doorbell import RingError

from ring_detector.config import Settings
from ring_detector.db import alerts, people
from ring_detector.db import events as ev
from ring_detector.db.models import Event
from ring_detector.db.session import session_scope
from ring_detector.ring_client import READY, NotSignedIn, RingAccount, RingMoment, RingRecording
from ring_detector.services import describe as desc
from ring_detector.services import notify
from ring_detector.services.analysis import Analysis, Analyzer, Known
from ring_detector.services.pipeline import Pipeline, apply_retention
from ring_detector.services.storage import Archive
from ring_detector.services.visits import Look
from ring_detector.vision import onnx
from ring_detector.vision.frames import ClipError, ClipFrames

log = logging.getLogger(__name__)

HOLD = timedelta(minutes=10)
RETRY_CLIP = timedelta(seconds=15)
MAX_CRASHES = 3
KEEP_FETCHING = timedelta(hours=24)
LOST_CONTACT = timedelta(hours=6)
STUCK_S = 1800  # no step takes this long
MAX_DESCRIPTIONS = 8  # over half a day
DESCRIBER_REST = timedelta(seconds=60)
KEEP_SENDING = timedelta(hours=24)
FIRST_LOOK_BACK = timedelta(days=14)  # a new install shows the last two weeks; old news is not sent
PREPARING = timedelta(hours=1)  # the longest wait while Ring says it prepares a clip
RING_PICTURE = "ring.jpg"
HISTORY_OVERLAP = timedelta(hours=1)
RETRY_MAX_DOUBLINGS = 5  # after errors a clip waits 30 s, then longer, at most 8 minutes
AHEAD_BYTES = 2 * 10**9  # old clips downloaded ahead of their analysis, at most
BACKFILL_IDLE = timedelta(minutes=30)  # a longer pause between old clips is not their pace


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
        self._room = asyncio.Event()  # an old clip was analysed, or the history read
        self._connected = asyncio.Event()
        self._new_sign_in = asyncio.Event()
        self._wakes = {"events": self._new_event, "ring": self._new_sign_in, "backfill": self._room}
        self._models = threading.Lock()  # one analysis at a time
        self._last_old_done: datetime | None = None
        # Old clips decoded while the models work on another; at most BACKFILL_AHEAD of them.
        self._decoded: dict[int, ClipFrames] = {}
        self._old_clip_s: float | None = None  # seconds per old clip, lately
        self._tasks: set[asyncio.Task[Any]] = set()
        self._busy: dict[str, float] = {}  # when each running step began, on the loop's clock
        self._last_contact = now()
        # Ring may know of clips that are not in the database yet.
        self._behind = True
        self._read_until: datetime | None = None  # the history is complete up to here
        self._describer_back_at = now()
        self._describer_state: str | None = None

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
                ("upkeep", self._upkeep, 300),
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

    # --- Ring ---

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
            self._last_contact = now()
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
            elif now() - self._last_contact > LOST_CONTACT:
                self._pipeline.trouble(
                    db, "No contact with Ring", f"For more than 6 hours. The last answer: {err}"
                )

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
        wanted = self._settings.camera_names
        with session_scope() as db:
            by_ring_id = {c.ring_id: c for c in ev.cameras(db)}
            for m in moments:
                camera = by_ring_id.get(m.camera_id)
                if camera is None or camera.name not in (wanted or {camera.name}):
                    continue
                row = m.recording.row(m.kind, now()) if m.recording else None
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
            started = now()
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

    def _history_asked(self) -> str | None:
        """How far back the owner asked to read (`ringd history`), not read yet."""
        with session_scope() as db:
            asked = alerts.get_state(db, "history_request")
            return asked.value.get("since") if asked else None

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
            return ev.newest_from_ring(db) or now() - FIRST_LOOK_BACK

    # --- Events ---

    async def _next_event(self) -> bool:
        """New events, then old ones whose clip the backfill downloaded."""
        event = await asyncio.to_thread(self._claim)
        if event is None:
            return False
        await self._work(event, backfill=False)
        if event.occurred_at < now() - ev.STALE:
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
            return ev.claim_next(db, now(), HOLD)

    def _claim_backfill(self) -> Event | None:
        with session_scope() as db:
            return ev.claim_backfill(db, now(), HOLD)

    def _room_ahead(self) -> bool:
        if self._history_asked():
            return False
        with session_scope() as db:
            count, size = ev.fetched_ahead(db, now())
        return count < self._settings.backfill_ahead and size < AHEAD_BYTES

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
            old = now() - event.created_at > KEEP_FETCHING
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
            if now() - event.created_at > KEEP_FETCHING:
                raise ClipError(f"no recording: {why}") from err
            again = RETRY_CLIP * 2 ** min(event.attempts, RETRY_MAX_DOUBLINGS)
            await asyncio.to_thread(self._retry_later, event, why, again, trouble=True)
            return False
        if now() < event.occurred_at + wait:
            await asyncio.to_thread(self._retry_later, event, why, RETRY_CLIP)
            return False
        await self._picture_only(event, ring_id, why, found, backfill)
        return False

    def _listed(self, event: Event, found: RingRecording) -> None:
        row = found.row(event.kind, now())
        with session_scope() as db:
            db.get_one(Event, event.id).ring_row = event.ring_row = row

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
        if now() - event.occurred_at < fresh:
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
                row.next_try_at = now()  # an old one is analysed by the events loop
                row.error = None

    def _retry_later(
        self, event: Event, why: str, after: timedelta, *, trouble: bool = False
    ) -> None:
        """Says when it comes back, and why; the log says it once for each reason."""
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            if row.error != why[:500]:
                level = logging.WARNING if trouble else logging.INFO
                log.log(level, "Event %s: %s; trying again later", event.uuid, why)
            row.error, row.next_try_at = why[:500], now() + after

    def _decode_ahead(self, event: Event, clip: Path) -> None:
        """Decoding takes about half of an old clip's time, and needs no model."""
        try:
            frames = self._analyzer.decode(clip)
        except ClipError:
            return  # its analysis says so, and ends the event
        self._decoded[event.id] = frames

    def _fail(self, event: Event, why: str) -> None:
        self._decoded.pop(event.id, None)
        log.warning("Event %s: %s", event.uuid, why)
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            row.status, row.error = "failed", why[:500]

    def _analyze(self, event: Event) -> None:
        started = now()
        with session_scope() as db:
            known = people.load_known(db)
        frames = self._decoded.pop(event.id, None)
        if frames is None:
            frames = self._analyzer.decode(self._archive.path(event.clip_path or ""))
        with self._models:
            analysis = self._analyzer.clip(frames, known)
        self._record(event, analysis)
        log.info("%s: %s in %.1f s", event.uuid, analysis.labels, (now() - started).total_seconds())
        if event.occurred_at < started - ev.STALE:
            self._old_clip_done()

    def _old_clip_done(self) -> None:
        """How long an old clip takes, from one to the next: what the backlog's estimate uses."""
        done, last = now(), self._last_old_done
        self._last_old_done = done
        if last is None or done - last > BACKFILL_IDLE:
            return
        took = (done - last).total_seconds()
        lately = self._old_clip_s
        self._old_clip_s = took if lately is None else 0.8 * lately + 0.2 * took
        self._save("backfill", {"per_clip_s": round(self._old_clip_s, 2)})

    def _analyze_picture(self, event: Event, path: str) -> None:
        with session_scope() as db:
            known = people.load_known(db)
        with self._models:
            analysis = self._analyzer.snapshot(self._archive.path(path), known)
        self._record(event, analysis)
        self._archive.remove(path)  # a live snapshot has no frame of its own yet

    def _record(self, event: Event, analysis: Analysis) -> None:
        with session_scope() as db:
            early = ev.drop_frames(db, event.id)  # Ring's picture, until now
            self._pipeline.record(db, db.get_one(Event, event.id), analysis, self._analyzer.text)
        for path in early:
            self._archive.remove(path)

    # --- Descriptions and notifications ---

    async def _next_description(self) -> bool:
        return bool(self._providers) and await asyncio.to_thread(self._describe)

    def _describe(self) -> bool:
        if now() < self._describer_back_at:
            return False
        with session_scope() as db:
            event = ev.next_to_describe(db, now())
            if event is None:
                return False
            sheet, notes = self._pipeline.sheet(event), self._pipeline.notes(db, event)
        answer: tuple[desc.Description, str] | None = None
        if sheet:
            try:
                answer = desc.describe(self._providers, sheet, notes)
            except desc.Unavailable as err:
                self._describer_away(event, str(err))
                return False
            except desc.DescribeError:
                pass  # about this clip: its tries count
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            if answer:
                self._pipeline.described(db, row, *answer)
            elif not sheet or row.attempts >= MAX_DESCRIPTIONS:
                row.describe_status = "failed"
        if answer:
            self._describer_is("ok", {"state": "ok"})
        return True

    def _describer_away(self, event: Event, why: str) -> None:
        """A model that is down says nothing about the clip, which waits with all its tries."""
        self._describer_back_at = now() + DESCRIBER_REST
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            row.attempts, row.next_try_at = row.attempts - 1, now()
        state = {"state": "waiting", "detail": why[:500], "since": now().isoformat()}
        self._describer_is("waiting", state)

    def _describer_is(self, state: str, value: dict[str, Any]) -> None:
        if self._describer_state != state:
            self._save("describer", value)
            self._describer_state = state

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
            camera.snapshot_at = now()
            self._archive.write(camera.snapshot_path, data)
            return camera.snapshot_path

    async def _check_visits(self) -> bool:
        """While someone is there, look now and then: leaving does not always trigger motion."""
        if self._connected.is_set():
            for uuid, ring_id in await asyncio.to_thread(self._visited_cameras):
                asked = now()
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

    # --- Upkeep ---

    async def _upkeep(self) -> bool:
        await asyncio.to_thread(self._tidy)
        return False

    def _tidy(self) -> None:
        with session_scope() as db:
            waiting = self._behind or ev.pending_count(db) > 0
            self._pipeline.sweep(db, now(), complete=not waiting)
            local = now().astimezone(self._settings.tz)
            if self._settings.digest_hour is not None and local.hour == self._settings.digest_hour:
                self._pipeline.digest(db, now())
        with session_scope() as db:
            freed = apply_retention(db, self._settings, self._archive, now())
        if freed:
            log.info("Removed %.1f GB of old footage", freed / 1e9)

    async def _heartbeat(self) -> bool:
        """Docker restarts a process that ended, not one that hangs."""
        time = asyncio.get_running_loop().time()
        stuck = [name for name, since in self._busy.items() if time - since > STUCK_S]
        if stuck:
            log.critical("Stuck, so ending the process: %s", ", ".join(stuck))
            os._exit(1)  # a normal exit would wait for the stuck thread
        await asyncio.to_thread(self._save, "heartbeat", {"at": now().isoformat()})
        # Faces are opened with the first person, so this is not only true at the start.
        models = {"device": self._settings.onnx_device, "models": dict(onnx.opened)}
        await asyncio.to_thread(self._save, "models", models)
        return False
