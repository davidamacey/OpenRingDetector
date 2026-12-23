"""The Ring account: sign-in, push events, history, clips and snapshots."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from ring_doorbell import (
    Auth,
    AuthenticationError,
    Ring,
    RingError,
    RingEventListener,
    RingTimeout,
)
from ring_doorbell.event import RingEvent

from ring_detector import __version__
from ring_detector.config import Settings
from ring_detector.ring_pace import NOT_FOUND, Pace, status_of

log = logging.getLogger(__name__)

USER_AGENT = f"OpenRingDetector/{__version__}"
KINDS = {"motion", "ding"}
SIGN_IN_TIMEOUT_S = 30
MAX_CLIP_BYTES = 500 * 2**20
MAX_PICTURE_BYTES = 20 * 2**20
READY = "ready"
HISTORY_PAGE = 30  # Ring's own app asks for this many


class NotSignedIn(Exception):
    """There is no Ring token, or Ring no longer accepts it."""


@dataclass(frozen=True)
class RingCamera:
    ring_id: int
    name: str
    model: str
    battery: int | None


@dataclass(frozen=True)
class RingRecording:
    """What Ring's history says of an event."""

    status: str | None  # READY once the clip can be downloaded; None when there is none
    picture_url: str | None

    def row(self, kind: str, read_at: datetime) -> dict[str, Any]:
        """As the event keeps it."""
        return {
            "recording": self.status,
            "picture": self.picture_url,
            "kind": kind,
            "read_at": read_at.isoformat(),
        }

    @classmethod
    def of(cls, row: dict[str, Any] | None) -> RingRecording | None:
        return cls(row.get("recording"), row.get("picture")) if row else None


@dataclass(frozen=True)
class RingMoment:
    """A motion or doorbell event, from the push or from the history."""

    camera_id: int
    event_id: int
    kind: str
    at: datetime
    description: str | None = None
    recording: RingRecording | None = None  # from the history only; a push does not say


class Answered(Exception):
    """A download's refusal, with its status where the library's errors keep theirs."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


def save_private(path: Path, data: Any) -> None:
    """Tokens are written owner-only and replaced whole: a torn file means signing in again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A name of its own: the API and the worker can save at the same moment.
    fd, part = tempfile.mkstemp(prefix=path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        Path(part).replace(path)
    except BaseException:
        Path(part).unlink(missing_ok=True)
        raise


def _saved(path: Path) -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        data: dict[str, Any] = json.loads(path.read_text())
        return data
    return {}


def _open_auth(path: Path, token: dict[str, Any] | None) -> Auth:
    """The file keeps two ids next to the token.

    `hardware_id` is what Ring knows this installation by. The library takes it from the network
    card, and every new container has another one:
    https://github.com/python-ring-doorbell/python-ring-doorbell (`Auth.__init__`: "stay the same
    for this physical device to prevent multiple auth entries").

    `sign_in` stays the same from one sign-in to the next, however often the token is refreshed.
    """
    sign_in_id = token.get("sign_in") if token else uuid4().hex

    def save(new: dict[str, Any]) -> None:
        saved = _saved(path)
        if token and saved and saved.get("sign_in") != sign_in_id:
            log.info("Not saving the old Ring session: there is a newer sign-in")
            return
        try:
            save_private(path, new | {"hardware_id": auth.hardware_id, "sign_in": sign_in_id})
        except OSError:
            if token is None:
                raise
            # The session goes on with the token in memory; the next refresh saves again.
            log.exception("Could not save the Ring sign-in")

    auth = Auth(USER_AGENT, token, save, _saved(path).get("hardware_id"))
    return auth


async def sign_in(settings: Settings, email: str, password: str, code: str | None) -> None:
    """Raises Requires2FAError when Ring sent a code that has to be given."""
    auth = _open_auth(settings.ring_token_path, None)
    try:
        async with asyncio.timeout(SIGN_IN_TIMEOUT_S):
            await auth.async_fetch_token(email, password, code)
    except TimeoutError as err:
        raise RingTimeout("Ring did not answer the sign-in") from err
    finally:
        await auth.async_close()


class RingAccount:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ring: Ring | None = None
        self._listener: RingEventListener | None = None
        self._starting: asyncio.Task[bool] | None = None
        self._sign_in: str | None = None
        self.pace = Pace(settings.backfill_gap_s)

    def replaced(self) -> bool:
        """Whether someone signed in since the last `connect`."""
        return _saved(self._settings.ring_token_path).get("sign_in") not in (None, self._sign_in)

    @property
    def listening(self) -> bool:
        return bool(self._listener and self._listener.connected)

    async def connect(self) -> None:
        path = self._settings.ring_token_path
        if not path.is_file():
            raise NotSignedIn("Not signed in to Ring yet")
        token = json.loads(path.read_text())
        self._sign_in = token.get("sign_in")
        auth = _open_auth(path, token)
        ring = Ring(auth)
        try:
            async with self.pace.call():
                await ring.async_update_data()
        except AuthenticationError as err:
            await auth.async_close()
            raise NotSignedIn("Ring no longer accepts the saved sign-in") from err
        except Exception:
            await auth.async_close()
            raise
        self._ring = ring

    async def close(self) -> None:
        # Forgotten first, so that nothing of it is left for the next `connect` if stopping fails.
        ring, listener, starting = self._ring, self._listener, self._starting
        self._ring = self._listener = self._starting = None
        try:
            if listener:
                # `stop` waits for a start or a check that is under way, and those can hang.
                for task in (starting, listener.session_refresh_task):
                    if task:
                        task.cancel()
                await listener.stop()
        finally:
            if ring:
                await ring.auth.async_close()

    def _devices(self) -> list[Any]:
        if self._ring is None:
            raise NotSignedIn("Not connected to Ring")
        wanted = self._settings.camera_names
        return [d for d in self._ring.video_devices() if not wanted or d.name in wanted]

    def _device(self, ring_id: int) -> Any:
        for device in self._devices():
            if device.id == ring_id:
                return device
        raise RingError(f"camera {ring_id} is not in this account")

    async def refresh(self) -> list[RingCamera]:
        if self._ring is None:
            raise NotSignedIn("Not connected to Ring")
        async with self.pace.call():
            await self._ring.async_update_data()
        return self.cameras()

    def cameras(self) -> list[RingCamera]:
        return [
            RingCamera(d.id, d.name, d.model or "", _battery(d.battery_life))
            for d in self._devices()
        ]

    async def listen(self, on_event: Callable[[RingMoment], None]) -> bool:
        if self._ring is None:
            raise NotSignedIn("Not connected to Ring")
        if self._listener is None:
            path = self._settings.ring_fcm_credentials_path
            self._listener = RingEventListener(
                self._ring,
                json.loads(path.read_text()) if path.is_file() else None,
                lambda c: save_private(path, c),
            )
            self._listener.add_notification_callback(lambda e: _forward(e, on_event))
        self._starting = starting = asyncio.create_task(self._listener.start(timeout=15))
        await asyncio.wait({starting})  # unlike `await starting`, survives `close` cancelling it
        return not starting.cancelled() and starting.result()

    async def history(self, ring_id: int, since: datetime) -> list[RingMoment]:
        """Every motion and ring since then, newest first. Ring answers a page at a time.

        The pages after the first read old news, so they keep the backfill's pace."""
        found: list[RingMoment] = []
        last = None
        while True:
            async with self.pace.call(backfill=last is not None):
                rows = await self._device(ring_id).async_history(
                    limit=HISTORY_PAGE, convert_timezone=False, older_than=last
                )
            found += [
                RingMoment(
                    ring_id,
                    int(r["id"]),
                    r["kind"],
                    _utc(r["created_at"]),
                    recording=_recording(r),
                )
                for r in rows
                if r.get("kind") in KINDS
            ]
            if not rows or rows[-1]["id"] == last or _utc(rows[-1]["created_at"]) < since:
                return [m for m in found if m.at >= since]
            last = rows[-1]["id"]

    def has_recordings(self, ring_id: int) -> bool:
        return bool(self._device(ring_id).has_subscription)

    async def clip(
        self, ring_id: int, event_id: int, target: Path, *, backfill: bool = False
    ) -> int | None:
        """Saves the recording to `target` and says its size, or None when Ring has none (yet).

        In December 2026 Ring answered 404 at the old download address for clips it had, and
        served them by the share link that its app uses; so that is asked first."""
        device = self._device(ring_id)
        size = await self._shared_clip(device, event_id, target, backfill)
        if size is not None:
            return size
        try:
            async with self.pace.call(backfill=backfill):
                found = await device.async_recording_download(event_id, timeout=60)
        except RingError as err:
            if status_of(err) != NOT_FOUND:
                raise
            found = None
        if not found:
            return None
        _replace(target, found)
        return len(found)

    async def _shared_clip(
        self, device: Any, event_id: int, target: Path, backfill: bool
    ) -> int | None:
        try:
            async with self.pace.call(backfill=backfill):
                url = await device.async_recording_url(event_id)
                if url:
                    return await _download(url, target, MAX_CLIP_BYTES, "clip")
        except RingError as err:
            if status_of(err) == NOT_FOUND:
                return None
            raise
        return None

    async def recording(
        self, ring_id: int, event_id: int, *, backfill: bool = False
    ) -> RingRecording | None:
        """What the newest page of the history says of a new event, or None while it is not
        listed. Ring answers 404 to `older_than` with an id it does not know, so an event is
        looked for among the newest, never asked for by its own id."""
        async with self.pace.call(backfill=backfill):
            rows = await self._device(ring_id).async_history(
                limit=HISTORY_PAGE, convert_timezone=False
            )
        for row in rows:
            if int(row["id"]) == event_id:
                return _recording(row)
        return None

    async def picture(self, url: str, target: Path, *, backfill: bool = False) -> bool:
        """Saves Ring's picture of an event from the link in its history."""
        async with self.pace.call(backfill=backfill):
            return await _download(url, target, MAX_PICTURE_BYTES, "picture") is not None

    async def snapshot(self, ring_id: int) -> bytes | None:
        """A picture taken now. Battery cameras refuse while they record."""
        async with self.pace.call():
            picture: bytes | None = await self._device(ring_id).async_get_snapshot(
                retries=8, delay=2
            )
        return picture


def _recording(row: dict[str, Any]) -> RingRecording:
    status = (row.get("recording") or {}).get("status")
    url = row.get("snapshot_url")
    picture = url if isinstance(url, str) and url.startswith("https://") else None
    return RingRecording(status or None, picture)


async def _download(url: str, target: Path, limit: int, what: str) -> int | None:
    """Streams a signed link to `target` and says its size, or None when it is not there."""
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        async with (
            httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as client,
            client.stream("GET", url, follow_redirects=True) as response,
        ):
            if response.status_code == 404:
                return None
            if response.is_error:
                code = response.status_code
                raise RingError(f"{what} download answered {code}") from Answered(code)
            size = 0
            with part.open("wb") as f:
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise RingError(f"{what} is over {limit // 2**20} MB")
                    f.write(chunk)
        part.replace(target)
        return size
    except httpx.HTTPError as err:
        # Not the error's text: it holds the signed link.
        raise RingError(f"{what} download: {type(err).__name__}") from err
    finally:
        part.unlink(missing_ok=True)


def _replace(target: Path, data: bytes) -> None:
    """Readers see the old file or the new one, never half of one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    part.write_bytes(data)
    part.replace(target)


def _battery(value: Any) -> int | None:
    return int(value) if value is not None else None


def _utc(value: datetime | str) -> datetime:
    at = datetime.fromisoformat(value) if isinstance(value, str) else value
    return at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)


def _forward(event: RingEvent, on_event: Callable[[RingMoment], None]) -> None:
    # A repeated push may carry Ring's own description, so repeats are passed on as well.
    if event.kind in KINDS:
        at = datetime.fromtimestamp(event.now, UTC)
        on_event(RingMoment(event.doorbot_id, event.id, event.kind, at, event.description))
