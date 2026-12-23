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

log = logging.getLogger(__name__)

USER_AGENT = f"OpenRingDetector/{__version__}"
KINDS = {"motion", "ding"}
SIGN_IN_TIMEOUT_S = 30
MAX_CLIP_BYTES = 500 * 2**20
MAX_PICTURE_BYTES = 20 * 2**20
READY = "ready"


class NotSignedIn(Exception):
    """There is no Ring token, or Ring no longer accepts it."""


@dataclass(frozen=True)
class RingCamera:
    ring_id: int
    name: str
    model: str
    battery: int | None


@dataclass(frozen=True)
class RingMoment:
    """A motion or doorbell event, from the push or from the history."""

    camera_id: int
    event_id: int
    kind: str
    at: datetime
    description: str | None = None


@dataclass(frozen=True)
class RingRecording:
    """What Ring's history says of an event."""

    status: str | None  # READY once the clip can be downloaded; None when there is none
    picture_url: str | None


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
        """Every motion and ring since then, newest first. Ring answers a page at a time."""
        found: list[RingMoment] = []
        last = None
        while True:
            rows = await self._device(ring_id).async_history(
                limit=30, convert_timezone=False, older_than=last
            )
            found += [
                RingMoment(ring_id, int(r["id"]), r["kind"], _utc(r["created_at"]))
                for r in rows
                if r.get("kind") in KINDS
            ]
            if not rows or rows[-1]["id"] == last or _utc(rows[-1]["created_at"]) < since:
                return [m for m in found if m.at >= since]
            last = rows[-1]["id"]

    def has_recordings(self, ring_id: int) -> bool:
        return bool(self._device(ring_id).has_subscription)

    async def clip(self, ring_id: int, event_id: int, target: Path) -> int | None:
        """Saves the recording to `target` and says its size, or None when Ring has none (yet)."""
        device = self._device(ring_id)
        try:
            found = await device.async_recording_download(event_id, timeout=60)
        except RingError as err:
            if getattr(err.__cause__, "status", None) != 404:
                raise
            found = None
        if found:
            _replace(target, found)
            return len(found)
        # In December 2026 Ring answered 404 at that address for clips it had, and served them
        # by the share link that its app uses.
        return await self._shared_clip(device, event_id, target)

    async def _shared_clip(self, device: Any, event_id: int, target: Path) -> int | None:
        try:
            url = await device.async_recording_url(event_id)
        except RingError as err:
            if getattr(err.__cause__, "status", None) == 404:
                return None
            raise
        if not url:
            return None
        return await _download(url, target, MAX_CLIP_BYTES, "clip")

    async def recording(self, ring_id: int, event_id: int) -> RingRecording | None:
        """What the history says of the event, or None while it does not list the event yet."""
        rows = await self._device(ring_id).async_history(
            limit=1, convert_timezone=False, older_than=event_id + 1
        )
        for row in rows:
            if int(row["id"]) == event_id:
                status = (row.get("recording") or {}).get("status")
                url = row.get("snapshot_url")
                picture = url if isinstance(url, str) and url.startswith("https://") else None
                return RingRecording(status or None, picture)
        return None

    async def picture(self, url: str, target: Path) -> bool:
        """Saves Ring's picture of an event from the link in its history."""
        return await _download(url, target, MAX_PICTURE_BYTES, "picture") is not None

    async def snapshot(self, ring_id: int) -> bytes | None:
        """A picture taken now. Battery cameras refuse while they record."""
        picture: bytes | None = await self._device(ring_id).async_get_snapshot(retries=8, delay=2)
        return picture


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
                raise RingError(f"{what} download answered {response.status_code}")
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
