"""The Ring account: sign-in, push events, history, clips and snapshots."""

from __future__ import annotations

import contextlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ring_doorbell import Auth, AuthenticationError, Ring, RingError, RingEventListener
from ring_doorbell.event import RingEvent

from ring_detector import __version__
from ring_detector.config import Settings

log = logging.getLogger(__name__)

USER_AGENT = f"OpenRingDetector/{__version__}"
KINDS = {"motion", "ding"}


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


def save_private(path: Path, data: Any) -> None:
    """Tokens are written owner-only and replaced whole: a torn file means signing in again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(data, f)
    part.replace(path)


def _hardware_id(path: Path) -> str | None:
    """The id Ring knows this installation by. The library takes it from the network card, and every
    new container has another one: https://github.com/python-ring-doorbell/python-ring-doorbell
    (`Auth.__init__`: "stay the same for this physical device to prevent multiple auth entries")."""
    with contextlib.suppress(OSError, ValueError):
        return json.loads(path.read_text()).get("hardware_id")
    return None


def _open_auth(path: Path, token: dict[str, Any] | None) -> Auth:
    def save(new: dict[str, Any]) -> None:
        try:
            save_private(path, new | {"hardware_id": auth.hardware_id})
        except OSError:
            if token is None:
                raise
            # The session goes on with the token in memory; the next refresh saves again.
            log.exception("Could not save the Ring sign-in")

    auth = Auth(USER_AGENT, token, save, _hardware_id(path))
    return auth


async def sign_in(settings: Settings, email: str, password: str, code: str | None) -> None:
    """Raises Requires2FAError when Ring sent a code that has to be given."""
    auth = _open_auth(settings.ring_token_path, None)
    try:
        await auth.async_fetch_token(email, password, code)
    finally:
        await auth.async_close()


class RingAccount:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ring: Ring | None = None
        self._listener: RingEventListener | None = None

    @property
    def listening(self) -> bool:
        return bool(self._listener and self._listener.connected)

    async def connect(self) -> None:
        path = self._settings.ring_token_path
        if not path.is_file():
            raise NotSignedIn("Not signed in to Ring yet")
        auth = _open_auth(path, json.loads(path.read_text()))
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
        if self._listener:
            await self._listener.stop()
        if self._ring:
            await self._ring.auth.async_close()
        self._ring = self._listener = None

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
        return await self._listener.start(timeout=15)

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

    async def clip(self, ring_id: int, event_id: int) -> bytes | None:
        """The recording, or None when Ring has none (yet)."""
        try:
            return await self._device(ring_id).async_recording_download(event_id, timeout=60)
        except RingError as err:
            if getattr(err.__cause__, "status", None) == 404:
                return None
            raise

    async def snapshot(self, ring_id: int) -> bytes | None:
        """A picture taken now. Battery cameras refuse while they record."""
        return await self._device(ring_id).async_get_snapshot(retries=8, delay=2)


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
