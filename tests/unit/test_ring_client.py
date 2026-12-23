"""The Ring account, with the library's network replaced."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from ring_doorbell import Auth, Ring, RingError

from ring_detector.config import Settings
from ring_detector.ring_client import RingAccount

T0 = datetime(2026, 1, 10, 14, 0, tzinfo=UTC)


class Device:
    id = 1
    name = "Porch"

    def __init__(self) -> None:
        self.error: Exception | None = None

    async def async_history(self, *, limit: int, older_than: int | None = None, **_: Any) -> Any:
        ids = [i for i in range(200, 0, -1) if older_than is None or i < older_than]
        return [
            {"id": i, "kind": "motion", "created_at": f"{T0 - timedelta(minutes=200 - i):%FT%TZ}"}
            for i in ids[:limit]
        ]

    async def async_recording_download(self, *_: Any, **__: Any) -> bytes:
        raise self.error or AssertionError


@pytest.fixture
def device() -> Device:
    return Device()


@pytest.fixture
def account(device: Device, tmp_path: Path) -> RingAccount:
    account = RingAccount(Settings(_env_file=None, ring_token_path=tmp_path / "token.cache"))
    account._ring = SimpleNamespace(video_devices=lambda: [device])  # type: ignore[assignment]
    return account


def test_history_goes_back_as_far_as_asked(account: RingAccount) -> None:
    moments = asyncio.run(account.history(1, T0 - timedelta(minutes=100)))
    assert [m.event_id for m in moments] == list(range(200, 99, -1))


def test_a_recording_that_is_not_there_is_not_an_error(
    account: RingAccount, device: Device
) -> None:
    class Missing(Exception):
        status = 404

    device.error = RingError("HTTP error with status code 404")
    device.error.__cause__ = Missing()
    assert asyncio.run(account.clip(1, 5)) is None
    Missing.status = 503
    with pytest.raises(RingError):
        asyncio.run(account.clip(1, 5))


def _connected(account: RingAccount, monkeypatch: pytest.MonkeyPatch) -> Auth:
    async def nothing(_: Ring) -> None: ...

    monkeypatch.setattr(Ring, "async_update_data", nothing)
    asyncio.run(account.connect())
    assert account._ring
    return account._ring.auth


def test_a_new_container_is_the_same_device_to_ring(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = account._settings.ring_token_path
    path.write_text('{"refresh_token": "a"}')
    monkeypatch.setattr("uuid.getnode", lambda: 1)
    first = _connected(account, monkeypatch)
    assert first.token_updater
    first.token_updater({"refresh_token": "b"})
    assert json.loads(path.read_text())["refresh_token"] == "b"
    monkeypatch.setattr("uuid.getnode", lambda: 2)
    assert _connected(account, monkeypatch).hardware_id == first.hardware_id


def test_a_full_disk_does_not_break_the_session(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch
) -> None:
    account._settings.ring_token_path.write_text('{"refresh_token": "a"}')
    auth = _connected(account, monkeypatch)

    def full(*_: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("ring_detector.ring_client.save_private", full)
    assert auth.token_updater
    auth.token_updater({"refresh_token": "b"})
