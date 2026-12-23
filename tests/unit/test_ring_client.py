"""The Ring account, with the library's network replaced."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from ring_doorbell import Auth, Ring, RingError, RingEventListener

from ring_detector import ring_client
from ring_detector.config import Settings
from ring_detector.ring_client import RingAccount, RingRecording, sign_in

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

    async def async_recording_download(self, *_: Any, **__: Any) -> bytes | None:
        if self.error:
            raise self.error
        return None

    async def async_recording_url(self, recording_id: int) -> str | None:
        return f"https://cdn.test/{recording_id}.mp4" if recording_id == 7 else None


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
    account: RingAccount, device: Device, tmp_path: Path
) -> None:
    class Missing(Exception):
        status = 404

    device.error = RingError("HTTP error with status code 404")
    device.error.__cause__ = Missing()
    assert asyncio.run(account.clip(1, 5, tmp_path / "5.mp4")) is None
    Missing.status = 503
    with pytest.raises(RingError):
        asyncio.run(account.clip(1, 5, tmp_path / "5.mp4"))


def _cdn(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[httpx.Request], httpx.Response]
) -> None:
    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(answer))
    monkeypatch.setattr(httpx, "AsyncClient", client)


def test_a_recording_comes_by_its_share_link_when_the_old_address_fails(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cdn(
        monkeypatch,
        lambda request: httpx.Response(200, content=b"mp4 " + str(request.url).encode()),
    )
    target = tmp_path / "7.mp4"
    assert asyncio.run(account.clip(1, 7, target)) == len(b"mp4 https://cdn.test/7.mp4")
    assert target.read_bytes() == b"mp4 https://cdn.test/7.mp4"
    assert asyncio.run(account.clip(1, 8, tmp_path / "8.mp4")) is None


def test_a_dropped_download_is_a_ring_error(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("cdn down", request=request)

    _cdn(monkeypatch, refuse)
    with pytest.raises(RingError) as err:
        asyncio.run(account.clip(1, 7, tmp_path / "7.mp4"))
    assert "cdn.test" not in str(err.value)  # the link is signed
    assert list(tmp_path.iterdir()) == []


def test_a_clip_over_the_size_limit_is_not_kept(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ring_client, "MAX_CLIP_BYTES", 10)
    _cdn(monkeypatch, lambda _: httpx.Response(200, content=b"x" * 11))
    with pytest.raises(RingError):
        asyncio.run(account.clip(1, 7, tmp_path / "7.mp4"))
    assert list(tmp_path.iterdir()) == []


ROWS = {
    7: {"id": 7, "recording": {"status": "ready"}, "snapshot_url": "https://cdn.test/7.jpg"},
    6: {"id": 6, "recording": {"status": "processing"}, "snapshot_url": ""},
    5: {"id": 5, "recording": None},
}


def _history_of(rows: dict[int, dict[str, Any]], asked: list[dict[str, Any]]) -> Any:
    async def history(**params: Any) -> list[dict[str, Any]]:
        asked.append(params)
        older_than = params.get("older_than")
        if older_than is not None and older_than not in rows:
            # December 2026: Ring answered 404 Not Found to older_than = event id + 1.
            raise RingError("HTTP error with status code 404")
        newest = [r for i, r in sorted(rows.items(), reverse=True) if i < (older_than or 1e9)]
        return [
            {"kind": "motion", "created_at": f"{T0:%FT%TZ}"} | r for r in newest[: params["limit"]]
        ]

    return history


def test_the_newest_history_page_says_whether_a_recording_is_ready(
    account: RingAccount, device: Device, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[dict[str, Any]] = []
    monkeypatch.setattr(device, "async_history", _history_of(ROWS, asked))
    assert asyncio.run(account.recording(1, 7)) == RingRecording("ready", "https://cdn.test/7.jpg")
    assert asyncio.run(account.recording(1, 6)) == RingRecording("processing", None)
    assert asyncio.run(account.recording(1, 5)) == RingRecording(None, None)
    assert asyncio.run(account.recording(1, 4)) is None  # not in the history (yet)
    assert len(asked) == 4  # one page each


def test_the_history_says_what_ring_has_of_each_event(
    account: RingAccount, device: Device, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(device, "async_history", _history_of(ROWS, []))
    moments = asyncio.run(account.history(1, T0 - timedelta(minutes=1)))
    assert [(m.event_id, m.recording) for m in moments] == [
        (7, RingRecording("ready", "https://cdn.test/7.jpg")),
        (6, RingRecording("processing", None)),
        (5, RingRecording(None, None)),
    ]


def test_the_share_link_is_asked_first(
    account: RingAccount, device: Device, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cdn(monkeypatch, lambda _: httpx.Response(200, content=b"mp4"))
    device.error = AssertionError("the old address was asked")
    assert asyncio.run(account.clip(1, 7, tmp_path / "7.mp4")) == 3


def test_ring_s_picture_of_an_event_is_saved(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cdn(monkeypatch, lambda _: httpx.Response(200, content=b"jpg"))
    assert asyncio.run(account.picture("https://cdn.test/7.jpg", tmp_path / "7.jpg"))
    assert (tmp_path / "7.jpg").read_bytes() == b"jpg"
    _cdn(monkeypatch, lambda _: httpx.Response(404))
    assert not asyncio.run(account.picture("https://cdn.test/8.jpg", tmp_path / "8.jpg"))
    _cdn(monkeypatch, lambda _: httpx.Response(403))
    with pytest.raises(RingError):
        asyncio.run(account.picture("https://cdn.test/8.jpg", tmp_path / "8.jpg"))
    assert not (tmp_path / "8.jpg").exists()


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


# --- Another sign-in takes over ---


def _signs_in_as(token: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fetch(auth: Auth, *_: Any) -> None:
        assert auth.token_updater
        auth.token_updater({"refresh_token": token})

    monkeypatch.setattr(Auth, "async_fetch_token", fetch)


def test_a_new_sign_in_is_noticed_and_a_refresh_is_not(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = account._settings
    assert not account.replaced()
    _signs_in_as("a", monkeypatch)
    asyncio.run(sign_in(settings, "me@example.com", "pw", None))
    assert account.replaced()
    auth = _connected(account, monkeypatch)
    assert not account.replaced()
    assert auth.token_updater
    auth.token_updater({"refresh_token": "a2"})
    assert not account.replaced()
    _signs_in_as("b", monkeypatch)
    asyncio.run(sign_in(settings, "me@example.com", "pw", None))
    assert account.replaced()


def test_the_old_session_does_not_overwrite_a_new_sign_in(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = account._settings.ring_token_path
    path.write_text('{"refresh_token": "old"}')
    auth = _connected(account, monkeypatch)
    _signs_in_as("new", monkeypatch)
    asyncio.run(sign_in(account._settings, "me@example.com", "pw", None))
    assert auth.token_updater
    auth.token_updater({"refresh_token": "old2"})
    assert json.loads(path.read_text())["refresh_token"] == "new"
    assert path.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize("stuck", ["starting", "maintaining"])
def test_a_hanging_listener_is_not_handed_to_the_new_sign_in(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch, stuck: str
) -> None:
    hanging: asyncio.Event

    async def hang(*_: Any) -> bool:
        hanging.set()
        await asyncio.Event().wait()
        return True

    async def fine(*_: Any) -> bool:
        return True

    async def go() -> None:
        nonlocal hanging
        hanging = asyncio.Event()
        account._ring = Ring(Auth("test", {"refresh_token": "a"}))
        monkeypatch.setattr(RingEventListener, "RECEIVER_CHECK_INTERVAL", 0)
        monkeypatch.setattr(RingEventListener, "_maintain_receiver", hang)
        start = hang if stuck == "starting" else fine
        monkeypatch.setattr(RingEventListener, "_start_locked", start)
        listening = asyncio.create_task(account.listen(lambda _: None))
        await hanging.wait()
        old = account._listener
        assert old
        async with asyncio.timeout(2):
            await account.close()
            await listening
        assert account._listener is None
        assert not old.started

    asyncio.run(go())


def test_a_listener_that_fails_to_stop_is_dropped(
    account: RingAccount, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(_: Any) -> None:
        raise RuntimeError("socket")

    async def go() -> None:
        account._ring = ring = Ring(Auth("test", {"refresh_token": "a"}))
        account._listener = RingEventListener(ring)
        assert ring.auth.session
        monkeypatch.setattr(RingEventListener, "stop", fail)
        with pytest.raises(RuntimeError):
            await account.close()
        assert account._listener is None
        assert ring.auth._local_session is None

    asyncio.run(go())
