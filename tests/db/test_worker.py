"""The worker's loops, with Ring, the models and the clock replaced."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import pytest
from pydantic import SecretStr
from ring_doorbell import RingError
from sqlalchemy import select

from ring_detector import cli
from ring_detector import worker as module
from ring_detector.config import Settings
from ring_detector.db import alerts, llm
from ring_detector.db import events as ev
from ring_detector.db.models import Event, Frame, Notification, Subject
from ring_detector.db.session import session_scope
from ring_detector.ring_client import READY, NotSignedIn, RingCamera, RingMoment, RingRecording
from ring_detector.services import describers, notify
from ring_detector.services.analysis import Analysis
from ring_detector.services.describe import DescribeError, Description, Unavailable
from ring_detector.worker import Worker

from .conftest import Words, clip, thing, vehicle

pytestmark = pytest.mark.db


class Clock:
    def __init__(self) -> None:
        self.at = datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.at

    def forward(self, **by: float) -> None:
        self.at += timedelta(**by)


class Models:
    """Stands in for the Analyzer."""

    text = Words()
    decoded: ClassVar[list[Path]] = []

    def __init__(self, settings: Settings) -> None:
        Models.decoded = []

    def decode(self, path: Path) -> Path:
        Models.decoded.append(path)
        return path

    def clip(self, *_: Any) -> Analysis:
        return clip([thing("person")], [thing("person")])

    def snapshot(self, path: Path, *_: Any) -> Analysis:
        assert cv2.imread(str(path)) is not None
        return clip([thing("person")])


class Ring:
    """Stands in for the account. `trouble` is what every call to Ring runs into."""

    def __init__(self) -> None:
        self.trouble: Exception | None = None
        self.push_trouble: Exception | None = None
        self.moments: list[RingMoment] = []
        self.since: datetime | None = None
        self.listening = False
        self.new_sign_in = False
        self.recorded: RingRecording | None = RingRecording(READY, None)
        self.looked: list[tuple[int, bool]] = []  # (event, backfill) of each history lookup
        self.fetched: list[tuple[int, bool]] = []  # (event, backfill) of each clip download
        self.served = True  # False: Ring answers 404 for the clip

    def _ask(self) -> None:
        if self.trouble:
            raise self.trouble

    def replaced(self) -> bool:
        return self.new_sign_in

    async def connect(self) -> None:
        self.new_sign_in = False
        self._ask()

    async def close(self) -> None:
        self.listening = False

    async def listen(self, _: object) -> bool:
        if self.push_trouble:
            raise self.push_trouble
        self.listening = True
        return True

    def cameras(self) -> list[RingCamera]:
        return [RingCamera(1, "Porch", "", None)]

    async def refresh(self) -> list[RingCamera]:
        self._ask()
        return self.cameras()

    async def history(self, ring_id: int, since: datetime) -> list[RingMoment]:
        self.since = since
        return self.moments

    def has_recordings(self, ring_id: int) -> bool:
        return True

    async def recording(
        self, ring_id: int, event_id: int, *, backfill: bool = False
    ) -> RingRecording | None:
        self.looked.append((event_id, backfill))
        self._ask()
        return self.recorded

    async def clip(
        self, ring_id: int, event_id: int, target: Path, *, backfill: bool = False
    ) -> int | None:
        self.fetched.append((event_id, backfill))
        self._ask()
        if not self.served:
            return None  # Ring answers 404
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"video")
        return 5

    async def picture(self, url: str, target: Path, *, backfill: bool = False) -> bool:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(cv2.imencode(".jpg", np.zeros((40, 80, 3), np.uint8))[1].tobytes())
        return True

    async def snapshot(self, ring_id: int) -> bytes | None:
        self._ask()
        return None


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(module, "now", clock)
    return clock


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, config: Settings, clock: Clock) -> Worker:
    monkeypatch.setattr(module, "Analyzer", Models)
    worker = Worker(config)
    worker._account = Ring()  # type: ignore[assignment]
    worker._connected.set()
    return worker


@pytest.fixture
def ring(worker: Worker) -> Any:
    return worker._account


def minutes_pass(worker: Worker, clock: Clock, minutes: int) -> None:
    async def go() -> None:
        for _ in range(minutes):
            await worker._next_event()
            clock.forward(minutes=1)

    asyncio.run(go())


def motion(clock: Clock, *, hours_ago: float = 0) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        ev.add_event(db, camera.id, 7, "motion", clock.at - timedelta(hours=hours_ago))
    clock.forward(minutes=1)  # past the database's own now()


def status() -> str:
    with session_scope() as db:
        return db.scalars(select(Event.status)).one()


def titles() -> list[str]:
    with session_scope() as db:
        return list(db.scalars(select(Notification.title).order_by(Notification.id)))


# --- Ring in trouble ---


def test_an_hour_of_ring_errors_does_not_cost_the_clip(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    motion(clock)
    ring.trouble = RingError("HTTP error with status code 503")
    minutes_pass(worker, clock, 60)
    assert status() == "pending"
    ring.trouble = None
    minutes_pass(worker, clock, 15)
    assert status() == "done"


def test_a_clip_that_waited_for_the_connection_survives_a_first_error(
    worker: Worker, ring: Ring, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    motion(clock)
    worker._connected.clear()

    async def no_wait(waiting: Any, timeout: float) -> None:
        waiting.close()
        if not worker._connected.is_set():
            raise TimeoutError

    monkeypatch.setattr(module.asyncio, "wait_for", no_wait)
    minutes_pass(worker, clock, 60)
    worker._connected.set()
    ring.trouble = RingError("timeout")
    minutes_pass(worker, clock, 1)
    ring.trouble = None
    minutes_pass(worker, clock, 15)
    assert status() == "done"


def _frames() -> list[str]:
    with session_scope() as db:
        return [p or "" for p in db.scalars(select(Frame.path).order_by(Frame.t_s))]


def test_a_clip_ring_is_still_preparing_is_waited_for(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    motion(clock)
    ring.recorded = RingRecording("processing", "https://cdn.test/7.jpg")
    minutes_pass(worker, clock, 40)
    assert status() == "pending"
    assert [p.rsplit("/", 1)[1] for p in _frames()] == ["ring.jpg"]  # Ring's picture, early
    ring.recorded = RingRecording(READY, "https://cdn.test/7.jpg")
    minutes_pass(worker, clock, 1)
    assert status() == "done"
    assert len(_frames()) == 2  # the clip's frames take the place of Ring's picture
    assert not any(worker._archive.root.rglob("ring.jpg"))


def test_an_event_without_a_recording_ends_on_ring_s_picture(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    motion(clock)
    ring.recorded = RingRecording(None, "https://cdn.test/7.jpg")
    minutes_pass(worker, clock, 30)
    assert status() == "done"
    assert len(_frames()) == 1
    with session_scope() as db:
        assert db.scalars(select(Event.labels)).one() == {"person": 1}


def test_an_event_without_a_recording_or_a_picture_fails(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    motion(clock)
    ring.recorded = None
    minutes_pass(worker, clock, 30)
    assert status() == "failed"


def test_a_clip_that_kills_the_worker_is_given_up(worker: Worker, clock: Clock) -> None:
    motion(clock)
    with session_scope() as db:
        db.scalars(select(Event)).one().clip_path = "clips/killer.mp4"
    for _ in range(3):  # claimed, then the process died
        assert worker._claim()
        clock.forward(minutes=11)
    asyncio.run(worker._next_event())
    assert status() == "failed"


def test_new_motion_does_not_wait_for_the_backfill(worker: Worker, clock: Clock) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        for n in range(20):
            ev.add_event(db, camera.id, n, "motion", clock.at - timedelta(days=180 - n))
        ev.add_event(db, camera.id, 99, "motion", clock.at)
    clock.forward(minutes=1)
    asyncio.run(worker._next_event())
    with session_scope() as db:
        done = select(Event.ring_event_id).where(Event.status == "done")
        assert db.scalars(done).all() == [99]


def test_the_history_is_read_back_to_the_last_known_event(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    motion(clock, hours_ago=5 * 24)
    ring.moments = [RingMoment(1, 8, "motion", clock.at - timedelta(hours=70))]
    asyncio.run(worker._read_history())
    assert ring.since
    last_known = clock.at - timedelta(days=5, minutes=1)
    assert last_known - timedelta(hours=2) < ring.since <= last_known
    with session_scope() as db:
        assert ev.pending_count(db) == 2
    asyncio.run(worker._read_history())
    assert ring.since > clock.at - timedelta(hours=2)


def test_a_restart_reads_only_what_it_has_not_read(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    asyncio.run(worker._read_history())
    assert ring.since
    assert ring.since <= clock.at - module.FIRST_LOOK_BACK  # a new install
    clock.forward(hours=1)
    worker._read_until = None  # the process started again
    asyncio.run(worker._read_history())
    assert ring.since >= clock.at - timedelta(hours=2, minutes=1)


def test_the_history_is_read_as_soon_as_someone_signs_in(
    worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def not_yet(waiting: Any, timeout: float) -> None:
        waiting.close()
        raise TimeoutError

    monkeypatch.setattr(module.asyncio, "wait_for", not_yet)
    assert asyncio.run(worker._read_history())  # again at once, not after a pause of minutes


def test_only_the_chosen_cameras_make_events(worker: Worker, clock: Clock) -> None:
    with session_scope() as db:
        ev.upsert_camera(db, 1, "Porch")
        ev.upsert_camera(db, 2, "Bedroom")
    worker._settings.ring_camera_name = "Porch"
    worker._ingest([RingMoment(n, n, "motion", clock.at) for n in (1, 2)])
    with session_scope() as db:
        assert ev.pending_count(db) == 1


def test_a_refused_sign_in_is_told_once_a_day(worker: Worker, ring: Ring, clock: Clock) -> None:
    worker._connected.clear()
    worker._settings.ring_token_path = worker._settings.archive_dir / "token"
    ring.trouble = NotSignedIn("Not signed in to Ring yet")
    asyncio.run(worker._keep_connected())
    assert titles() == []  # nothing is set up yet
    worker._settings.ring_token_path.write_text("{}")
    for _ in range(3):
        asyncio.run(worker._keep_connected())
    assert titles() == ["Ring needs you to sign in again"]


@pytest.mark.parametrize("before", ["never signed in", "refused", "still connected"])
def test_a_new_sign_in_is_used_within_ten_seconds(
    worker: Worker, ring: Ring, monkeypatch: pytest.MonkeyPatch, before: str
) -> None:
    """Counted in polls for a new sign-in, not in seconds, which a loaded machine stretches."""
    faster = 10
    repeat, pause, connect = worker._repeat, worker._pause, ring.connect
    notice = worker._notice_sign_in
    idle, connected = asyncio.Event(), asyncio.Event()
    every_s: dict[str, float] = {}
    polls = 0
    signed_in_at: int | None = None  # polls made before the new sign-in
    taken: list[int] = []  # polls from the new sign-in to each reconnect

    async def only_ring(name: str, step: Any, every: float) -> None:
        if name in ("ring", "sign-in"):
            every_s[name] = every
            await repeat(name, step, every)

    async def short_pause(seconds: float, wake: asyncio.Event | None = None) -> None:
        if wake is worker._new_sign_in:
            idle.set()  # the ring loop has made its first try and waits
        await pause(seconds / faster, wake)

    async def counted_notice() -> bool:
        nonlocal polls
        polls += 1
        return await notice()

    async def watched_connect() -> None:
        if signed_in_at is not None:
            taken.append(polls - signed_in_at)
        await connect()
        connected.set()

    async def go() -> None:
        nonlocal signed_in_at
        running = asyncio.create_task(worker.run())
        async with asyncio.timeout(10):  # these two only end a hang
            await idle.wait()
        assert ring.listening == (before == "still connected")
        connected.clear()
        signed_in_at = polls
        ring.trouble, ring.new_sign_in = None, True
        async with asyncio.timeout(10):
            await connected.wait()
        worker._stop.set()
        await running

    monkeypatch.setattr(ring, "connect", watched_connect)
    monkeypatch.setattr(worker, "_notice_sign_in", counted_notice)
    monkeypatch.setattr(worker, "_repeat", only_ring)
    monkeypatch.setattr(worker, "_pause", short_pause)
    worker._connected.clear()
    if before != "still connected":
        ring.trouble = NotSignedIn(before)
    asyncio.run(go())
    assert taken[0] <= 10 // every_s["sign-in"]  # the polls that fit in ten seconds
    with session_scope() as db:
        state = alerts.get_state(db, "ring")
        assert state
        assert state.value == {"state": "listening", "cameras": ["Porch"]}


def test_a_long_silence_from_ring_is_told(worker: Worker, ring: Ring, clock: Clock) -> None:
    worker._connected.clear()
    ring.trouble = RingError("HTTP error with status code 410")
    asyncio.run(worker._keep_connected())
    assert titles() == []
    clock.forward(hours=7)
    asyncio.run(worker._keep_connected())
    assert titles() == ["No contact with Ring"]


def test_without_push_the_state_says_polling(worker: Worker, ring: Ring) -> None:
    ring.push_trouble = RuntimeError("blocked")
    asyncio.run(worker._keep_connected())
    with session_scope() as db:
        state = alerts.get_state(db, "ring")
        assert state
        assert state.value["state"] == "polling"


def test_a_failed_look_is_not_asked_for_again(worker: Worker, ring: Ring) -> None:
    with session_scope() as db:
        ev.upsert_camera(db, 1, "Porch").snapshot_requested_at = datetime.now(UTC)
    ring.trouble = ValueError("not JSON")
    asyncio.run(worker._requested_snapshots())
    with session_scope() as db:
        [camera] = ev.cameras(db)
        assert camera.snapshot_requested_at is None
        assert camera.snapshot_error


# --- Upkeep ---


def _open_visit(worker: Worker, clock: Clock) -> None:
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle", pay_on_departure=True)
        db.add(her)
        camera = ev.upsert_camera(db, 1, "Porch")
        db.flush()
        look = module.Look(clock.at - timedelta(hours=7), True, True)
        worker._pipeline.look(db, her, camera.id, look, None)


def test_a_visit_is_not_timed_out_before_the_missed_clips_are_read(
    worker: Worker, clock: Clock
) -> None:
    _open_visit(worker, clock)
    worker._tidy()
    assert titles() == []
    asyncio.run(worker._read_history())
    worker._tidy()
    assert titles() == ["Housekeeper probably left Porch"]


def test_a_look_counts_from_when_it_was_asked_for(
    worker: Worker, ring: Ring, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    _open_visit(worker, clock)
    asked = clock.at
    with session_scope() as db:
        her = db.scalars(select(Subject.id)).one()

    async def slow(_: int) -> bytes:
        clock.forward(seconds=20)
        return b"jpg"

    monkeypatch.setattr(ring, "snapshot", slow)
    parked = clip([vehicle(subject=her)])
    monkeypatch.setattr(Models, "snapshot", lambda *_: parked, raising=False)
    asyncio.run(worker._check_visits())
    with session_scope() as db:  # she drove off while the camera took the picture
        leaving = module.Look(asked + timedelta(seconds=5), True, False)
        her_row = db.get_one(Subject, her)
        worker._pipeline.look(db, her_row, ev.cameras(db)[0].id, leaving, None)
    assert titles() == ["Housekeeper left Porch"]


def test_a_file_that_cannot_be_removed_does_not_stop_the_reminders(
    worker: Worker, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: Any) -> int:
        raise PermissionError("read-only file system")

    _open_visit(worker, clock)
    asyncio.run(worker._read_history())
    monkeypatch.setattr(module, "apply_retention", refuse)
    with pytest.raises(PermissionError):
        worker._tidy()
    assert titles() == ["Housekeeper probably left Porch"]


def test_a_stuck_loop_ends_the_process(worker: Worker, monkeypatch: pytest.MonkeyPatch) -> None:
    ended: list[int] = []
    monkeypatch.setattr("os._exit", ended.append)

    async def go() -> None:
        loop = asyncio.get_running_loop()
        hang = asyncio.Event()

        async def step() -> bool:
            await hang.wait()
            return False

        task = asyncio.create_task(worker._repeat("events", step, 5))
        await asyncio.sleep(0)
        await worker._heartbeat()
        assert ended == []
        real = loop.time
        loop.time = lambda: real() + 3600  # type: ignore[method-assign]
        await worker._heartbeat()
        loop.time = real  # type: ignore[method-assign]
        worker._stop.set()
        hang.set()
        await task

    asyncio.run(go())
    assert ended == [1]


# --- Vision model and channels ---


def test_a_clip_is_described_once_the_vision_model_is_back(
    worker: Worker, clock: Clock, happen: Callable[..., Event]
) -> None:
    class Vision:
        kind, name = "local", "vision"
        down = True

        def describe(self, sheet: bytes, notes: str) -> Description:
            if self.down:
                raise DescribeError("connection refused")
            return Description(summary="A crash.", incident="likely", incident_reason="A crash.")

    vision = Vision()
    worker._chain = lambda: [vision]
    with session_scope() as db:
        happen(db, 60, clip([thing("person")])).describe_status = "pending"
    for _ in range(10):
        clock.forward(minutes=1)
        worker._describe()
    vision.down = False
    clock.forward(minutes=30)
    worker._describe()
    with session_scope() as db:
        assert db.scalars(select(Event.incident)).one() == "likely"
        assert db.scalars(select(Notification.title)).one() == "Accident or damage at Porch"


def test_an_alert_waits_out_a_long_outage(
    worker: Worker, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = True

    def send(*_: Any) -> None:
        if down:
            raise notify.SendError("no route to host")

    monkeypatch.setattr(notify, "send", send)
    with session_scope() as db:
        row = {"channel": "ntfy", "dedupe_key": "a", "title": "Time to pay", "body": ""}
        alerts.enqueue(db, [row])
    for _ in range(5 * 60):
        worker._send_one()
        clock.forward(minutes=1)
    down = False
    clock.forward(minutes=30)
    assert worker._send_one()
    with session_scope() as db:
        assert db.scalars(select(Notification.status)).one() == "sent"


class Vision:
    kind, name = "local", "vision"

    def __init__(self, trouble: Exception | None) -> None:
        self.trouble = trouble
        self.asked = 0

    def describe(self, sheet: bytes, notes: str) -> Description:
        self.asked += 1
        if self.trouble:
            raise self.trouble
        return Description(summary="A person.", incident="none", incident_reason="")


def _to_describe(worker: Worker, happen: Callable[..., Event], trouble: Exception) -> Vision:
    vision = Vision(trouble)
    worker._chain = lambda: [vision]
    with session_scope() as db:
        happen(db, 60, clip([thing("person")])).describe_status = "pending"
    return vision


def _described() -> tuple[str, int]:
    with session_scope() as db:
        event = db.scalars(select(Event)).one()
        return event.describe_status, event.attempts


def test_a_vision_model_that_is_away_costs_no_tries(
    worker: Worker, clock: Clock, happen: Callable[..., Event]
) -> None:
    vision = _to_describe(worker, happen, Unavailable("connection refused"))
    clock.forward(minutes=1)
    for _ in range(20):
        worker._describe()
        clock.forward(seconds=30)
        worker._describe()  # it rests a minute
        clock.forward(seconds=31)
    assert vision.asked == 20
    assert _described() == ("pending", 0)
    with session_scope() as db:
        state = alerts.get_state(db, "describer")
        assert state
        assert state.value["state"] == "waiting"
    vision.trouble = None
    worker._describe()
    assert _described()[0] == "done"
    with session_scope() as db:
        state = alerts.get_state(db, "describer")
        assert state
        assert state.value == {"state": "ok"}


def test_a_clip_the_vision_model_cannot_read_is_given_up(
    worker: Worker, clock: Clock, happen: Callable[..., Event]
) -> None:
    _to_describe(worker, happen, DescribeError("broken JSON"))
    for _ in range(module.MAX_DESCRIPTIONS):
        clock.forward(hours=5)
        worker._describe()
    assert _described()[0] == "failed"


def test_two_workers_do_not_describe_the_same_clip(
    worker: Worker, happen: Callable[..., Event]
) -> None:
    with session_scope() as db:
        for minutes in (10, 20):
            happen(db, minutes, clip([thing("person")])).describe_status = "pending"
    with session_scope() as first, session_scope() as second:
        taken = ev.next_to_describe(first, datetime.now(UTC) + timedelta(minutes=1))
        other = ev.next_to_describe(second, datetime.now(UTC) + timedelta(minutes=1))
        assert taken
        assert other
        assert taken.id != other.id


def _ringd(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr("sys.argv", ["ringd", *args])
    cli.main()


def test_the_owner_can_read_further_back_in_the_history(
    worker: Worker, ring: Ring, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    asyncio.run(worker._read_history())
    _ringd(monkeypatch, "history", "--days", "90")
    ring.moments = [RingMoment(1, 8, "motion", clock.at - timedelta(days=80))]
    asyncio.run(worker._read_history())
    assert ring.since
    assert ring.since < clock.at - timedelta(days=90) + timedelta(minutes=1)
    with session_scope() as db:
        assert ev.pending_count(db) == 1
    asyncio.run(worker._read_history())
    assert ring.since > clock.at - timedelta(hours=2)  # asked once


@pytest.mark.parametrize("days", ["0", "181"])
def test_the_history_goes_back_at_most_half_a_year(
    monkeypatch: pytest.MonkeyPatch, days: str
) -> None:
    with pytest.raises(SystemExit):
        _ringd(monkeypatch, "history", "--days", days)


# --- Old clips (`ringd history`) ---


def from_history(
    worker: Worker,
    clock: Clock,
    recording: RingRecording | None,
    *,
    days_ago: float = 30,
    event_id: int = 7,
) -> None:
    with session_scope() as db:
        ev.upsert_camera(db, 1, "Porch")
    at = clock.at - timedelta(days=days_ago)
    worker._ingest([RingMoment(1, event_id, "motion", at, recording=recording)])
    clock.forward(minutes=1)


def backfill(worker: Worker) -> None:
    """What the backfill loop and the events loop do until neither has work."""

    async def go() -> None:
        while await worker._next_backfill() or await worker._next_event():
            pass

    asyncio.run(go())


def error() -> str | None:
    with session_scope() as db:
        return db.scalars(select(Event.error)).one()


def test_an_old_clip_is_fetched_without_asking_ring_s_history_again(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    from_history(worker, clock, RingRecording(READY, "https://cdn.test/7.jpg"))
    backfill(worker)
    assert status() == "done"
    assert ring.looked == []
    assert ring.fetched == [(7, True)]
    assert not any(worker._archive.root.rglob("ring.jpg"))  # nobody waits for an early picture


def test_an_old_event_without_a_recording_ends_on_its_picture_at_once(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    from_history(worker, clock, RingRecording(None, "https://cdn.test/7.jpg"))
    backfill(worker)
    assert status() == "done"
    assert (ring.looked, ring.fetched) == ([], [])
    assert len(_frames()) == 1


def test_an_old_clip_ring_will_not_serve_ends_with_the_reason(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    """December 2026: Ring answered 404 for every old clip, and each was tried again unseen."""
    ring.served = False
    from_history(worker, clock, RingRecording(READY, None))
    backfill(worker)
    assert status() == "failed"
    assert "Ring did not serve the clip" in (error() or "")
    assert ring.fetched == [(7, True)]


def test_a_ring_error_is_logged_once_and_kept_on_the_event(
    worker: Worker, ring: Ring, clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    from_history(worker, clock, RingRecording(READY, None))
    ring.trouble = RingError("HTTP error with status code 503")
    for _ in range(4):
        clock.forward(hours=1)
        backfill(worker)
    assert len(ring.fetched) == 4
    with session_scope() as db:
        event = db.scalars(select(Event)).one()
        assert (event.status, event.error) == ("pending", "Ring: HTTP error with status code 503")
        assert event.next_try_at > clock.at  # not held by its claim: told when to come back
        uuid = str(event.uuid)
    assert len([r for r in caplog.records if uuid in r.getMessage()]) == 1


def test_new_motion_is_looked_for_without_the_backfill_s_pace(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    motion(clock)
    minutes_pass(worker, clock, 1)
    assert status() == "done"
    assert ring.looked == [(7, False)]
    assert ring.fetched == [(7, False)]


def test_a_new_event_ring_does_not_list_fails_with_the_reason(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    motion(clock)
    ring.recorded = None
    minutes_pass(worker, clock, 30)
    assert status() == "failed"
    assert "does not list" in (error() or "")


@pytest.mark.parametrize("listed", [True, False])
def test_an_old_event_stored_without_its_history_row_waits_for_one_history_read(
    worker: Worker, ring: Ring, clock: Clock, listed: bool
) -> None:
    motion(clock, hours_ago=24 * 30)  # as the events parked before the rows were kept
    backfill(worker)
    assert status() == "pending"
    assert (ring.looked, ring.fetched) == ([], [])
    at = clock.at - timedelta(days=30, minutes=1)
    ring.moments = [RingMoment(1, 7, "motion", at, recording=RingRecording(READY, None))]
    if not listed:
        ring.moments = []
    asyncio.run(worker._read_history())
    assert ring.since
    assert ring.since <= at
    clock.forward(hours=1)
    backfill(worker)
    assert status() == ("done" if listed else "failed")
    if not listed:
        assert "does not list" in (error() or "")


def test_old_clips_are_fetched_ahead_while_one_is_analysed(
    worker: Worker, ring: Ring, clock: Clock
) -> None:
    worker._settings.backfill_ahead = 2
    for n in range(5):
        from_history(worker, clock, RingRecording(READY, None), days_ago=30 + n, event_id=n)
    with session_scope() as db:
        ev.add_event(db, ev.cameras(db)[0].id, 99, "motion", clock.at)
    clock.forward(minutes=1)

    async def ahead() -> None:
        while await worker._next_backfill():
            pass

    asyncio.run(ahead())
    assert ring.fetched == [(0, True), (1, True)]  # newest first; new motion is not theirs
    assert len(Models.decoded) == 2  # decoded ahead too, while the models work on another
    asyncio.run(worker._next_event())
    assert ring.fetched[-1] == (99, False)  # new motion first
    asyncio.run(ahead())
    assert len(ring.fetched) == 3  # no room yet
    asyncio.run(worker._next_event())
    assert len(Models.decoded) == 3  # new motion's own; the old clip's was ready
    asyncio.run(ahead())
    assert ring.fetched[-1] == (2, True)
    with session_scope() as db:
        done = select(Event.ring_event_id).where(Event.status == "done").order_by(Event.id)
        assert db.scalars(done).all() == [0, 99]


def test_the_owner_releases_the_parked_old_events(
    worker: Worker,
    ring: Ring,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from_history(worker, clock, RingRecording(READY, None))
    with session_scope() as db:  # parked for a day, as on 22 December
        row = db.scalars(select(Event)).one()
        row.next_try_at, row.attempts = clock.at + timedelta(days=1), 3
    backfill(worker)
    assert ring.fetched == []
    _ringd(monkeypatch, "history", "--resume")
    assert "1 waiting event" in capsys.readouterr().out
    with session_scope() as db:
        assert db.scalars(select(Event.attempts)).one() == 0
    backfill(worker)
    assert status() == "done"


def put_off(clock: Clock) -> None:
    """Every waiting event waits for a day, with tries used up, as on 22 December."""
    with session_scope() as db:
        for row in db.scalars(select(Event)):
            row.next_try_at, row.attempts = clock.at + timedelta(days=1), 3


@pytest.mark.parametrize("sample", [(), ("--sample", "1")])
@pytest.mark.parametrize("listed", [True, False])
def test_a_released_event_is_not_given_up_on_a_history_read_made_before(
    worker: Worker,
    ring: Ring,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    listed: bool,
    sample: tuple[str, ...],
) -> None:
    """22 December: a read made before events kept its rows ended 260 events in seconds."""
    motion(clock, hours_ago=24 * 30)
    put_off(clock)
    with session_scope() as db:
        before = (clock.at - timedelta(days=180)).isoformat()
        alerts.set_state(db, "history_request", {"read_back_to": before, "found": 1})
    _ringd(monkeypatch, "history", "--resume", *sample)
    backfill(worker)
    assert status() == "pending"
    at = clock.at - timedelta(days=30, minutes=1)
    ring.moments = [RingMoment(1, 7, "motion", at, recording=RingRecording(READY, None))]
    if not listed:
        ring.moments = []
    asyncio.run(worker._read_history())
    assert ring.since
    assert ring.since <= at
    clock.forward(hours=1)
    backfill(worker)
    assert status() == ("done" if listed else "failed")
    if not listed:
        assert "does not list" in (error() or "")


def test_resuming_keeps_a_wish_to_read_further_back(
    worker: Worker, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    motion(clock, hours_ago=24 * 30)
    _ringd(monkeypatch, "history", "--days", "90")
    _ringd(monkeypatch, "history", "--resume")
    since = worker._history_asked()
    assert since
    assert datetime.fromisoformat(since) < clock.at - timedelta(days=89)


def test_a_history_read_keeps_its_row_on_an_event_already_stored(
    worker: Worker, ring: Ring, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    motion(clock, hours_ago=24 * 30)
    _ringd(monkeypatch, "history", "--days", "90")
    at = clock.at - timedelta(days=30, minutes=1)
    ring.moments = [RingMoment(1, 7, "motion", at, recording=RingRecording(READY, None))]
    asyncio.run(worker._read_history())
    with session_scope() as db:
        row = db.scalars(select(Event.ring_row)).one()
    assert row
    assert row["recording"] == READY


def waiting_by_month(clock: Clock) -> dict[str, list[tuple[bool, int]]]:
    """By month, whether each waiting event is due, and the tries it has used."""
    found: dict[str, list[tuple[bool, int]]] = {}
    with session_scope() as db:
        for e in db.scalars(select(Event)):
            due = e.next_try_at <= clock.at
            found.setdefault(f"{e.occurred_at:%Y-%m}", []).append((due, e.attempts))
    return found


def test_a_random_sample_is_released_as_evenly_over_the_months_as_it_goes(
    worker: Worker,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = clock.at.replace(day=1, hour=12)
    months: list[str] = []
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        ring_id = 0
        for events in (10, 10, 2):
            first = (first - timedelta(days=1)).replace(day=1)
            months.append(f"{first:%Y-%m}")
            for day in range(events):
                ring_id += 1
                ev.add_event(db, camera.id, ring_id, "motion", first + timedelta(days=day))
    put_off(clock)
    clock.forward(minutes=1)

    _ringd(monkeypatch, "history", "--resume", "--sample", "8")

    newer, older, oldest = months
    said = capsys.readouterr().out
    assert "8 waiting events released" in said
    assert f"{oldest}: 2, {older}: 3, {newer}: 3" in said
    found = waiting_by_month(clock)
    assert {m: sum(due for due, _ in rows) for m, rows in found.items()} == {
        newer: 3,
        older: 3,
        oldest: 2,
    }
    # The released have all their tries again; the rest are as they were.
    assert {row for rows in found.values() for row in rows} == {(True, 0), (False, 3)}

    _ringd(monkeypatch, "history", "--resume", "--sample", "5000")
    assert "14 waiting events released" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ("--resume", "--sample", "0"),
        ("--resume", "--sample", "5001"),
        ("--days", "3", "--sample", "2"),
    ],
)
def test_a_sample_is_of_1_to_5000_events_that_are_resumed(
    monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit):
        _ringd(monkeypatch, "history", *args)


def test_history_needs_days_or_resume(monkeypatch: pytest.MonkeyPatch) -> None:
    for args in ((), ("--days", "3", "--resume")):
        with pytest.raises(SystemExit):
            _ringd(monkeypatch, "history", *args)


def test_each_stage_s_time_is_kept_on_the_clip_and_over_the_last_clips(
    worker: Worker, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    timed = clip([thing("person")])
    timed.stages_ms = {"decode": 30.0, "detect": 80.0}
    monkeypatch.setattr(Models, "clip", lambda self, *_: timed)

    class Vision:
        kind, name = "local", "vision"

        def describe(self, sheet: bytes, notes: str) -> Description:
            return Description(summary="A man.", incident="none", incident_reason="")

    motion(clock)
    minutes_pass(worker, clock, 1)
    with session_scope() as db:
        db.scalars(select(Event)).one().describe_status = "pending"
    worker._chain = lambda: [Vision()]
    assert worker._describe()
    with session_scope() as db:
        stages = db.scalars(select(Event)).one().processing["stages_ms"]
        lately = alerts.get_state(db, "timings")
        assert lately is not None
        summary = lately.value
    assert list(stages) == ["decode", "detect", "describe"]
    assert summary["stages"]["detect"] == {"median_ms": 80.0, "p90_ms": 80.0, "clips": 1}
    assert summary["stages"]["describe"]["clips"] == 1


def test_the_owners_choice_of_models_reaches_the_worker_and_each_try_is_kept(
    worker: Worker, config: Settings, clock: Clock, happen: Callable[..., Event]
) -> None:
    config.vlm_url, config.vlm_model, config.anthropic_api_key = (
        "http://llm.test/v1",
        "small",
        SecretStr("a"),
    )
    with session_scope() as db:
        happen(db, 60, clip([thing("person")])).describe_status = "pending"
        # The owner put Claude first and turned the local model off.
        describers.save(
            db,
            config,
            [
                {"name": "claude", "enabled": True, "model": ""},
                {"name": "local", "enabled": False, "model": ""},
                {"name": "openai", "enabled": True, "model": ""},
            ],
        )
    worker._chain = describers.Chain(config)
    assert [(p.kind, p.name) for p in worker._chain()] == [("claude", "claude-haiku-5-5")]

    class Away:
        kind, name = "claude", "claude-haiku-5-5"

        def describe(self, sheet: bytes, notes: str) -> Description:
            raise Unavailable("connection refused")

    class Up:
        kind, name = "local", "small"

        def describe(self, sheet: bytes, notes: str) -> Description:
            return Description(summary="A man.", incident="none", incident_reason="")

    worker._chain = lambda: [Away(), Up()]
    clock.forward(minutes=1)
    assert worker._describe()
    with session_scope() as db:
        assert db.scalars(select(Event.described_by)).one() == "small"
        kept = llm.stored(db)
        assert kept["claude"].last_error
        assert kept["claude"].last_ok_at is None
        assert kept["local"].last_ok_at
        assert kept["local"].last_error is None
        # A try kept no choice: the local model is still off.
        assert kept["local"].enabled is False
