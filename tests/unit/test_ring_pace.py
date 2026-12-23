"""The pace of the calls to Ring, on a clock that only moves when someone waits."""

from __future__ import annotations

import asyncio
import contextlib

import pytest
from ring_doorbell import RingError

from ring_detector import ring_pace
from ring_detector.ring_pace import BACKOFF_START_S, Pace

GAP = 3.0


class Clock:
    def __init__(self) -> None:
        self.at = 1000.0
        self.waited: list[float] = []

    def __call__(self) -> float:
        return self.at

    async def sleep(self, seconds: float) -> None:
        self.waited.append(seconds)
        self.at += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(ring_pace, "monotonic", clock)
    monkeypatch.setattr(ring_pace.asyncio, "sleep", clock.sleep)
    return clock


class Cause(Exception):
    """As aiohttp's response error, which the library's RingError is raised from."""

    def __init__(self, status: int) -> None:
        self.status = status


def refusal(status: int | None) -> RingError:
    err = RingError(f"HTTP error with status code {status}")
    if status:
        err.__cause__ = Cause(status)
    return err


async def ask(pace: Pace, *, backfill: bool = False, trouble: RingError | None = None) -> None:
    with pytest.raises(RingError) if trouble else contextlib.nullcontext():
        async with pace.call(backfill=backfill):
            if trouble:
                raise trouble


def test_old_clips_keep_a_gap_between_calls(clock: Clock) -> None:
    pace = Pace(GAP)

    async def go() -> None:
        for _ in range(4):
            await ask(pace, backfill=True)

    asyncio.run(go())
    assert clock.waited == [GAP, GAP, GAP]


def test_new_motion_does_not_wait_for_the_gap(clock: Clock) -> None:
    pace = Pace(GAP)

    async def go() -> None:
        await ask(pace, backfill=True)
        clock.at += GAP - 1
        await ask(pace)
        await ask(pace)
        assert clock.waited == []
        await ask(pace, backfill=True)  # the gap counts from new motion's call too

    asyncio.run(go())
    assert clock.waited == [GAP]


def test_two_backfill_calls_at_once_do_not_share_a_moment(clock: Clock) -> None:
    pace = Pace(GAP)
    started: list[float] = []

    async def one() -> None:
        async with pace.call(backfill=True):
            started.append(clock.at)

    async def go() -> None:
        await asyncio.gather(*(one() for _ in range(3)))

    asyncio.run(go())
    assert sorted(started) == [1000.0, 1000.0 + GAP, 1000.0 + 2 * GAP]


def test_a_429_makes_every_call_wait_longer_each_time(clock: Clock) -> None:
    pace = Pace(GAP)

    async def go() -> None:
        await ask(pace, trouble=refusal(429))
        await ask(pace, trouble=refusal(429))
        await ask(pace)  # new motion too
        await ask(pace)

    asyncio.run(go())
    assert clock.waited == [BACKOFF_START_S, 2 * BACKOFF_START_S]


def test_repeated_errors_back_off_and_a_missing_clip_does_not(clock: Clock) -> None:
    pace = Pace(GAP)

    async def go() -> None:
        for _ in range(5):
            await ask(pace, trouble=refusal(404))
        await ask(pace, trouble=refusal(503))
        await ask(pace, trouble=refusal(None))
        await ask(pace)
        assert clock.waited == []
        for _ in range(3):
            await ask(pace, trouble=refusal(503))
        await ask(pace)

    asyncio.run(go())
    assert clock.waited == [BACKOFF_START_S]
