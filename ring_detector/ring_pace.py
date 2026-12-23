"""How fast the worker asks Ring.

Ring publishes no API and no rate limit, and python-ring-doorbell documents none either; the
library itself only reacts to HTTP 429 when it asks for a token (`auth.py`). So the backfill keeps a
gap between its calls, and a refusal makes every call wait, longer each time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
from collections.abc import AsyncIterator

from ring_doorbell import RingError

log = logging.getLogger(__name__)

BACKOFF_START_S = 30.0
BACKOFF_MAX_S = 300.0  # well under the worker's claim hold and its stuck-step limit
REPEATED = 3  # errors in a row that count as a refusal
TOO_MANY = 429
NOT_FOUND = 404


def monotonic() -> float:
    return time.monotonic()


def status_of(err: BaseException) -> int | None:
    """The HTTP status behind a RingError, when there was one."""
    status = getattr(err.__cause__, "status", None)
    return status if isinstance(status, int) else None


class Pace:
    """One per Ring session. Calls for old clips keep `gap_s` from any call before them; new
    motion never waits for that gap, only for a rest after Ring refused."""

    def __init__(self, gap_s: float) -> None:
        self._gap = gap_s
        self._next_backfill = -math.inf  # the earliest a backfill call may start
        self._rest_until = -math.inf
        self._errors = 0
        self._rests = 0

    @property
    def resting_s(self) -> float:
        return max(0.0, self._rest_until - monotonic())

    async def turn(self, *, backfill: bool) -> None:
        now = monotonic()
        start = max(now, self._rest_until)
        if backfill:
            start = max(start, self._next_backfill)
        # Booked before waiting, so that two backfill calls cannot take the same moment.
        self._next_backfill = max(self._next_backfill, start + self._gap)
        if start > now:
            await asyncio.sleep(start - now)

    def answered(self) -> None:
        self._errors = self._rests = 0

    def refused(self, status: int | None, why: str) -> None:
        if status == NOT_FOUND:  # an answer about one clip, not about us
            self.answered()
            return
        self._errors += 1
        if status != TOO_MANY and self._errors < REPEATED:
            return
        rest = min(BACKOFF_START_S * 2**self._rests, BACKOFF_MAX_S)
        self._rests += 1
        self._rest_until = monotonic() + rest
        log.warning("Ring refused (%s); every call to Ring waits %.0f s", why, rest)

    @contextlib.asynccontextmanager
    async def call(self, *, backfill: bool = False) -> AsyncIterator[None]:
        await self.turn(backfill=backfill)
        try:
            yield
        except RingError as err:
            self.refused(status_of(err), str(err) or type(err).__name__)
            raise
        self.answered()
