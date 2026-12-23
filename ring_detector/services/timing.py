"""How long each step of the analysis takes: for one clip, and over the last clips."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import numpy as np

# The timed stages, in the order a clip goes through them, with what the owner reads.
STAGES = {
    "decode": "Frames",
    "detect": "Objects",
    "embed": "Picture vectors",
    "faces": "Faces",
    "plates": "Plates",
    "match": "Known vehicles and people",
    "describe": "Description",
}
WINDOW = 100  # clips the summary covers


class Stopwatch:
    """Adds up the time spent in each stage, in milliseconds."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            took = (time.perf_counter() - start) * 1000
            self.ms[name] = self.ms.get(name, 0.0) + took


def rounded(ms: Mapping[str, float]) -> dict[str, float]:
    return {name: round(value, 1) for name, value in ms.items()}


class Lately:
    """The times of the last `WINDOW` clips per stage, and how often a plate was read.

    Kept by the worker, which saves `summary()` as its "timings" state. The analysis and the
    descriptions run in different threads, hence the lock.
    """

    def __init__(self, window: int = WINDOW) -> None:
        self._window = window
        self._lock = threading.Lock()
        self._ms: dict[str, deque[float]] = {}
        self._plates: deque[tuple[int, int]] = deque(maxlen=window)

    def clip(self, ms: Mapping[str, float], plates_tried: int, plates_read: int) -> dict[str, Any]:
        """Adds one analysed clip and answers the new summary."""
        with self._lock:
            self._add(ms)
            self._plates.append((plates_tried, plates_read))
        return self.summary()

    def described(self, ms: float) -> dict[str, Any]:
        with self._lock:
            self._add({"describe": ms})
        return self.summary()

    def _add(self, ms: Mapping[str, float]) -> None:
        for name, value in ms.items():
            self._ms.setdefault(name, deque(maxlen=self._window)).append(value)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            stages = {
                name: {
                    "median_ms": round(float(np.median(values)), 1),
                    "p90_ms": round(float(np.percentile(values, 90)), 1),
                    "clips": len(values),
                }
                for name, values in self._ms.items()
                if values
            }
            plates = {
                "clips": len(self._plates),
                "tried": sum(t for t, _ in self._plates),
                "read": sum(r for _, r in self._plates),
            }
        return {"window": self._window, "stages": stages, "plates": plates}
