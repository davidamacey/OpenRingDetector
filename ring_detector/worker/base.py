"""What the parts of the worker share."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime
from typing import Any

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db.session import session_scope
from ring_detector.ring_client import RingAccount
from ring_detector.services.analysis import Analyzer
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.storage import Archive
from ring_detector.services.timing import Lately


class Base:
    def __init__(self, settings: Settings, analyzer: Analyzer) -> None:
        self._settings = settings
        self._archive = Archive(settings)
        self._pipeline = Pipeline(settings, self._archive)
        self._account = RingAccount(settings)
        self._analyzer = analyzer
        self._models = threading.Lock()  # one analysis at a time
        self._stop = asyncio.Event()
        self._new_event = asyncio.Event()
        self._room = asyncio.Event()  # an old clip was analysed, or the history read
        self._connected = asyncio.Event()
        self._busy: dict[str, float] = {}  # when each running step began, on the loop's clock
        self._lately = Lately()  # each stage's time over the last clips, saved as "timings"

    def _now(self) -> datetime:
        raise NotImplementedError  # the worker gives the parts its clock

    def _save(self, key: str, value: dict[str, Any]) -> None:
        with session_scope() as db:
            alerts.set_state(db, key, value)

    def _history_asked(self) -> str | None:
        """How far back the owner asked to read (`ringd history`), not read yet."""
        with session_scope() as db:
            asked = alerts.get_state(db, "history_request")
            return asked.value.get("since") if asked else None
