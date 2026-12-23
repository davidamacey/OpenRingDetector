"""What waits to go out: clips and summaries to the describing model, alerts to the phone."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.db.models import Event, Notification, User
from ring_detector.db.session import session_scope
from ring_detector.services import actions, describers, notify, summarize
from ring_detector.services import describe as desc
from ring_detector.services.analysis import Analyzer
from ring_detector.services.timing import Stopwatch
from ring_detector.worker.base import Base

log = logging.getLogger(__name__)

MAX_DESCRIPTIONS = 3  # over half an hour; a model that is away costs none
DESCRIBER_REST = timedelta(seconds=60)
KEEP_SENDING = timedelta(hours=24)


class Outbox(Base):
    def __init__(self, settings: Settings, analyzer: Analyzer) -> None:
        super().__init__(settings, analyzer)
        self._chain = describers.Chain(settings)  # the owner's choices, read again each 15 s
        self._describer_back_at = self._now()
        self._describer_state: str | None = None

    async def _next_description(self) -> bool:
        # A summary is written only when no clip waits to be described.
        return await asyncio.to_thread(lambda: self._describe() or self._summarize())

    def _describe(self) -> bool:
        if self._now() < self._describer_back_at:
            return False
        chain = self._chain()
        if not chain:
            return False
        with session_scope() as db:
            event = ev.next_to_describe(db, self._now())
            if event is None:
                return False
            sheet, notes = self._pipeline.sheet(event), self._pipeline.notes(db, event)
        answer: tuple[desc.Description, str] | None = None
        watch = Stopwatch()
        asked: list[tuple[str, float, desc.DescribeError | None]] = []
        if sheet:
            try:
                with watch.stage("describe"):
                    answer = desc.describe(
                        chain, sheet, notes, lambda p, s, e: asked.append((p.kind, s, e))
                    )
            except desc.Unavailable as err:
                # Only when every provider is away: one that is away hands the clip on at once.
                describers.record(asked)
                self._describer_away(event, str(err))
                return False
            except desc.DescribeError:
                pass  # about this clip: its tries count
        describers.record(asked)
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            if answer:
                self._pipeline.described(db, row, *answer, took_ms=watch.ms["describe"])
            elif not sheet or row.attempts >= MAX_DESCRIPTIONS:
                row.describe_status = "failed"
        if answer:
            self._describer_is("ok", {"state": "ok"})
            self._save("timings", self._lately.described(watch.ms["describe"]))
        return True

    def _summarize(self) -> bool:
        """One day or visit told, once its clips are in. Without a model its facts stand."""
        if self._now() < self._describer_back_at:
            return False
        chain = self._chain()
        with session_scope() as db:
            taken, job = summarize.next_job(db, self._settings, bool(chain))
        if job is None:
            return taken
        try:
            text, by = summarize.ask(chain, job)
        except desc.Unavailable as err:
            self._rest(str(err))
            return False
        except desc.DescribeError as err:
            log.warning("No summary: %s", err)
            with session_scope() as db:
                summarize.refused(db, job)
            return False
        with session_scope() as db:
            summarize.written(db, self._settings, job, text, by, self._now())
        self._describer_is("ok", {"state": "ok"})
        return True

    def _describer_away(self, event: Event, why: str) -> None:
        """A model that is down says nothing about the clip, which waits with all its tries."""
        with session_scope() as db:
            row = db.get_one(Event, event.id)
            row.attempts, row.next_try_at = row.attempts - 1, self._now()
        self._rest(why)

    def _rest(self, why: str) -> None:
        """Nothing is asked for a minute; the System page says the model is waited for."""
        self._describer_back_at = self._now() + DESCRIBER_REST
        state = {"state": "waiting", "detail": why[:500], "since": self._now().isoformat()}
        self._describer_is("waiting", state)

    def _describer_is(self, state: str, value: dict[str, Any]) -> None:
        if self._describer_state != state:
            self._save("describer", value)
            self._describer_state = state

    async def _next_notification(self) -> bool:
        return await asyncio.to_thread(self._send_one)

    def _send_one(self) -> bool:
        with session_scope() as db:
            row = alerts.due(db, self._now())
            if row is None:
                return False
            event = db.get(Event, row.event_id) if row.event_id else None
            poster = ev.poster_path(db, event) if event else None
            user = db.get(User, row.user_id) if row.user_id else None
        to = ""
        if user:
            to = notify.address(self._settings, row.channel, user.ntfy_topic, user.email)
            if not to:  # never to the house channel instead
                self._unreachable(row.id)
                return True
        picture = None
        if poster and self._archive.path(poster).is_file():
            picture = self._archive.path(poster).read_bytes()
        message = notify.Message(
            row.title,
            row.body,
            row.priority,
            row.tags,
            row.link,
            row.action_label,
            row.action_url,
            picture,
            actions.buttons(self._settings, row.buttons, self._now()),
            str(row.replaces or row.uuid),
        )
        error = None
        try:
            notify.send(self._settings, row.channel, message, to)
        except notify.SendError as err:
            error = str(err)
            log.warning("Could not send to %s: %s", row.channel, error)
        with session_scope() as db:
            saved = db.get(type(row), row.id)
            if saved is None:  # their person was removed meanwhile
                return True
            saved.error = error
            if error is None:
                saved.status, saved.sent_at = "sent", self._now()
            elif self._now() - saved.created_at > KEEP_SENDING:
                saved.status = "failed"
        return True

    def _unreachable(self, uid: int) -> None:
        with session_scope() as db:
            row = db.get(Notification, uid)
            if row:
                row.status = "failed"
                row.error = "This person no longer has an address for this channel"
