"""Each alert reaches the house channels and the people who chose its kind. No database."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from ring_detector.config import Settings
from ring_detector.db import alerts, people, summaries
from ring_detector.db import users as users_db
from ring_detector.db.models import Camera, Event, Subject, User, Visit, Watch
from ring_detector.services import describers, notify, routing, summarize
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.routing import recipients
from ring_detector.worker import outbox

NOW = datetime.now(UTC)


def person(uid: int, *kinds: str, topic: str = "", email: str = "") -> User:
    return User(
        id=uid,
        uuid=uuid4(),
        name=f"p{uid}",
        role="viewer",
        kinds=list(kinds),
        ntfy_topic=topic,
        email=email,
    )


def config(**values: Any) -> Settings:
    given: dict[str, Any] = {
        "ntfy_url": "http://ntfy.test/house",
        "smtp_host": "mail.test",
        "email_to": "house@example.com",
    }
    return Settings(**(given | values))


def reached(found: list[routing.Recipient]) -> list[tuple[str, int | None]]:
    return [(r.channel, r.user_id) for r in found]


HOUSE = [("ntfy", None), ("email", None)]


def test_without_people_only_the_house_is_told() -> None:
    found = recipients(config(), [], {"arrival"}, None)
    assert reached(found) == HOUSE
    assert [r.key for r in found] == ["ntfy", "email"]  # as before there were people


def test_each_person_gets_the_kinds_they_chose() -> None:
    bears = person(1, "object", topic="bears")
    pay = person(2, "payment", "departure", topic="pay", email="pay@example.com")
    silent = person(3, topic="silent")
    everyone = [bears, pay, silent]
    assert reached(recipients(config(), everyone, {"object"}, None)) == [*HOUSE, ("ntfy", 1)]
    assert reached(recipients(config(), everyone, {"departure", "payment"}, None)) == [
        *HOUSE,
        ("ntfy", 2),
        ("email", 2),
    ]
    assert reached(recipients(config(), everyone, {"ding"}, None)) == HOUSE


def test_a_person_needs_an_address_the_server_can_use() -> None:
    who = [person(1, "digest", topic="mine", email="me@example.com")]
    bare = config(ntfy_url="", smtp_host="", email_to="")
    assert recipients(bare, who, {"digest"}, None) == []
    mail_only = config(ntfy_url="", email_to="")
    assert reached(recipients(mail_only, who, {"digest"}, None)) == [("email", 1)]


def test_nobody_is_told_twice() -> None:
    twice = [person(1, "digest", topic="house", email="house@example.com")]
    twice += [person(2, "digest", topic="same"), person(3, "digest", topic="same")]
    assert reached(recipients(config(), twice, {"digest"}, None)) == [*HOUSE, ("ntfy", 2)]


def test_an_alerts_channels_bind_people_too() -> None:
    who = [person(1, "object", topic="t", email="me@example.com")]
    found = recipients(config(), who, {"object"}, ["email"])
    assert reached(found) == [("email", None), ("email", 1)]


# --- What the pipeline queues ---


class Queue:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rows: list[dict[str, Any]] = []
        self.kinds: list[set[str]] = []
        self.household = [person(i, kind, topic=kind) for i, kind in enumerate(KINDS, 1)]
        monkeypatch.setattr(users_db, "everyone", lambda db: self.household)
        monkeypatch.setattr(alerts, "enqueue", lambda db, rows: self.rows.extend(rows))
        monkeypatch.setattr(people, "has_payment", lambda *a: False)
        monkeypatch.setattr(summarize, "add_visit", lambda db, visit: None)
        monkeypatch.setattr(summaries, "reopen", lambda db, at: None)
        monkeypatch.setattr(describers, "ready", lambda db, settings: [])
        monkeypatch.setattr(summarize, "digest", lambda db, settings, now, told: "A quiet day.")

    def told(self) -> set[str]:
        """The kinds that the people told had chosen."""
        ids = {r["user_id"] for r in self.rows if r["user_id"]}
        self.rows.clear()
        return {p.kinds[0] for p in self.household if p.id in ids}


KINDS = ("arrival", "departure", "payment", "ding", "incident", "object", "scene")
KINDS += ("trouble", "digest", "stay")
DB: Any = SimpleNamespace(flush=lambda: None)


def test_the_kinds_are_the_ones_a_person_can_choose() -> None:
    assert set(KINDS) == set(routing.KINDS)


@pytest.fixture
def pipeline() -> Pipeline:
    archive: Any = None
    return Pipeline(config(), archive)


def visit(*, pays: bool, tells: bool = True) -> Visit:
    subject = Subject(
        name="Cleaner",
        kind="vehicle",
        notify_departure=tells,
        pay_on_departure=pays,
        pay_amount=Decimal(80),
        pay_url="",
    )
    return Visit(
        uuid=uuid4(), subject=subject, camera=Camera(name="Porch"), arrived_at=NOW, paid_at=None
    )


@pytest.mark.parametrize(
    ("pays", "tells", "told"),
    [
        (False, True, {"departure"}),
        (True, True, {"departure", "payment"}),
        (True, False, {"payment"}),
    ],
)
def test_a_departure(
    monkeypatch: pytest.MonkeyPatch, pipeline: Pipeline, pays: bool, tells: bool, told: set[str]
) -> None:
    queue = Queue(monkeypatch)
    pipeline.depart(DB, visit(pays=pays, tells=tells), NOW + timedelta(hours=1), "manual", None)
    assert queue.told() == told


def test_a_digest_and_trouble(monkeypatch: pytest.MonkeyPatch, pipeline: Pipeline) -> None:
    from ring_detector.db import events

    queue = Queue(monkeypatch)
    monkeypatch.setattr(events, "counts_since", lambda db, since: {})
    monkeypatch.setattr(people, "visits", lambda db, **_: [])
    pipeline.digest(DB, NOW)
    assert queue.told() == {"digest"}
    pipeline.trouble(DB, "Ring is signed out", "Sign in again")
    assert queue.told() == {"trouble"}


@pytest.mark.parametrize("kind", ["object", "scene", "incident", "ding"])
def test_a_watch_is_routed_by_its_kind(
    monkeypatch: pytest.MonkeyPatch, pipeline: Pipeline, kind: str
) -> None:
    queue = Queue(monkeypatch)
    watch = Watch(uuid=uuid4(), name="w", kind=kind, label="", priority="default")
    watch.channels, watch.last_fired_at, watch.cooldown_minutes = ["ntfy", "email"], None, 0
    event = Event(uuid=uuid4(), occurred_at=NOW, alerts=[], camera=Camera(name="Porch"))
    pipeline.fire(DB, watch, event, "Title", "Body")
    assert queue.told() == {kind}


def test_the_row_of_a_person_has_its_own_key(
    monkeypatch: pytest.MonkeyPatch, pipeline: Pipeline
) -> None:
    queue = Queue(monkeypatch)
    pipeline.trouble(DB, "T", "B")
    keys = [r["dedupe_key"] for r in queue.rows]
    assert len(set(keys)) == len(keys) == 3
    mine = next(r for r in queue.rows if r["user_id"])
    assert mine["dedupe_key"].endswith(f":ntfy:{queue.household[7].uuid}")


# --- The send boundary ---


class Outbox:
    """One queued row, sent the way the worker sends it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, user: User | None) -> None:
        self.row = SimpleNamespace(
            id=1,
            channel="ntfy",
            user_id=user.id if user else None,
            title="t",
            body="b",
            priority="default",
            tags="",
            link="",
            action_label="",
            action_url="",
            event_id=None,
            status="pending",
            error=None,
            sent_at=None,
            created_at=NOW,
            buttons=[],
            uuid=uuid4(),
            replaces=None,
        )
        db = SimpleNamespace(
            get=lambda model, key: user if model is User else self.row,
        )

        @contextmanager
        def scope() -> Iterator[Any]:
            yield db

        self.urls: list[str] = []

        def put(url: str, **_: object) -> httpx.Response:
            self.urls.append(url)
            return httpx.Response(200, request=httpx.Request("PUT", url))

        monkeypatch.setattr(outbox, "session_scope", scope)
        monkeypatch.setattr(alerts, "due", lambda db, now: self.row)
        monkeypatch.setattr(httpx, "put", put)
        worker: Any = object.__new__(outbox.Outbox)
        worker._settings, worker._archive, worker._now = config(), None, lambda: NOW
        assert worker._send_one()


def test_a_persons_alert_goes_to_their_topic(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = Outbox(monkeypatch, person(1, "digest", topic="mine"))
    assert sent.urls == ["http://ntfy.test/mine"]
    assert sent.row.status == "sent"


def test_the_house_alert_goes_where_it_did(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Outbox(monkeypatch, None).urls == ["http://ntfy.test/house"]


def test_a_removed_topic_does_not_send_to_the_house(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = Outbox(monkeypatch, person(1, "digest"))
    assert (sent.urls, sent.row.status) == ([], "failed")
    assert sent.row.error


def test_a_persons_email_goes_to_them(monkeypatch: pytest.MonkeyPatch) -> None:
    mails: list[str] = []

    class Smtp:
        def __init__(self, *a: object, **k: object) -> None:
            pass

        def __enter__(self) -> Smtp:
            return self

        def __exit__(self, *a: object) -> None:
            pass

        def starttls(self, **_: object) -> None:
            pass

        def login(self, *a: object) -> None:
            pass

        def send_message(self, mail: Any) -> None:
            mails.append(mail["To"])

    monkeypatch.setattr(notify.smtplib, "SMTP", Smtp)
    settings = config(smtp_password=SecretStr("x"))
    notify.send(settings, "email", notify.Message("t", "b"), "me@example.com")
    notify.send(settings, "email", notify.Message("t", "b"))
    assert mails == ["me@example.com", "house@example.com"]
