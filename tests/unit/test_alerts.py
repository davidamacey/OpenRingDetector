"""What an alert says, how it is replaced, and the health checks, with the database replaced."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ring_detector.api.app import create_app
from ring_detector.config import Settings, get_settings
from ring_detector.db import actions as db_actions
from ring_detector.db import alerts, people, summaries, users
from ring_detector.db import events as ev
from ring_detector.db.models import Camera, Event, Notification, User, Watch
from ring_detector.services import actions, health, notify, wording
from ring_detector.services import pipeline as module
from ring_detector.services.describe import Description
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.storage import Archive

NOW = datetime(2026, 1, 10, 18, 0, tzinfo=UTC)
DB: Any = None  # every query is replaced


def settings(**values: Any) -> Settings:
    given: dict[str, Any] = {
        "public_url": "https://ring.example",
        "api_token": SecretStr("sesame"),
        "ntfy_url": "http://ntfy.test/ring",
        "timezone": "UTC",
        **values,
    }
    return Settings(_env_file=None, **given)


class Store:
    """Stands in for the tables the pipeline reads and writes."""

    def __init__(self) -> None:
        self.state: dict[str, dict[str, Any]] = {}
        self.sent: dict[str, dict[str, Any]] = {}  # by dedupe key
        self.rows: list[Notification] = []
        self.watches: list[Watch] = []
        self.cameras: list[Camera] = []
        self.people: list[User] = []
        self.newest: datetime | None = None
        self.now = NOW

    def enqueue(self, _: object, rows: list[dict[str, Any]]) -> None:
        for row in rows:
            self.sent.setdefault(row["dedupe_key"], row)

    def titles(self) -> list[str]:
        return [r["title"] for r in self.sent.values()]


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    store = Store()

    def get_state(_: object, key: str) -> Any:
        return SimpleNamespace(value=store.state[key]) if key in store.state else None

    monkeypatch.setattr(alerts, "get_state", get_state)
    monkeypatch.setattr(alerts, "set_state", lambda _, k, v: store.state.update({k: v}))
    monkeypatch.setattr(alerts, "enqueue", store.enqueue)
    monkeypatch.setattr(alerts, "watches", lambda _, **__: store.watches)
    monkeypatch.setattr(
        alerts, "by_keys", lambda _, keys, __: [r for r in store.rows if r.dedupe_key in keys]
    )
    monkeypatch.setattr(people, "visits_begun_in", lambda *_: [])
    monkeypatch.setattr(summaries, "reopen", lambda *_: None)
    monkeypatch.setattr(users, "everyone", lambda _: store.people)
    monkeypatch.setattr(ev, "cameras", lambda _: store.cameras)
    monkeypatch.setattr(ev, "newest_from_ring", lambda _: store.newest)
    monkeypatch.setattr(ev, "subject_names", lambda *_: {})
    monkeypatch.setattr(module, "now", lambda: store.now)
    return store


def pipeline(config: Settings | None = None) -> Pipeline:
    config = config or settings()
    return Pipeline(config, Archive(config))


def clip_event(**values: Any) -> Event:
    return Event(
        id=1,
        uuid=uuid4(),
        camera=Camera(name="Side"),
        occurred_at=NOW - timedelta(minutes=1),
        labels={"bear": 1},
        alerts=[],
        category="wildlife",
        **values,
    )


def bear_watch(**values: Any) -> Watch:
    given: dict[str, Any] = {
        "uuid": uuid4(),
        "name": "Bear",
        "kind": "object",
        "label": "bear",
        "priority": "urgent",
        "channels": ["ntfy"],
        "cooldown_minutes": 30,
        **values,
    }
    return Watch(**given)


# --- Wording ---


@pytest.mark.parametrize(
    ("labels", "said"),
    [
        ({}, ""),
        ({"bear": 1}, "A bear"),
        ({"car": 1, "person": 2}, "2 people and a car"),
        ({"car": 2, "bear": 1, "person": 1}, "A bear, a person and 2 cars"),
        ({"bus": 2, "deer": 3}, "3 deer and 2 buses"),
    ],
)
def test_what_was_seen_in_plain_words(labels: dict[str, int], said: str) -> None:
    assert wording.seen(labels) == said


def test_the_title_says_what_and_where_and_the_body_what_was_seen(store: Store) -> None:
    watch, event = bear_watch(), clip_event()
    pipeline().fire(DB, watch, event, watch.name, pipeline().what(event))
    (row,) = store.sent.values()
    assert (row["title"], row["body"]) == ("Bear at Side", "A bear, 5:59 PM")
    assert row["buttons"] == [f"snooze:{watch.uuid}"]
    assert row["link"] == f"https://ring.example/events/{event.uuid}"


def test_a_snoozed_alert_is_recorded_and_not_sent(store: Store) -> None:
    watch = bear_watch(snoozed_until=NOW + timedelta(minutes=10))
    event = clip_event()
    assert pipeline().fire(DB, watch, event, watch.name, "A bear")
    assert not store.sent
    assert event.alerts == ["Bear"]


def test_a_likely_accident_is_told_through_a_snooze(store: Store) -> None:
    watch = bear_watch(snoozed_until=NOW + timedelta(minutes=10))
    pipeline().fire(DB, watch, clip_event(), "Accident or damage", "A fall.", always=True)
    (row,) = store.sent.values()
    assert row["buttons"] == []


def test_a_snooze_ends(store: Store) -> None:
    watch = bear_watch(snoozed_until=NOW - timedelta(seconds=1))
    pipeline().fire(DB, watch, clip_event(), watch.name, "A bear")
    assert store.titles() == ["Bear at Side"]


# --- The description replaces the alert ---


def alerted(store: Store, event: Event, **values: Any) -> Notification:
    watch = bear_watch()
    store.watches, event.alerts = [watch], ["Bear"]
    row = Notification(
        uuid=uuid4(),
        channel="ntfy",
        title="Bear at Side",
        body="A bear, 5:59 PM",
        tags="bear",
        priority="urgent",
        link="https://ring.example/events/x",
        action_label="",
        action_url="",
        buttons=[f"snooze:{watch.uuid}"],
        event_id=event.id,
        dedupe_key=f"event:{event.uuid}:watch:{watch.uuid}:ntfy",
        **values,
    )
    store.rows = [row]
    return row


def describe(event: Event) -> None:
    said = Description(summary="A bear walks to the bins.", incident="none", incident_reason="")
    pipeline().described(DB, event, said, "test")


def test_a_sent_alert_is_replaced_by_the_description(store: Store) -> None:
    event = clip_event()
    first = alerted(store, event, status="sent", attempts=1)
    describe(event)
    (row,) = store.sent.values()
    assert row["replaces"] == first.uuid
    assert row["dedupe_key"] == first.dedupe_key + ":described"
    assert (row["title"], row["body"]) == ("Bear at Side", "A bear walks to the bins.")
    assert (row["priority"], row["link"], row["buttons"]) == ("low", first.link, first.buttons)


def test_a_persons_copy_is_replaced_on_their_own_topic(store: Store) -> None:
    event = clip_event()
    house = alerted(store, event, status="sent", attempts=1)
    bears = User(id=7, uuid=uuid4(), name="Ann", kinds=["object"], ntfy_topic="ann", email="")
    store.people = [bears]
    theirs = Notification(
        **{c: getattr(house, c) for c in ("channel", "title", "body", "tags", "priority", "link")},
        uuid=uuid4(),
        action_label="",
        action_url="",
        buttons=house.buttons,
        event_id=event.id,
        user_id=bears.id,
        dedupe_key=f"{house.dedupe_key}:{bears.uuid}",
        status="sent",
        attempts=1,
    )
    store.rows.append(theirs)
    describe(event)
    replaced = {row["replaces"]: row for row in store.sent.values()}
    assert set(replaced) == {house.uuid, theirs.uuid}
    assert replaced[theirs.uuid]["user_id"] == bears.id
    assert replaced[theirs.uuid]["dedupe_key"] == f"{theirs.dedupe_key}:described"
    assert replaced[house.uuid]["user_id"] is None


def test_an_alert_not_yet_sent_gets_the_description_itself(store: Store) -> None:
    event = clip_event()
    first = alerted(store, event, status="pending", attempts=0)
    describe(event)
    assert first.body == "A bear walks to the bins."
    assert not store.sent


def test_an_alert_being_sent_is_changed_and_replaced(store: Store) -> None:
    event = clip_event()
    first = alerted(store, event, status="pending", attempts=1)
    describe(event)
    assert first.body == "A bear walks to the bins."
    assert len(store.sent) == 1


# --- ntfy ---


class Put:
    def __init__(self) -> None:
        self.headers: dict[str, str] = {}

    def __call__(self, url: str, content: bytes, headers: dict[str, str], timeout: float) -> Any:
        self.headers = headers
        return httpx.Response(200, request=httpx.Request("PUT", url))


@pytest.fixture
def put(monkeypatch: pytest.MonkeyPatch) -> Put:
    put = Put()
    monkeypatch.setattr(httpx, "put", put)
    return put


def test_buttons_are_http_actions_and_the_clip_opens(put: Put) -> None:
    button = notify.Button("Snooze 1 h", "https://ring.example/api/actions", "v1.abc")
    message = notify.Message(
        "Bear at Side",
        "A bear",
        link="https://ring.example/events/x",
        buttons=(button,),
        sequence="1f0c",
    )
    notify.send(settings(), "ntfy", message)
    assert put.headers["X-Sequence-ID"] == "1f0c"
    assert put.headers["Click"] == "https://ring.example/events/x"
    assert put.headers["Actions"] == (
        "view, Open clip, https://ring.example/events/x; "
        "http, Snooze 1 h, https://ring.example/api/actions, body=v1.abc, clear=true"
    )


def test_three_actions_at_most_and_the_tap_still_opens(put: Put) -> None:
    buttons = tuple(notify.Button(n, "https://ring.example/api/actions", n) for n in "ab")
    message = notify.Message(
        "t",
        "b",
        link="https://ring.example/visits",
        action_label="Pay",
        action_url="https://p.test",
        buttons=buttons,
    )
    notify.send(settings(), "ntfy", message)
    assert put.headers["Click"] == "https://ring.example/visits"
    assert [a.split(", ")[1] for a in put.headers["Actions"].split("; ")] == ["Pay", "a", "b"]


def test_an_update_is_sent_quietly(put: Put) -> None:
    notify.send(settings(), "ntfy", notify.Message("t", "b", priority="low"))
    assert put.headers["Priority"] == "2"


# --- Signed links ---


def test_a_token_says_what_it_allows_until_it_expires() -> None:
    target = uuid4()
    token = actions.sign(settings(), "paid", target, NOW)
    claim = actions.read(settings(), token, NOW + timedelta(days=6))
    assert (claim.kind, claim.target) == ("paid", target)
    with pytest.raises(actions.Refused, match="expired"):
        actions.read(settings(), token, NOW + timedelta(days=8))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda t: t.replace(".paid.", ".snooze."),
        lambda t: t[:-1] + ("0" if t[-1] != "0" else "1"),
        lambda t: "",
        lambda t: "v1.paid.x.y.z.é",
    ],
)
def test_a_changed_token_is_refused(spoil: Callable[[str], str]) -> None:
    token = actions.sign(settings(), "paid", uuid4(), NOW)
    with pytest.raises(actions.Refused):
        actions.read(settings(), spoil(token), NOW)


def test_another_api_token_does_not_sign() -> None:
    token = actions.sign(settings(), "paid", uuid4(), NOW)
    with pytest.raises(actions.Refused):
        actions.read(settings(api_token=SecretStr("other")), token, NOW)


def test_buttons_are_offered_only_with_a_token_and_https() -> None:
    listed = [f"paid:{uuid4()}"]
    (button,) = actions.buttons(settings(), listed, NOW)
    assert (button.label, button.url) == ("Mark paid", "https://ring.example/api/actions")
    assert actions.read(settings(), button.body, NOW).kind == "paid"
    assert actions.buttons(settings(api_token=None), listed, NOW) == ()
    assert actions.buttons(settings(public_url="http://box:9554"), listed, NOW) == ()


@pytest.fixture
def web() -> TestClient:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings()
    return TestClient(app, base_url="http://ring.test")


def test_the_action_route_needs_no_sign_in_but_a_good_token(web: TestClient) -> None:
    other = {"Origin": "https://ntfy.example", "Sec-Fetch-Site": "cross-site"}
    refused = web.post("/api/actions", content="v1.paid.nonsense", headers=other)
    assert refused.status_code == 403
    assert "button" in refused.json()["detail"]


def test_a_used_token_is_refused(web: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db_actions, "use", lambda *_: False)
    token = actions.sign(settings(), "paid", uuid4(), datetime.now(UTC))
    assert web.post("/api/actions", content=token).status_code == 409


# --- Health ---


def look(store: Store, config: Settings | None = None, *, read: bool = True) -> None:
    config = config or settings()
    health.look_around(DB, pipeline(config), config, store.now, ring_is_read=read)


def test_silence_is_told_once_and_again_after_it_ended(store: Store) -> None:
    store.newest = NOW - timedelta(days=6)
    look(store)
    assert not store.sent
    store.now = NOW + timedelta(days=2)
    look(store)
    look(store)
    assert store.titles() == ["No events for 7 days"]
    store.newest = store.now  # motion again
    look(store)
    store.now += timedelta(days=8)
    look(store)
    assert len(store.sent) == 2


def test_silence_is_not_told_while_ring_is_not_read(store: Store) -> None:
    store.newest = NOW - timedelta(days=30)
    look(store, read=False)
    look(store, settings(quiet_alert_days=0))
    assert not store.sent


def test_a_low_battery_is_told_once_until_charged(store: Store) -> None:
    camera = Camera(uuid=uuid4(), ring_id=1, name="Side", battery=20)
    store.cameras = [camera]
    for level in (20, 25, 15):  # hovering at the limit says nothing again
        camera.battery = level
        look(store)
    assert store.titles() == ["Low battery at Side"]
    store.now += timedelta(days=30)
    for level in (100, 10):
        camera.battery = level
        look(store)
    assert len(store.sent) == 2


def test_a_wired_camera_has_no_battery_to_tell_of(store: Store) -> None:
    store.cameras = [Camera(uuid=uuid4(), ring_id=1, name="Door", battery=None)]
    look(store)
    assert not store.sent


def test_failing_downloads_are_told_after_three_clips(store: Store) -> None:
    first = uuid4()
    for event in (first, first, first, uuid4()):
        health.clip_failed(DB, pipeline(), event)
    assert not store.sent
    for _ in range(3):
        health.clip_failed(DB, pipeline(), uuid4())
    assert store.titles() == ["Clips are not downloading"]
    health.clip_fetched(DB, pipeline())
    store.now += timedelta(hours=1)
    for _ in range(3):
        health.clip_failed(DB, pipeline(), uuid4())
    assert len(store.sent) == 2


@pytest.mark.parametrize("key", [None, "", "   "])
def test_no_button_is_signed_or_accepted_without_a_sign_in_token(key: str | None) -> None:
    keyless = settings(api_token=None if key is None else SecretStr(key))
    with pytest.raises(actions.Refused):
        actions.sign(keyless, "paid", uuid4(), NOW)
    forged = actions.sign(settings(), "paid", uuid4(), NOW)
    with pytest.raises(actions.Refused):
        actions.read(keyless, forged, NOW)
