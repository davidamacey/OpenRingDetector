from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import event as sa_event
from sqlalchemy.orm import Session

from ring_detector.api.app import create_app
from ring_detector.api.deps import get_text_encoder, text_encoder
from ring_detector.config import Settings, get_settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.db.models import Detection, Event, Frame, Subject, Visit, Watch
from ring_detector.db.session import get_engine, session_scope
from ring_detector.services.storage import Archive

from .conftest import clip, direction, thing, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]
NOON = datetime(2026, 3, 10, 16, tzinfo=UTC)  # noon at the house


def record(
    db: Session,
    at: datetime,
    *shown: Subject,
    camera: str = "Porch",
    category: str = "vehicle",
    status: str = "done",
    **values: object,
) -> Event:
    """A stored clip with a picture, showing these subjects."""
    ring_id = {"Porch": 1, "Side": 2}[camera]
    event = Event(
        camera=ev.upsert_camera(db, ring_id, camera),
        kind="motion",
        occurred_at=at,
        category=category,
        status=status,
        **values,
    )
    db.add(event)
    db.flush()
    frame = Frame(
        event_id=event.id,
        t_s=0,
        path=f"frames/{event.uuid}.jpg",
        width=640,
        height=360,
        embedding=direction("frame"),
    )
    db.add(frame)
    db.flush()
    event.poster_frame_id = frame.id
    for subject in shown:
        db.add(
            Detection(
                event_id=event.id,
                frame_id=frame.id,
                label="car",
                score=0.9,
                x=0.1,
                y=0.1,
                w=0.4,
                h=0.4,
                subject_id=subject.id,
            )
        )
    db.flush()
    return event


def known(db: Session, name: str, **values: object) -> Subject:
    subject = Subject(name=name, kind="vehicle", **values)
    db.add(subject)
    db.flush()
    return subject


def stay(
    db: Session,
    subject: Subject,
    arrived: datetime,
    minutes: int | None = 60,
    camera: str = "Porch",
    **values: object,
) -> Visit:
    """A visit; `minutes` None is one still going on."""
    departed = None if minutes is None else arrived + timedelta(minutes=minutes)
    visit = Visit(
        subject=subject,
        camera=ev.upsert_camera(db, {"Porch": 1, "Side": 2}[camera], camera),
        arrived_at=arrived,
        last_seen_at=departed or arrived,
        departed_at=departed,
        **values,
    )
    db.add(visit)
    db.flush()
    return visit


def test_paging_shows_every_event_once(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        made = [str(happen(db, i // 2, clip([]))  .uuid) for i in range(7)]  # fmt: skip
    seen: list[str] = []
    cursor = None
    while True:
        params = {"limit": 3} | ({"cursor": cursor} if cursor else {})
        page = client.get("/api/events", params=params).json()
        seen += [e["uuid"] for e in page["items"]]
        cursor = page["next"]
        if not cursor:
            break
    assert seen == made[::-1]


def test_the_timeline_needs_no_model(client: TestClient, config: Settings) -> None:
    client.app.dependency_overrides.pop(text_encoder)  # type: ignore[attr-defined]
    config.models_dir = config.archive_dir / "empty"
    get_text_encoder.cache_clear()
    with patch("ring_detector.api.deps.get_settings", lambda: config):
        assert client.get("/api/events").status_code == 200


def test_a_huge_body_is_refused_before_it_is_read(client: TestClient) -> None:
    big = b'{"token": "' + b"x" * 2_000_000 + b'"}'
    assert client.post("/api/session", content=big).status_code == 413
    assert client.post("/api/session", content=iter([big])).status_code == 413


def test_filters(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        her = Subject(name="Alfa", kind="vehicle")
        db.add(her)
        db.flush()
        bear = str(happen(db, 0, clip([thing("bear")])).uuid)
        event = happen(db, 5, clip([vehicle(subject=her.id)], scene="a photo of ladder"))
        car = str(event.uuid)
        subject = str(her.uuid)

    def ids(**params: str) -> list[str]:
        response = client.get("/api/events", params=params)
        assert response.status_code == 200, response.text
        return [e["uuid"] for e in response.json()["items"]]

    assert ids(category="wildlife") == [bear]
    assert ids(subject=subject) == [car]
    assert ids(q="porch") == []
    assert ids(q="ladder") == [car]
    assert ids(q="ladder", category="wildlife") == []
    assert ids(q="ladder", subject=subject) == [car]
    assert client.get("/api/events", params={"from": "2026-01-01T00:00:00"}).status_code == 422
    assert client.get("/api/events", params={"category": "nonsense"}).status_code == 422
    detail = client.get(f"/api/events/{car}").json()
    assert detail["subjects"] == ["Alfa"]
    assert detail["url"] == f"http://ring.test/events/{car}"
    assert detail["frames"][0]["detections"][0]["teachable"] == "vehicle"
    assert client.get("/api/overview").json()["here_now"][0]["subject"] == "Alfa"


def test_media(client: TestClient, happen: Happen, archive: Archive) -> None:
    with session_scope() as db:
        event = happen(db, 0, clip([thing("person")]))
        event.clip_path = "clips/a.mp4"
        archive.write("clips/a.mp4", b"0123456789")
        uuid = event.uuid
    poster = client.get(f"/api/events/{uuid}/poster", params={"w": 200})
    assert poster.headers["content-type"] == "image/jpeg"
    part = client.get(f"/api/events/{uuid}/clip", headers={"Range": "bytes=2-4"})
    assert (part.status_code, part.content) == (206, b"234")
    frame = client.get(f"/api/events/{uuid}").json()["frames"][0]
    assert client.get(f"/api/frames/{frame['uuid']}").status_code == 200
    crop = frame["detections"][0]["uuid"]
    assert client.get(f"/api/detections/{crop}/crop").content[:2] == b"\xff\xd8"
    assert client.get(f"/api/detections/{crop}/similar").json() == []


def test_a_path_outside_the_archive_is_never_served(
    client: TestClient, happen: Happen, tmp_path: Path
) -> None:
    (tmp_path.parent / "token.cache").write_text("secret")
    with session_scope() as db:
        event = happen(db, 0, clip([]))
        event.clip_path = "../token.cache"
        uuid = event.uuid
    with pytest.raises(Exception, match=r"token\.cache"):
        client.get(f"/api/events/{uuid}/clip")


def test_a_failed_event_can_be_tried_again(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        event = happen(db, 0, clip([]))
        uuid = event.uuid
        assert client.post(f"/api/events/{uuid}/retry").status_code == 404  # not committed yet
    assert client.post(f"/api/events/{uuid}/retry").status_code == 409
    with session_scope() as db:
        db.query(Event).one().status = "failed"
    assert client.post(f"/api/events/{uuid}/retry").json()["status"] == "pending"


def test_subject_life(client: TestClient) -> None:
    new = {"name": " Alfa ", "pay_on_departure": True, "pay_amount": "150.00"}
    made = client.post("/api/subjects", json=new)
    assert (made.status_code, made.json()["name"]) == (201, "Alfa")
    assert client.post("/api/subjects", json=new).status_code == 409
    assert client.post("/api/subjects", json={"name": "P", "kind": "person"}).status_code == 409
    bad = new | {"name": "B", "pay_url": "javascript:alert(1)"}
    assert client.post("/api/subjects", json=bad).status_code == 422
    url = f"/api/subjects/{made.json()['uuid']}"
    assert client.put(url, json=new | {"plate": "ABC1234"}).json()["plate"] == "ABC1234"
    assert client.delete(url).status_code == 204
    assert client.get("/api/subjects").json() == []


def test_paying(client: TestClient, happen: Happen, config: Settings) -> None:
    with session_scope() as db:
        her = Subject(name="Alfa", kind="vehicle", pay_on_departure=True, pay_amount=100)
        db.add(her)
        db.flush()
        happen(db, 0, clip([vehicle(subject=her.id)]))
    [visit] = client.get("/api/visits").json()["items"]
    assert visit["departed_at"] is None
    ended = client.patch(f"/api/visits/{visit['uuid']}", json={"departed": True}).json()
    assert (ended["departure_reason"], ended["amount"]) == ("manual", "100.00")
    her_page = client.get(f"/api/subjects/{visit['subject_uuid']}").json()
    month = datetime.now(config.tz).strftime("%Y-%m")
    began = datetime.fromisoformat(visit["arrived_at"]).astimezone(config.tz).strftime("%Y-%m")
    assert her_page["visits_this_month"] == (1 if began == month else 0)
    assert (her_page["unpaid_visits"], her_page["unpaid_total"]) == (1, "100.00")
    assert len(client.get("/api/overview").json()["to_pay"]) == 1
    client.patch(f"/api/visits/{visit['uuid']}", json={"paid": True})
    assert client.get("/api/visits", params={"unpaid": True}).json()["items"] == []
    assert client.delete(f"/api/visits/{visit['uuid']}").status_code == 204
    with session_scope() as db:
        assert db.query(Visit).count() == 0


def test_a_past_visit_is_shown_and_owed_only_once_marked_paid(
    client: TestClient, happen: Happen
) -> None:
    with session_scope() as db:
        her = Subject(name="Alfa", kind="vehicle", pay_on_departure=True, pay_amount=100)
        db.add(her)
        db.flush()
        happen(db, 0, clip([vehicle(subject=her.id)]), days_ago=400)
    [visit] = client.get("/api/visits").json()["items"]
    assert (visit["from_history"], visit["pay_per_visit"], visit["payment_due"]) == (
        True,
        True,
        False,
    )
    assert client.get("/api/visits", params={"unpaid": True}).json()["items"] == []
    url = f"/api/visits/{visit['uuid']}"
    paid = client.patch(url, json={"paid": True}).json()
    assert (paid["payment_due"], paid["amount"]) == (True, "100.00")
    assert paid["paid_at"]
    undone = client.patch(url, json={"paid": False}).json()
    assert (undone["payment_due"], undone["paid_at"]) == (False, None)
    assert client.get("/api/overview").json()["to_pay"] == []


def test_a_clip_tells_the_visit_it_belongs_to(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        her = Subject(name="Alfa", kind="vehicle")
        db.add(her)
        db.flush()
        arrival = happen(db, 0, clip([vehicle(subject=her.id)]))
        url, at = f"/api/subjects/{her.uuid}/visit", arrival.occurred_at
    visit = client.get(url, params={"at": at.isoformat()}).json()
    assert visit["arrival_event"] == str(arrival.uuid)
    before = (at - timedelta(minutes=1)).isoformat()
    assert client.get(url, params={"at": before}).json() is None
    client.patch(f"/api/visits/{visit['uuid']}", json={"departed": True})
    later = (datetime.now(UTC) + timedelta(minutes=1)).isoformat()
    assert client.get(url, params={"at": later}).json() is None
    assert client.get(f"/api/subjects/{uuid4()}/visit", params={"at": later}).status_code == 404


def test_watches(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        happen(db, 0, clip([], scene="a photo of a ladder"))
    tried = client.post(
        "/api/watches/try", json={"kind": "scene", "prompt": "a photo of a ladder"}
    ).json()
    assert tried[0]["score"] > 0.9
    new = {"name": "Ladder", "kind": "scene", "prompt": "a photo of a ladder"}
    made = client.post("/api/watches", json=new)
    assert made.status_code == 201
    assert client.post("/api/watches", json=new).status_code == 409
    assert client.post("/api/watches", json={"name": "X", "kind": "scene"}).status_code == 422
    url = f"/api/watches/{made.json()['uuid']}"
    assert client.put(url, json=new | {"enabled": False}).json()["enabled"] is False
    assert client.delete(url).status_code == 204


def test_tokens(client: TestClient, config: Settings) -> None:
    config.api_token, config.read_token = SecretStr("full"), SecretStr("read")
    body = {"name": "Alfa"}

    def get(token: str | None) -> int:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return client.get("/api/overview", headers=headers).status_code

    def post(token: str) -> int:
        headers = {"Authorization": f"Bearer {token}"}
        return client.post("/api/subjects", json=body, headers=headers).status_code

    assert [get(None), get("wrong"), get("read"), get("full")] == [401, 401, 200, 200]
    assert [post("read"), post("full")] == [403, 201]
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/session").json() == {
        "required": True,
        "signed_in": False,
        "role": None,
        "name": "",
    }
    assert client.post("/api/session", json={"token": "read"}).status_code == 401
    assert client.post("/api/session", json={"token": "full"}).status_code == 200
    assert get(None) == 200
    client.delete("/api/session")
    assert get(None) == 401


def test_another_website_cannot_change_anything(client: TestClient) -> None:
    evil = {"Sec-Fetch-Site": "cross-site"}
    assert client.post("/api/subjects", json={"name": "A"}, headers=evil).status_code == 403
    # Over plain HTTP a browser leaves Sec-Fetch-Site out, but sends Origin with every POST.
    for origin in ("http://evil.example", "null", "http://ring.test.evil.example"):
        refused = client.post("/api/notifications/test", headers={"Origin": origin})
        assert refused.status_code == 403, origin
    for headers in ({"Origin": "http://ring.test"}, {"Origin": "http://ring.test:9554"}, {}):
        assert client.post("/api/notifications/test", headers=headers).status_code == 200, headers
    assert client.get("/api/overview", headers={"Origin": "http://evil.example"}).status_code == 200


def test_only_this_house_s_names_are_answered(client: TestClient) -> None:
    """A DNS rebinding page reaches the API under its own name, which is refused."""
    for host in ("evil.example", "192.0.2.7:9553"):
        assert client.get("/api/health", headers={"Host": host}).status_code == 400, host
    # PUBLIC_URL, this machine, the web container's proxy and Open WebUI's Docker alias.
    for host in (
        "ring.test",
        "localhost:9553",
        "127.0.0.1:8000",
        "api:8000",
        "ring-detector-api:8000",
    ):
        assert client.get("/api/health", headers={"Host": host}).status_code == 200, host


def test_a_name_from_allowed_hosts_is_answered(
    config: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list is read when the app is made."""
    monkeypatch.setenv("ALLOWED_HOSTS", " 192.0.2.7, Box.lan,,")
    get_settings.cache_clear()
    try:
        with TestClient(create_app(), base_url="http://ring.test") as c:
            assert c.get("/api/health", headers={"Host": "192.0.2.7:9554"}).status_code == 200
            assert c.get("/api/health", headers={"Host": "box.lan"}).status_code == 200
            assert c.get("/api/health", headers={"Host": "192.0.2.8"}).status_code == 400
    finally:
        get_settings.cache_clear()


def test_the_camera_picture_is_the_newest_and_says_when(
    client: TestClient, happen: Happen, archive: Archive
) -> None:
    def picture() -> dict[str, str | None] | None:
        return client.get("/api/overview").json()["cameras"][0]["picture"]

    with session_scope() as db:
        camera_uuid = ev.upsert_camera(db, 1, "Porch").uuid
    assert picture() is None
    with session_scope() as db:
        older = happen(db, 0, clip([]))
        newer = happen(db, 5, clip([]))  # quiet, so never among the notable events
        uuid, at = str(newer.uuid), newer.occurred_at
        assert None not in (older.poster_frame_id, newer.poster_frame_id)
    shown = picture()
    assert shown
    assert (shown["event"], datetime.fromisoformat(str(shown["at"]))) == (uuid, at)

    def snapshot(taken: datetime) -> None:
        with session_scope() as db:
            live = ev.get_camera(db, camera_uuid)
            assert live
            live.snapshot_path, live.snapshot_at = archive.snapshot(camera_uuid), taken

    snapshot(at - timedelta(days=800))
    assert (picture() or {}).get("event") == uuid
    snapshot(at + timedelta(minutes=1))
    shown = picture()
    assert shown
    assert shown["event"] is None
    assert datetime.fromisoformat(str(shown["at"])) == at + timedelta(minutes=1)


def test_a_refused_alert_does_not_tell_the_topic(
    client: TestClient, config: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    config.ntfy_url = "http://ntfy.test/secret-topic-123"

    def refuse(url: str, **_: object) -> httpx.Response:
        return httpx.Response(403, request=httpx.Request("PUT", url))

    monkeypatch.setattr(httpx, "put", refuse)
    answer = client.post("/api/notifications/test").json()
    assert answer == {"sent": [], "errors": {"ntfy": "ntfy answered 403"}}

    def unreachable(url: str, **_: object) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {url}")

    monkeypatch.setattr(httpx, "put", unreachable)
    answer = client.post("/api/notifications/test").json()
    assert "secret-topic" not in str(answer)
    assert answer["errors"]["ntfy"] == "ntfy cannot be reached (ConnectError)"


def test_every_route_but_four_needs_a_token(client: TestClient, config: Settings) -> None:
    config.api_token = SecretStr("full")
    zero = "00000000-0000-0000-0000-000000000000"
    for path, methods in client.get("/api/openapi.json").json()["paths"].items():
        for method in methods:
            if path in ("/api/session", "/api/health"):
                continue
            if path == "/api/actions":  # an alert's button: its signed token is the credential
                assert client.post(path, content="not-a-token").status_code == 403
                continue
            status = client.request(method, path.replace("{uuid}", zero), json={}).status_code
            assert status == 401, (method, path)


def test_system_checklist(client: TestClient, config: Settings) -> None:
    def checks() -> dict[str, dict[str, str]]:
        return {c["key"]: c for c in client.get("/api/system").json()["checks"]}

    assert checks()["worker"]["state"] == "error"
    assert checks()["ring"]["state"] == "todo"
    assert checks()["notifications"]["state"] == "todo"  # no https address for the phone
    config.ntfy_base_url = "https://ntfy.example"
    assert checks()["notifications"]["state"] == "ok"
    # PUBLIC_URL is another machine's address, so the network can reach an app with no sign-in.
    assert checks()["access"]["state"] == "error"
    config.public_url = "http://localhost:9554"
    assert checks()["access"]["state"] == "off"
    config.api_token = SecretStr("full")
    assert client.get("/api/system", headers={"Authorization": "Bearer full"}).status_code == 200


def test_the_system_says_how_far_the_backlog_is(client: TestClient) -> None:
    assert client.get("/api/system").json()["backlog"] is None
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        for n, state in enumerate(["pending", "pending", "pending", "done", "failed"]):
            at = datetime.now(UTC) - timedelta(days=30 + n)
            event_id = ev.add_event(db, camera.id, n, "motion", at)
            assert event_id
            db.get_one(Event, event_id).status = state
        ev.add_event(db, camera.id, 99, "motion", datetime.now(UTC))  # new motion is not in it
    system = client.get("/api/system").json()
    assert system["backlog"] == {
        "waiting": 3,
        "parked": 0,
        "done": 1,
        "failed": 1,
        "seconds_left": None,
    }
    with session_scope() as db:
        alerts.set_state(db, "backfill", {"per_clip_s": 4.5})
    system = client.get("/api/system").json()
    assert system["backlog"]["seconds_left"] == 13
    [line] = [c for c in system["checks"] if c["key"] == "backlog"]
    assert line["detail"] == "3 waiting, 1 done, 1 failed. About 1 min left"


def test_parked_clips_are_told_apart_from_the_ones_coming_soon(client: TestClient) -> None:
    later = datetime.now(UTC) + timedelta(days=365)
    soon = datetime.now(UTC) + timedelta(hours=4)  # a retry
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        for n, due in enumerate([None, soon, later, later, later]):
            at = datetime.now(UTC) - timedelta(days=30 + n)
            event_id = ev.add_event(db, camera.id, n, "motion", at)
            assert event_id
            if due:
                db.get_one(Event, event_id).next_try_at = due
        alerts.set_state(db, "backfill", {"per_clip_s": 60})
    system = client.get("/api/system").json()
    assert system["waiting"] == 2  # the header's chip
    assert system["backlog"] == {
        "waiting": 2,
        "parked": 3,
        "done": 0,
        "failed": 0,
        "seconds_left": 120,
    }
    [line] = [c for c in system["checks"] if c["key"] == "backlog"]
    assert line["detail"] == (
        "2 waiting, 0 done, 0 failed. About 2 min left."
        " 3 parked (release them with ringd history --resume)"
    )


def test_a_backlog_that_is_all_parked_gives_no_time(client: TestClient) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        event_id = ev.add_event(db, camera.id, 1, "motion", datetime.now(UTC) - timedelta(days=30))
        assert event_id
        db.get_one(Event, event_id).next_try_at = datetime.now(UTC) + timedelta(days=365)
        alerts.set_state(db, "backfill", {"per_clip_s": 60})
    system = client.get("/api/system").json()
    assert system["waiting"] == 0
    assert system["backlog"]["seconds_left"] is None
    [line] = [c for c in system["checks"] if c["key"] == "backlog"]
    assert line["detail"] == (
        "0 waiting, 0 done, 0 failed. 1 parked (release them with ringd history --resume)"
    )


def test_a_changed_scene_alert_starts_over(client: TestClient) -> None:
    new = {"name": "Snow", "kind": "scene", "prompt": "a photo of snow"}
    uuid = client.post("/api/watches", json=new).json()["uuid"]
    url = f"/api/watches/{uuid}"

    def turn_on() -> None:
        with session_scope() as db:
            db.query(Watch).filter(Watch.uuid == uuid).one().scene_on = True

    def scenes() -> list[str]:
        return client.get("/api/overview").json()["scenes"]

    turn_on()
    assert client.put(url, json=new | {"cooldown_minutes": 60}).json()["scene_on"] is True
    assert client.put(url, json=new | {"name": "Snowfall"}).json()["scene_on"] is True
    new["name"] = "Snowfall"
    assert (
        client.put(url, json=new | {"prompt": "a photo of deep snow"}).json()["scene_on"] is False
    )
    turn_on()
    assert client.put(url, json=new | {"threshold": 0.6}).json()["scene_on"] is False
    turn_on()
    assert client.put(url, json=new | {"contrast": ["rain"]}).json()["scene_on"] is False
    turn_on()
    assert scenes() == ["Snowfall"]
    changed = client.put(url, json=new | {"kind": "object", "label": "snow"}).json()
    assert changed["scene_on"] is False
    turn_on()
    assert scenes() == []


def statements(client: TestClient, path: str) -> int:
    """How many queries the answer to `path` takes."""
    seen: list[str] = []

    def count(*args: object) -> None:
        seen.append(str(args[2]))

    sa_event.listen(get_engine(), "before_cursor_execute", count)
    try:
        assert client.get(path).status_code == 200
    finally:
        sa_event.remove(get_engine(), "before_cursor_execute", count)
    return len(seen)


def test_lists_of_visits_take_the_same_queries_for_any_number(
    client: TestClient, happen: Happen
) -> None:
    def arrive(names: list[str], minutes: int) -> None:
        with session_scope() as db:
            seen = []
            for i, name in enumerate(names):
                her = db.query(Subject).filter_by(name=name).one_or_none()
                if her is None:
                    her = Subject(name=name, kind="vehicle")
                    db.add(her)
                    db.flush()
                seen.append(vehicle(subject=her.id, x=100 + 150 * i))
            happen(db, minutes, clip(seen))

    arrive(["Alfa"], 0)
    one = {path: statements(client, path) for path in ("/api/overview", "/api/subjects")}
    # Each arrives in its own clip, while the ones before are still there.
    names = ["Alfa", "Bravo", "Charlie", "Delta"]
    for n in range(2, 5):
        arrive(names[:n], 10 * n)
    assert len(client.get("/api/overview").json()["here_now"]) == 4
    assert {path: statements(client, path) for path in one} == one


def test_search_says_why_each_event_matched(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        looks = str(happen(db, 0, clip([], scene="a photo of ladder")).uuid)
        said = happen(db, 5, clip([], scene="porch"))
        said.summary = "Someone carries a ladder to the shed."
        named = str(said.uuid)
    found = client.get("/api/events", params={"q": "ladder"}).json()["items"]
    assert [(e["uuid"], e["match"]) for e in found] == [(named, "words"), (looks, "picture")]
    assert {e["match"] for e in client.get("/api/events").json()["items"]} == {None}
    assert client.get(f"/api/events/{looks}").json()["match"] is None


def test_a_visit_keeps_notes(client: TestClient, happen: Happen) -> None:
    with session_scope() as db:
        her = Subject(name="Alfa", kind="vehicle")
        db.add(her)
        db.flush()
        happen(db, 0, clip([vehicle(subject=her.id)]))
    [visit] = client.get("/api/visits").json()["items"]
    assert visit["notes_preview"] == ""
    url = f"/api/visits/{visit['uuid']}"
    note = "Took the spare key. " * 10
    assert client.patch(url, json={"notes": f"  {note}  "}).json()["notes_preview"] == note[:80]
    assert client.patch(url, json={"paid": False}).json()["notes_preview"] == note[:80]
    assert client.patch(url, json={"notes": "x" * 2001}).status_code == 422
    assert client.patch(url, json={"notes": ""}).json()["notes_preview"] == ""


def test_a_visit_shows_the_clips_around_it(client: TestClient) -> None:
    def minutes(n: int) -> datetime:
        return NOON + timedelta(minutes=n)

    with session_scope() as db:
        her, other = known(db, "Alfa"), known(db, "Bravo")
        before = record(db, minutes(-6), her)
        arrival = record(db, minutes(-1), her)
        quiet = record(db, minutes(10), category="quiet", labels={"car": 1}, duration_s=12.0)
        stranger = record(db, minutes(20), other)
        record(db, minutes(30), her, camera="Side")
        record(db, minutes(35), status="pending")
        departure = record(db, minutes(60), her)
        late = record(db, minutes(65), her)
        record(db, minutes(66), her)
        visit = stay(db, her, NOON, arrival_event=arrival, departure_event=departure, notes="key")
        uuid = visit.uuid
        shown = [str(e.uuid) for e in (arrival, quiet, stranger, departure, late)]
        frames = [str(db.get_one(Frame, e.poster_frame_id).uuid) for e in (arrival, departure)]
        assert before
    found = client.get(f"/api/visits/{uuid}").json()
    assert [c["uuid"] for c in found["clips"]] == shown
    assert [c["shows_subject"] for c in found["clips"]] == [True, False, False, True, True]
    assert [c["subjects"] for c in found["clips"][:3]] == [["Alfa"], [], ["Bravo"]]
    assert found["clips"][1] | {"uuid": "", "occurred_at": ""} == {
        "uuid": "",
        "occurred_at": "",
        "category": "quiet",
        "headline_labels": {"car": 1},
        "subjects": [],
        "has_poster": True,
        "duration_s": 12.0,
        "shows_subject": False,
    }
    assert (found["notes"], found["notes_preview"], found["clips_more"]) == ("key", "key", False)
    assert [found["arrival_frame"], found["departure_frame"]] == frames
    assert (found["subject"], found["minutes"]) == ("Alfa", 60)
    assert client.get(f"/api/visits/{uuid4()}").status_code == 404


def test_a_visit_still_going_on_has_clips_up_to_now_and_at_most_200(client: TestClient) -> None:
    with session_scope() as db:
        her = known(db, "Alfa")
        start = datetime.now(UTC) - timedelta(hours=3)
        for n in range(201):
            record(db, start + timedelta(seconds=n * 10))
        uuid = stay(db, her, start, minutes=None).uuid
    found = client.get(f"/api/visits/{uuid}").json()
    assert (len(found["clips"]), found["clips_more"]) == (200, True)
    assert (found["departure_frame"], found["arrival_frame"]) == (None, None)


def test_visits_know_the_one_before_and_after(client: TestClient) -> None:
    with session_scope() as db:
        her, other = known(db, "Alfa"), known(db, "Bravo")
        days = [str(stay(db, her, NOON + timedelta(days=n)).uuid) for n in (0, 1, 2)]
        stay(db, other, NOON + timedelta(days=1, hours=2))

    def around(uuid: str) -> tuple[str | None, str | None]:
        found = client.get(f"/api/visits/{uuid}").json()
        return found["previous"], found["next"]

    assert [around(u) for u in days] == [
        (None, days[1]),
        (days[0], days[2]),
        (days[1], None),
    ]


def test_visits_up_to_a_time_and_by_payment(client: TestClient) -> None:
    with session_scope() as db:
        her = known(db, "Alfa")
        first = str(stay(db, her, NOON, paid_at=NOON).uuid)
        second = str(stay(db, her, NOON + timedelta(days=1)).uuid)

    def uuids(**params: str | bool) -> list[str]:
        response = client.get("/api/visits", params=params)
        assert response.status_code == 200, response.text
        return [v["uuid"] for v in response.json()["items"]]

    next_day = (NOON + timedelta(days=1)).isoformat()
    assert uuids() == [second, first]
    assert uuids(to=next_day) == [first]
    assert uuids(**{"from": next_day}) == [second]
    assert uuids(paid=True) == [first]
    assert uuids(paid=False) == [second]
    for name in ("from", "to"):
        naive = client.get("/api/visits", params={name: "2026-01-01T00:00:00"})
        assert naive.status_code == 422, name


def test_visit_pages_take_the_same_queries_for_any_number(client: TestClient) -> None:
    with session_scope() as db:
        her = known(db, "Alfa")
        arrival = record(db, NOON, her)
        departure = record(db, NOON + timedelta(minutes=60), her)
        uuid = stay(db, her, NOON, arrival_event=arrival, departure_event=departure).uuid
    paths = ("/api/visits", f"/api/visits/{uuid}")
    one = [statements(client, p) for p in paths]
    with session_scope() as db:
        her = db.query(Subject).one()
        for n in range(1, 4):
            record(db, NOON + timedelta(minutes=n), her, known(db, f"Other {n}"))
            day = NOON + timedelta(days=n)
            stay(db, her, day, arrival_event=record(db, day, her))
    assert [statements(client, p) for p in paths] == one


def test_a_day_of_activity(client: TestClient) -> None:
    midnight = datetime(2026, 3, 10, 4, tzinfo=UTC)  # at the house, after the clocks went forward
    with session_scope() as db:
        her = known(db, "Alfa")
        record(db, midnight - timedelta(days=3), category="person", labels={"person": 1})
        record(db, midnight - timedelta(seconds=1), category="quiet")
        first = record(db, midnight, her, category="known", labels={"car": 1}, duration_s=8.0)
        bear = record(
            db,
            midnight + timedelta(hours=23),
            category="wildlife",
            labels={"bear": 1},
            alerts=["Bear"],
        )
        record(db, midnight + timedelta(hours=2), status="pending")
        record(db, midnight + timedelta(days=1), category="quiet")
        overnight = stay(db, her, midnight - timedelta(hours=2), minutes=180, paid_at=NOON)
        stay(db, known(db, "Bravo"), midnight - timedelta(hours=5))  # gone before the day
        uuids = [str(first.uuid), str(bear.uuid)]
        visit = str(overnight.uuid)
    day = client.get("/api/activity", params={"day": "2026-03-10"}).json()
    assert datetime.fromisoformat(day["starts_at"]) == midnight
    assert datetime.fromisoformat(day["ends_at"]) == midnight + timedelta(days=1)
    assert [m["uuid"] for m in day["marks"]] == uuids
    assert day["marks"][0] | {"uuid": "", "at": ""} == {
        "uuid": "",
        "at": "",
        "category": "known",
        "alert": False,
        "headline": "Alfa",
        "subjects": ["Alfa"],
        "has_poster": True,
        "duration_s": 8.0,
    }
    assert (day["marks"][1]["alert"], day["marks"][1]["headline"]) == (True, "1 bear")
    assert day["counts"] == {"known": 1, "wildlife": 1}
    assert [(v["uuid"], v["subject"], v["paid"]) for v in day["visits"]] == [(visit, "Alfa", True)]
    assert (day["day"], day["marks_more"]) == ("2026-03-10", False)
    assert (day["previous_day"], day["next_day"]) == ("2026-03-09", "2026-03-11")
    empty = client.get("/api/activity", params={"day": "2026-03-01"}).json()
    assert (empty["marks"], empty["previous_day"], empty["next_day"]) == (
        [],
        None,
        "2026-03-06",
    )  # 23:00 on the 6th, in winter time
    assert client.get("/api/activity").status_code == 422
    assert client.get("/api/activity", params={"day": "9999-12-31"}).status_code == 422


def test_a_busy_day_keeps_the_newest_500_marks(client: TestClient) -> None:
    with session_scope() as db:
        made = [str(record(db, NOON + timedelta(seconds=n)).uuid) for n in range(501)]
    day = client.get("/api/activity", params={"day": "2026-03-10"}).json()
    assert [m["uuid"] for m in day["marks"]] == made[1:]
    assert day["marks_more"] is True
    assert day["counts"] == {"vehicle": 501}


def test_counts_by_day(client: TestClient) -> None:
    late = datetime(2026, 3, 10, 3, 30, tzinfo=UTC)  # the evening of the 9th at the house
    with session_scope() as db:
        her = known(db, "Alfa")
        record(db, late, category="person")
        record(db, NOON, category="vehicle")
        record(db, NOON + timedelta(minutes=1), category="vehicle")
        record(db, NOON + timedelta(minutes=2), status="pending")
        stay(db, her, late)

    def days(first: str, last: str) -> httpx.Response:
        return client.get("/api/activity/days", params={"from": first, "to": last})

    assert days("2026-03-08", "2026-03-10").json() == [
        {"day": "2026-03-08", "counts": {}, "visits": 0},
        {"day": "2026-03-09", "counts": {"person": 1}, "visits": 1},
        {"day": "2026-03-10", "counts": {"vehicle": 2}, "visits": 0},
    ]
    assert len(days("2026-01-01", "2026-04-02").json()) == 92
    assert days("2026-01-01", "2026-04-03").status_code == 422
    assert days("2026-03-10", "2026-03-09").status_code == 422
    assert client.get("/api/activity/days", params={"from": "2026-03-10"}).status_code == 422


def test_activity_takes_the_same_queries_for_any_number(client: TestClient) -> None:
    with session_scope() as db:
        her = known(db, "Alfa")
        record(db, NOON, her)
        stay(db, her, NOON)
    paths = ("/api/activity?day=2026-03-10", "/api/activity/days?from=2026-03-01&to=2026-03-31")
    one = [statements(client, p) for p in paths]
    with session_scope() as db:
        for n in range(1, 4):
            other = known(db, f"Other {n}")
            record(db, NOON + timedelta(minutes=n), other)
            stay(db, other, NOON + timedelta(minutes=n))
    assert [statements(client, p) for p in paths] == one


HOUSE = ZoneInfo("America/New_York")


def this_monday() -> date:
    today = datetime.now(HOUSE).date()
    return today - timedelta(days=today.weekday())


def at_the_house(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), HOUSE)


def test_a_subject_s_habits(client: TestClient) -> None:
    monday = this_monday()
    with session_scope() as db:
        her = known(db, "Alfa")
        tuesdays = [monday - timedelta(weeks=n) + timedelta(days=1) for n in (1, 2, 3)]
        stay(db, her, at_the_house(tuesdays[0], 10), 200, payment_due=True, amount=150)
        stay(db, her, at_the_house(tuesdays[1], 10, 10), 210, paid_at=NOON, amount=150)
        stay(db, her, at_the_house(tuesdays[2], 9, 50), 220)
        stay(db, her, at_the_house(monday - timedelta(weeks=30), 15), 30)
        stay(db, known(db, "Bravo"), at_the_house(tuesdays[0], 20), 5)
        uuid = her.uuid
    url = f"/api/subjects/{uuid}/stats"
    found = client.get(url, params={"weeks": 4}).json()
    assert found["per_week"] == [
        {"week_start": str(monday - timedelta(weeks=n)), "visits": 0 if n == 0 else 1}
        for n in (3, 2, 1, 0)
    ]
    assert (found["usual_weekdays"], found["usual_arrival"], found["median_minutes"]) == (
        [1],
        "10:00",
        210,
    )
    months = {m["month"]: m for m in found["per_month"]}
    assert sum(m["visits"] for m in months.values()) == 3
    assert sum(float(m["paid_total"]) for m in months.values()) == 150
    assert sum(float(m["unpaid_total"]) for m in months.values()) == 150
    assert str(tuesdays[2].replace(day=1)) in months
    assert len(client.get(url).json()["per_week"]) == 12
    assert client.get(url, params={"weeks": 52}).status_code == 200
    for weeks in (0, 53):
        assert client.get(url, params={"weeks": weeks}).status_code == 422
    assert client.get(f"/api/subjects/{uuid4()}/stats").status_code == 404


def test_no_habits_are_told_from_two_visits(client: TestClient) -> None:
    with session_scope() as db:
        her = known(db, "Alfa")
        stay(db, her, at_the_house(this_monday(), 0, 1), 1)
        stay(db, her, at_the_house(this_monday() - timedelta(weeks=1), 10))
        uuid = her.uuid
    found = client.get(f"/api/subjects/{uuid}/stats").json()
    assert (found["usual_weekdays"], found["usual_arrival"], found["median_minutes"]) == (
        [],
        None,
        None,
    )
    assert client.get(f"/api/subjects/{uuid}").json()["visits_this_week"] == 1


def test_a_clip_knows_its_visits_and_the_clips_beside_it(client: TestClient) -> None:
    midnight = datetime(2026, 3, 10, 4, tzinfo=UTC)
    with session_scope() as db:
        her, other, gone = known(db, "Alfa"), known(db, "Bravo"), known(db, "Charlie")
        record(db, midnight - timedelta(seconds=1))
        first = record(db, midnight, category="quiet")
        shown = record(db, NOON, her, gone, camera="Side")
        record(db, NOON + timedelta(minutes=1), status="pending")
        last = record(db, NOON + timedelta(minutes=2))
        record(db, midnight + timedelta(days=1))
        hers = stay(db, her, NOON - timedelta(minutes=10), minutes=None)
        stay(db, other, NOON - timedelta(minutes=10))  # there, but not in this clip
        stay(db, gone, NOON - timedelta(days=1))  # in the clip, after its visit
        uuids = [str(e.uuid) for e in (first, shown, last)]
        visit = str(hers.uuid)

    def detail(uuid: str) -> tuple[str | None, str | None, list[str]]:
        found = client.get(f"/api/events/{uuid}").json()
        return found["previous"], found["next"], [v["uuid"] for v in found["visits"]]

    assert detail(uuids[0]) == (None, uuids[1], [])
    assert detail(uuids[1]) == (uuids[0], uuids[2], [visit])
    assert detail(uuids[2]) == (uuids[1], None, [])


def test_the_overview_says_who_came_lately_and_what_today_brought(client: TestClient) -> None:
    now = datetime.now(UTC)
    with session_scope() as db:
        her = known(db, "Alfa")
        known(db, "Bravo")  # named, never came
        record(db, now - timedelta(days=8), her, important=True)
        lately = str(record(db, now - timedelta(days=6), important=True).uuid)
        today = str(record(db, now, her, important=True, category="known").uuid)
        stay(db, her, now - timedelta(days=30))
        visit = str(stay(db, her, now, minutes=None).uuid)
    view = client.get("/api/overview").json()
    assert [e["uuid"] for e in view["notable"]] == [today, lately]
    assert "last_24_hours" not in view
    alfa, bravo = view["known_lately"]
    assert (alfa["subject"], alfa["last_visit"]["uuid"], alfa["visits_this_week"]) == (
        "Alfa",
        visit,
        1,
    )
    assert (bravo["subject"], bravo["last_visit"], bravo["visits_this_week"]) == ("Bravo", None, 0)
    assert [m["uuid"] for m in view["today"]["marks"]] == [today]
    assert view["today"]["counts"] == {"known": 1}
    assert [v["uuid"] for v in view["today"]["visits"]] == [visit]
    starts = datetime.fromisoformat(view["today"]["starts_at"]).astimezone(HOUSE)
    assert starts == at_the_house(now.astimezone(HOUSE).date(), 0)


def test_today_keeps_the_newest_200_marks(client: TestClient) -> None:
    with session_scope() as db:
        start = datetime.now(UTC)
        made = [str(record(db, start + timedelta(milliseconds=n)).uuid) for n in range(201)]
    view = client.get("/api/overview").json()
    assert [m["uuid"] for m in view["today"]["marks"]] == made[1:]
    assert view["today"]["counts"] == {"vehicle": 201}


def test_the_overview_takes_the_same_queries_for_any_number(client: TestClient) -> None:
    now = datetime.now(UTC)
    with session_scope() as db:
        her = known(db, "Alfa")
        record(db, now, her, important=True)
        stay(db, her, now - timedelta(minutes=1))
    one = statements(client, "/api/overview")
    with session_scope() as db:
        for n in range(1, 4):
            other = known(db, f"Other {n}")
            record(db, now + timedelta(milliseconds=n), other, camera="Side", important=True)
            stay(db, other, now - timedelta(minutes=n))
    assert statements(client, "/api/overview") == one


def test_a_camera_says_when_a_picture_was_asked_for_and_motion_seen(client: TestClient) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch").uuid

    def shown() -> dict[str, str | None]:
        [found] = client.get("/api/cameras").json()
        assert client.get("/api/overview").json()["cameras"][0].items() >= found.items()
        return found

    assert (shown()["snapshot_requested_at"], shown()["last_motion_at"]) == (None, None)
    with session_scope() as db:
        record(db, NOON)
    asked = client.post(f"/api/cameras/{camera}/snapshot").json()
    assert asked["snapshot_requested_at"]
    assert datetime.fromisoformat(str(asked["last_motion_at"])) == NOON
    assert shown()["snapshot_requested_at"] == asked["snapshot_requested_at"]


def box(db: Session, event: Event, **values: object) -> str:
    """A detection nobody named in the event's picture."""
    detection = Detection(
        event_id=event.id,
        frame_id=event.poster_frame_id,
        score=0.9,
        x=0.1,
        y=0.1,
        w=0.4,
        h=0.4,
        **values,
    )
    db.add(detection)
    db.flush()
    return str(detection.uuid)


def test_vehicles_and_people_seen_lately_and_not_named(client: TestClient) -> None:
    now = datetime.now(UTC)

    def truck(db: Session, at: datetime, look: str, **values: object) -> str:
        return box(
            db,
            record(db, at),
            label="truck",
            embedding=direction(look),
            color=np.eye(48)[0],
            **values,
        )

    with session_scope() as db:
        her = known(db, "Alfa")
        truck(db, now - timedelta(days=3), "blue")
        once = truck(db, now - timedelta(days=2), "red")
        newest = truck(db, now - timedelta(days=1), "blue")
        truck(db, now - timedelta(days=31), "old")
        truck(db, now, "named", subject_id=her.id)
        face = box(db, record(db, now), label="person", face=direction("face"))
        box(db, record(db, now), label="dog", embedding=direction("dog"))

    found = client.get("/api/detections/unnamed").json()
    assert [(f["detection"], f["times_seen"]) for f in found] == [(newest, 2), (once, 1)]
    assert found[0]["label"] == "truck"
    assert client.get(f"/api/events/{found[0]['event']}").status_code == 200
    assert datetime.fromisoformat(found[0]["at"]) == now - timedelta(days=1)
    people_found = client.get("/api/detections/unnamed", params={"kind": "person"}).json()
    assert [f["detection"] for f in people_found] == [face]
    assert len(client.get("/api/detections/unnamed", params={"limit": 1}).json()) == 1
    for params in ({"limit": 0}, {"limit": 51}, {"kind": "dog"}):
        assert client.get("/api/detections/unnamed", params=params).status_code == 422


# --- Describing models ---


def test_describing_models_are_chosen_in_the_app_and_keys_never_shown(
    client: TestClient, config: Settings
) -> None:
    config.anthropic_api_key = SecretStr("sk-ant-very-secret")
    got = client.get("/api/llm-providers")
    assert got.status_code == 200
    assert "sk-ant-very-secret" not in got.text
    shown = {p["name"]: p for p in got.json()["providers"]}
    assert list(shown) == ["local", "claude", "openai"]
    assert (shown["claude"]["key_set"], shown["claude"]["key_env"]) == (True, "ANTHROPIC_API_KEY")
    assert (shown["local"]["set_up"], shown["openai"]["set_up"]) == (False, False)

    order = [
        {"name": "claude", "enabled": True, "model": "claude-sonnet-5-6"},
        {"name": "local", "enabled": True, "url": "http://glimmer.test:8000/v1", "model": "q"},
        {"name": "openai", "enabled": False},
    ]
    saved = client.put("/api/llm-providers", json={"providers": order})
    assert saved.status_code == 200, saved.text
    after = saved.json()["providers"]
    assert [(p["name"], p["enabled"], p["model"]) for p in after] == [
        ("claude", True, "claude-sonnet-5-6"),
        ("local", True, "q"),
        ("openai", False, "gpt-6-luna"),
    ]
    assert after[1]["url"] == "http://glimmer.test:8000/v1"
    system = client.get("/api/system").json()
    assert system["describer"] == "claude-sonnet-5-6 then q"
    assert system["checks"][-2]["state"] == "ok"


@pytest.mark.parametrize(
    "body",
    [
        # A key is refused, never stored.
        {"providers": [{"name": "claude", "enabled": True, "api_key": "sk"}]},
        {
            "providers": [
                {"name": "claude", "enabled": True, "api_key": "sk"},
                {"name": "local", "enabled": True},
                {"name": "openai", "enabled": True},
            ]
        },
        # Each one once.
        {"providers": [{"name": "local", "enabled": True}] * 3},
        {"providers": [{"name": "local", "enabled": True, "url": "file:///etc/passwd"}]},
    ],
)
def test_a_bad_choice_is_refused(client: TestClient, body: dict[str, object]) -> None:
    assert client.put("/api/llm-providers", json=body).status_code == 422


def test_only_the_full_token_changes_or_tests_a_model(client: TestClient, config: Settings) -> None:
    config.api_token, config.read_token = SecretStr("full"), SecretStr("read")
    read = {"Authorization": "Bearer read"}
    assert client.get("/api/llm-providers", headers=read).status_code == 200
    body = {"providers": [{"name": n, "enabled": True} for n in ("local", "claude", "openai")]}
    assert client.put("/api/llm-providers", json=body, headers=read).status_code == 403
    assert client.post("/api/llm-providers/claude/test", headers=read).status_code == 403
    evil = {"Authorization": "Bearer full", "Origin": "http://evil.example"}
    assert client.post("/api/llm-providers/claude/test", headers=evil).status_code == 403


def test_a_test_says_how_it_went_in_plain_words(
    client: TestClient, config: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert client.post("/api/llm-providers/claude/test").status_code == 409
    config.vlm_url, config.vlm_model = "http://glimmer.test/v1", "small"

    def refused(url: str, **_: object) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", refused)
    tried = client.post("/api/llm-providers/local/test").json()
    assert (tried["ok"], tried["error"]) == (False, "Nothing answers at that address")

    good = '{"summary": "A colour gradient.", "incident": "none", "incident_reason": ""}'

    def answers(url: str, **_: object) -> httpx.Response:
        body = {"choices": [{"message": {"content": good}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", answers)
    tried = client.post("/api/llm-providers/local/test").json()
    assert (tried["ok"], tried["summary"], tried["error"]) == (True, "A colour gradient.", None)
    local = client.get("/api/llm-providers").json()["providers"][0]
    assert local["last_ok_at"]
    assert local["last_error"] == "Nothing answers at that address"


def test_the_newest_descriptions_say_who_wrote_them(
    client: TestClient, config: Settings, happen: Happen
) -> None:
    config.vlm_url, config.vlm_model = "http://glimmer.test/v1", "small"
    with session_scope() as db:
        happen(db, 0, clip([])).described_by = "small"
        happen(db, 1, clip([])).described_by = "an-old-model"
        happen(db, 2, clip([]))
    recent = client.get("/api/llm-providers").json()["recent"]
    assert [(r["model"], r["provider"]) for r in recent] == [
        ("an-old-model", None),
        ("small", "local"),
    ]
