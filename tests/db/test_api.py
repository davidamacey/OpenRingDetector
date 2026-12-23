from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import event as sa_event

from ring_detector.api.app import create_app
from ring_detector.api.deps import get_archive, get_text_encoder, text_encoder
from ring_detector.config import Settings, get_settings
from ring_detector.db import alerts
from ring_detector.db import events as ev
from ring_detector.db.models import Event, Subject, Visit, Watch
from ring_detector.db.session import get_engine, session_scope
from ring_detector.services.storage import Archive

from .conftest import Words, clip, thing, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]


@pytest.fixture
def client(config: Settings, archive: Archive) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides |= {
        get_settings: lambda: config,
        get_archive: lambda: archive,
        text_encoder: lambda: Words,
    }
    with TestClient(app, base_url="http://ring.test") as c:
        yield c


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
    assert client.get("/api/session").json() == {"required": True, "signed_in": False}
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


def test_every_route_but_three_needs_a_token(client: TestClient, config: Settings) -> None:
    config.api_token = SecretStr("full")
    zero = "00000000-0000-0000-0000-000000000000"
    for path, methods in client.get("/api/openapi.json").json()["paths"].items():
        for method in methods:
            if path in ("/api/session", "/api/health"):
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
    assert system["backlog"] == {"waiting": 3, "done": 1, "failed": 1, "seconds_left": None}
    with session_scope() as db:
        alerts.set_state(db, "backfill", {"per_clip_s": 4.5})
    system = client.get("/api/system").json()
    assert system["backlog"]["seconds_left"] == 13
    [line] = [c for c in system["checks"] if c["key"] == "backlog"]
    assert line["detail"] == "3 waiting, 1 done, 1 failed. About 1 min left"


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


def test_lists_of_visits_take_the_same_queries_for_any_number(
    client: TestClient, happen: Happen
) -> None:
    def queries(path: str) -> int:
        seen: list[str] = []

        def count(*args: object) -> None:
            seen.append(str(args[2]))

        sa_event.listen(get_engine(), "before_cursor_execute", count)
        try:
            assert client.get(path).status_code == 200
        finally:
            sa_event.remove(get_engine(), "before_cursor_execute", count)
        return len(seen)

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
    one = {path: queries(path) for path in ("/api/overview", "/api/subjects")}
    # Each arrives in its own clip, while the ones before are still there.
    names = ["Alfa", "Bravo", "Charlie", "Delta"]
    for n in range(2, 5):
        arrive(names[:n], 10 * n)
    assert len(client.get("/api/overview").json()["here_now"]) == 4
    assert {path: queries(path) for path in one} == one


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
