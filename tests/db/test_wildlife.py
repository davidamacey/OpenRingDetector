"""The wildlife log, the clips it keeps, and the morning snow pictures."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ring_detector import worker as module
from ring_detector.config import Settings
from ring_detector.db import events as ev
from ring_detector.db import snow as db_snow
from ring_detector.db.models import Event, Watch
from ring_detector.db.session import session_scope
from ring_detector.services import snow
from ring_detector.services.analysis import Analysis
from ring_detector.services.pipeline import apply_retention
from ring_detector.services.storage import Archive
from ring_detector.vision.clip import TextEncoder
from ring_detector.worker import Worker

from .conftest import NIGHT, Words, clip, direction, thing

pytestmark = pytest.mark.db
Happen = Callable[..., Event]
MARCH = datetime(2026, 3, 10, 16, tzinfo=UTC)
FEBRUARY = datetime(2026, 2, 10, 16, tzinfo=UTC)
MORNING = datetime(2026, 12, 22, 13, 30, tzinfo=UTC)  # 8:30 at the house
WORDS = cast(TextEncoder, Words())


def animals(happen: Happen, db: Session) -> None:
    for i, score in enumerate((0.5, 0.9, 0.7, 0.8)):
        happen(db, i, clip([thing("bear", score)], [thing("bear", score / 2)]), at=MARCH)
    happen(db, 10, clip([thing("deer", 0.6)]), at=MARCH)
    happen(db, 0, clip([thing("fox", 0.7)]), at=FEBRUARY)
    happen(db, 20, clip([thing("dog")]), at=FEBRUARY)  # a pet is not wildlife


def test_each_month_shows_its_animals_with_the_best_pictures(
    happen: Happen, client: TestClient
) -> None:
    with session_scope() as db:
        animals(happen, db)
    page = client.get("/api/wildlife").json()
    assert [m["month"] for m in page["items"]] == ["2026-03", "2026-02"]
    assert page["next"] is None
    bear, deer = page["items"][0]["species"]
    assert (bear["label"], bear["clips"], deer["label"], deer["clips"]) == ("bear", 4, "deer", 1)
    assert [s["score"] for s in bear["best"]] == [0.9, 0.8, 0.7]
    assert client.get(f"/api/frames/{bear['best'][0]['frame']}").status_code == 200
    assert [s["label"] for s in page["items"][1]["species"]] == ["fox"]


def test_older_months_are_a_cursor_away(happen: Happen, client: TestClient) -> None:
    with session_scope() as db:
        animals(happen, db)
    first = client.get("/api/wildlife", params={"limit": 1}).json()
    assert [m["month"] for m in first["items"]] == ["2026-03"]
    assert first["next"] == "2026-02"
    older = client.get("/api/wildlife", params={"limit": 1, "cursor": first["next"]}).json()
    assert [m["month"] for m in older["items"]] == ["2026-02"]
    assert older["next"] is None


def test_retention_keeps_the_best_wildlife_clips(
    happen: Happen, config: Settings, archive: Archive
) -> None:
    long_ago = datetime(2024, 3, 10, 16, tzinfo=UTC)
    with session_scope() as db:
        events = {}
        for i, score in enumerate((0.5, 0.9, 0.6, 0.8, 0.7)):
            event = happen(db, i, clip([thing("bear", score)], []), at=long_ago)
            event.clip_path, event.clip_bytes = f"clips/{event.uuid}.mp4", 10
            archive.write(event.clip_path, b"0123456789")
            events[score] = event
        db.flush()
        assert apply_retention(db, config, archive, datetime.now(UTC)) == 20
        assert sorted(s for s, e in events.items() if e.clip_path) == [0.7, 0.8, 0.9]
        kept = ev.get_event(db, events[0.7].uuid, full=True)
        assert kept
        assert all(frame.path for frame in kept.frames)


def seen(prompt: str) -> np.ndarray:
    return np.stack([direction(prompt)])


def snow_watch(db: Session, *, on: bool = True) -> Watch:
    watch = db.scalars(select(Watch).where(Watch.name == "Snow on the ground")).one()
    watch.scene_on = on
    db.flush()
    return watch


def test_one_snow_picture_a_morning(config: Settings, archive: Archive) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        white = seen(snow_watch(db).prompt)
        assert snow.wanted(db, config, MORNING) == camera
        for minutes in (0, 5):
            at = MORNING + timedelta(minutes=minutes)
            snow.keep(db, archive, config.tz, camera, b"jpg", white, WORDS, at)
        [picture] = db_snow.pictures(db, None, 10)
        assert picture.taken_at == MORNING
        assert archive.path(picture.path).read_bytes() == b"jpg"
        assert snow.wanted(db, config, MORNING) is None
        assert snow.wanted(db, config, MORNING + timedelta(days=1)) == camera


def test_no_snow_picture_once_the_snow_is_gone(config: Settings, archive: Archive) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        watch = snow_watch(db)
        green = seen(NIGHT)
        snow.keep(db, archive, config.tz, camera, b"jpg", green, WORDS, MORNING)
        assert db_snow.pictures(db, None, 10) == []
        assert watch.scene_on is False
        assert snow.wanted(db, config, MORNING) is None


def test_the_snow_report_has_a_line_and_the_pictures(
    client: TestClient, config: Settings, archive: Archive
) -> None:
    assert client.get("/api/snow").json() == {
        "on": False,
        "line": "No snow on the ground.",
        "items": [],
        "next": None,
    }
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        white = seen(snow_watch(db).prompt)
        for day in (0, 1):
            at = MORNING + timedelta(days=day)
            snow.keep(db, archive, config.tz, camera, b"jpg", white, WORDS, at)
    report = client.get("/api/snow", params={"limit": 1}).json()
    assert report["on"] is True
    assert report["line"].startswith("Snow on the ground, ")
    [newest] = report["items"]
    assert (newest["day"], newest["camera"], report["next"]) == (
        "2026-12-23",
        "Porch",
        "2026-12-23",
    )
    older = client.get("/api/snow", params={"before": report["next"]}).json()
    assert [p["day"] for p in older["items"]] == ["2026-12-22"]
    assert client.get(f"/api/snow/{newest['uuid']}/picture").content == b"jpg"


class Cameras:
    """Stands in for the Analyzer and the Ring account of the snow step."""

    text = Words()

    def __init__(self, _: Settings, prompt: str = "") -> None:
        self.prompt = prompt

    def snapshot(self, *_: Any) -> Analysis:
        return clip([], scene=self.prompt)


def test_the_worker_takes_the_morning_picture(
    monkeypatch: pytest.MonkeyPatch, config: Settings
) -> None:
    with session_scope() as db:
        ev.upsert_camera(db, 1, "Porch")
        prompt = snow_watch(db).prompt
    jpg = cv2.imencode(".jpg", np.zeros((40, 80, 3), np.uint8))[1].tobytes()
    monkeypatch.setattr(module, "Analyzer", lambda s: Cameras(s, prompt))
    monkeypatch.setattr(module, "now", lambda: MORNING)
    worker = Worker(config)

    async def picture(_: int) -> bytes:
        return jpg

    monkeypatch.setattr(worker._account, "snapshot", picture)
    worker._connected.set()
    asyncio.run(worker._morning_snow())
    with session_scope() as db:
        [kept] = db_snow.pictures(db, None, 10)
        assert kept.day.isoformat() == "2026-12-22"
