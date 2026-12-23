"""Teaching and deleting examples rename recent detections by the same rules as new ones."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from ring_detector.config import Settings
from ring_detector.db import events as ev
from ring_detector.db.models import Detection, Event, Frame, Subject, Visit
from ring_detector.db.session import session_scope
from ring_detector.services import teach
from ring_detector.services.storage import Archive

from .conftest import clip, direction, thing, vehicle

pytestmark = pytest.mark.db


def names() -> list[tuple[int | None, float | None]]:
    with session_scope() as db:
        rows = db.scalars(select(Detection).order_by(Detection.id))
        return [(d.subject_id, d.subject_score) for d in rows]


def test_a_rescan_keeps_and_finds_matches_by_plate(
    happen: Callable[..., Event], config: Settings
) -> None:
    with session_scope() as db:
        subject = Subject(name="Housekeeper", kind="vehicle", plate="ABC1234")
        db.add(subject)
        db.flush()
        named, unnamed = vehicle(subject=subject.id), vehicle(x=110)
        named.plate = unnamed.plate = "ABC1234"
        happen(db, 0, clip([named], [named]))
        happen(db, 10, clip([unnamed]))

        assert teach.rescan(db, config, subject) == 3

    assert names() == [(1, 1.0)] * 3


def test_a_rescan_still_unnames_a_car_that_neither_looks_nor_reads_like_it(
    happen: Callable[..., Event], config: Settings
) -> None:
    with session_scope() as db:
        subject = Subject(name="Housekeeper", kind="vehicle", plate="ABC1234")
        db.add(subject)
        db.flush()
        other = vehicle("beta", subject=subject.id)
        other.plate = "XYZ9876"
        happen(db, 0, clip([other]))

        assert teach.rescan(db, config, subject) == 0

    assert names() == [(None, None)]


def test_teaching_a_face_names_only_the_faces_that_match(
    happen: Callable[..., Event], config: Settings, archive: Archive
) -> None:
    ann, stranger = thing("person"), thing("person")
    ann.face, stranger.face = direction("ann"), direction("stranger")
    with session_scope() as db:
        subject = Subject(name="Ann", kind="person")
        db.add(subject)
        db.flush()
        happen(db, 0, clip([ann, stranger]))
        first = db.scalars(select(Detection).order_by(Detection.id).limit(1)).one()
        frame = db.get_one(Frame, first.frame_id)

        assert teach.teach(db, archive, config, subject, first, frame, True) == 1

    assert [subject_id for subject_id, _ in names()] == [1, None]


def test_naming_a_car_on_an_old_clip_fills_the_visits(
    happen: Callable[..., Event], config: Settings, archive: Archive
) -> None:
    at = datetime(2023, 9, 18, 22, 33, tzinfo=UTC)
    with session_scope() as db:
        happen(db, 0, clip([vehicle()], [vehicle()]), at=at)
        her = Subject(name="Housekeeper", kind="vehicle")
        db.add(her)
        db.flush()
        assert not db.scalars(select(Visit)).all()
        first = db.scalars(select(Detection).order_by(Detection.id).limit(1)).one()
        teach.teach(db, archive, config, her, first, db.get_one(Frame, first.frame_id), True)

        visit = db.scalars(select(Visit)).one()
        assert (visit.subject_id, visit.arrived_at, visit.departed_at) == (her.id, at, at)
        assert visit.from_history


def test_a_match_that_is_not_sure_is_asked_about_until_answered(
    happen: Callable[..., Event], config: Settings, archive: Archive
) -> None:
    config.vehicle_sure = 1.5  # no look reaches it, so every match is in doubt
    with session_scope() as db:
        her = Subject(name="Housekeeper", kind="vehicle")
        db.add(her)
        db.flush()
        happen(db, 0, clip([vehicle(), vehicle("beta", x=400)]))
        later = happen(db, 10, clip([vehicle(x=101)]))
        first = db.scalars(select(Detection).order_by(Detection.id).limit(1)).one()
        teach.teach(db, archive, config, her, first, db.get_one(Frame, first.frame_id), True)

        queue = teach.review(db, config, None, 5)
        [question] = queue.items
        assert (question.subject, question.event, queue.next) == ("Housekeeper", later.uuid, None)

        found = ev.get_detection(db, question.uuid)
        assert found
        teach.teach(db, archive, config, her, *found, False)
        assert teach.review(db, config, None, 5).items == []


def test_the_review_queue_pages_by_clip_newest_first(
    happen: Callable[..., Event], config: Settings, client: TestClient
) -> None:
    config.vehicle_sure = 1.5
    with session_scope() as db:
        happen(db, 0, clip([vehicle(), vehicle("beta", x=400)]))
        clips = [happen(db, at, clip([vehicle(x=100 + at)])).uuid for at in (10, 20)]
    her = client.post("/api/subjects", json={"name": "Housekeeper", "kind": "vehicle"}).json()
    with session_scope() as db:
        first = str(db.scalars(select(Detection).order_by(Detection.id).limit(1)).one().uuid)
    answer = {"detection": first, "positive": True}
    assert client.post(f"/api/subjects/{her['uuid']}/examples", json=answer).status_code == 200

    page = client.get("/api/review", params={"limit": 1}).json()
    assert [(i["subject"], i["event"]) for i in page["items"]] == [("Housekeeper", str(clips[1]))]
    older = client.get("/api/review", params={"limit": 1, "cursor": page["next"]}).json()
    assert [i["event"] for i in older["items"]] == [str(clips[0])]
