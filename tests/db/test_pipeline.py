"""From an analysed clip to visits, alerts and what is kept."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import event as sa_event
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ring_detector import cli
from ring_detector.config import Settings
from ring_detector.db import alerts, people
from ring_detector.db import events as ev
from ring_detector.db.models import Detection, Event, Frame, Notification, Subject, Visit, Watch
from ring_detector.db.session import get_engine, session_scope
from ring_detector.services import past_visits, teach
from ring_detector.services.describe import Description
from ring_detector.services.pipeline import Pipeline, apply_retention
from ring_detector.services.storage import Archive
from ring_detector.services.visits import Look, Rules

from .conftest import clip, direction, thing, vehicle

pytestmark = pytest.mark.db
Happen = Callable[..., Event]


def titles(db: Session) -> list[str]:
    return list(db.scalars(select(Notification.title).order_by(Notification.id)))


def housekeeper(db: Session) -> Subject:
    subject = Subject(
        name="Housekeeper",
        kind="vehicle",
        pay_on_departure=True,
        pay_amount=Decimal("150"),
        pay_url="https://pay.test",
    )
    db.add(subject)
    db.flush()
    return subject


def test_a_visit_from_arrival_to_payment(happen: Happen, pipeline: Pipeline) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        here = [vehicle(subject=her.id)]
        happen(db, 0, clip([], here, here, here))
        happen(db, 5, clip(here, here))
        assert titles(db) == ["Housekeeper arrived at Porch"]

        happen(db, 120, clip(here, here, [], []))
        assert titles(db) == ["Housekeeper arrived at Porch", "Housekeeper left Porch"]
        visit = db.scalars(select(Visit)).one()
        assert visit.payment_due
        assert visit.departure_reason == "seen_leaving"
        last = alerts.notifications(db, 1)[0]
        assert "Here 2 h" in last.body
        assert "Time to pay $150.00" in last.body
        assert last.action_url == "https://pay.test"

        pipeline.sweep(db, datetime.now(UTC) + timedelta(hours=1))
        assert len(titles(db)) == 2
        tomorrow = datetime.now(UTC) + timedelta(hours=25)
        pipeline.sweep(db, tomorrow)
        pipeline.sweep(db, tomorrow)
        assert titles(db)[2:] == ["Not paid yet: Housekeeper"]
        visit.paid_at = tomorrow
        db.flush()
        pipeline.sweep(db, tomorrow + timedelta(hours=48))
        assert len(titles(db)) == 3


def test_a_car_that_vanished_is_gone_after_two_looks(happen: Happen) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        happen(db, 0, clip([vehicle(subject=her.id)], [vehicle(subject=her.id)]))
        happen(db, 60, clip([], []))
        assert people.open_visits(db)
        happen(db, 75, clip([], []))
        assert not people.open_visits(db)
        assert "gone by" in alerts.notifications(db, 1)[0].body


def test_a_look_at_another_camera_says_nothing(happen: Happen, pipeline: Pipeline) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        happen(db, 0, clip([vehicle(subject=her.id)], [vehicle(subject=her.id)]))
        yard = ev.upsert_camera(db, 2, "Back yard")
        for minutes in (100, 110, 120):
            at = datetime.now(UTC) - timedelta(minutes=170 - minutes)
            event = Event(camera=yard, kind="motion", occurred_at=at)
            db.add(event)
            db.flush()
            pipeline._visits(db, event, clip([], []))
        assert people.open_visits(db)


def test_the_visit_follows_the_car_to_the_camera_that_sees_it_parked(
    database: None, pipeline: Pipeline
) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        road, porch = ev.upsert_camera(db, 1, "Road"), ev.upsert_camera(db, 2, "Porch")
        start = datetime.now(UTC) - timedelta(minutes=90)
        pipeline.look(db, her, road.id, Look(start, True, False), None)
        parked = Look(start + timedelta(minutes=1), True, True)
        pipeline.look(db, her, porch.id, parked, None)
        for minutes in (20, 40):  # the postman passes the road camera
            event = Event(
                camera=road, kind="motion", occurred_at=start + timedelta(minutes=minutes)
            )
            db.add(event)
            db.flush()
            pipeline._visits(db, event, clip([], []))
        assert people.open_visits(db)


def _visit(db: Session, pipeline: Pipeline, her: Subject, came: datetime, hours: float) -> Visit:
    camera = ev.upsert_camera(db, 1, "Porch")
    pipeline.look(db, her, camera.id, Look(came, True, True), None)
    visit = people.open_visits(db)[0]
    pipeline.look(db, her, camera.id, Look(came + timedelta(hours=hours), True, False), None)
    return visit


def test_going_out_for_supplies_is_one_payment(database: None, pipeline: Pipeline) -> None:
    ten = datetime(2026, 1, 10, 15, tzinfo=UTC)
    with session_scope() as db:
        her = housekeeper(db)
        due = [
            _visit(db, pipeline, her, ten + timedelta(hours=h), 1).payment_due for h in (0, 2, 24)
        ]
        assert due == [True, False, True]
        assert "Time to pay" not in db.scalars(select(Notification.body)).all()[1]


def test_what_the_owner_set_on_an_open_visit_stays(database: None, pipeline: Pipeline) -> None:
    ten = datetime(2026, 1, 10, 15, tzinfo=UTC)
    with session_scope() as db:
        her = housekeeper(db)
        camera = ev.upsert_camera(db, 1, "Porch")
        for day, change in enumerate(({"paid_at": ten}, {"amount": Decimal("200")})):
            at = ten + timedelta(days=day)
            pipeline.look(db, her, camera.id, Look(at, True, True), None)
            visit = people.open_visits(db)[0]
            for key, value in change.items():
                setattr(visit, key, value)
            leaving = Look(at + timedelta(hours=2), True, False)
            pipeline.look(db, her, camera.id, leaving, None)
        paid, more = db.scalars(select(Notification.body).order_by(Notification.id))
        assert "Time to pay" not in paid
        assert "Time to pay $200.00" in more


def test_a_retried_event_alerts_once(happen: Happen, pipeline: Pipeline) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        event = happen(db, 0, clip([vehicle(subject=her.id)], [vehicle(subject=her.id)]))
        visit = people.open_visits(db)[0]
        pipeline._tell_arrival(db, her, visit, event)
        assert titles(db) == ["Housekeeper arrived at Porch"]


def test_old_news_is_recorded_but_not_sent(happen: Happen) -> None:
    with session_scope() as db:
        happen(db, 0, clip([thing("bear")]), days_ago=1)
        assert titles(db) == []
        assert db.scalars(select(Event.important)).one()


def test_bear_alerts_and_its_cooldown(happen: Happen) -> None:
    with session_scope() as db:
        bear = happen(db, 0, clip([thing("bear")]))
        happen(db, 5, clip([thing("bear")]))
        happen(db, 50, clip([thing("bear", 0.2)]))
        assert titles(db) == ["Bear at Porch"]
        assert (bear.category, alerts.notifications(db, 1)[0].priority) == ("wildlife", "urgent")


def test_snow_alerts_when_it_starts_not_every_clip(happen: Happen) -> None:
    snow = "a photo of a yard and driveway covered in snow"
    with session_scope() as db:
        db.scalars(select(Watch).where(Watch.kind == "scene")).one().cooldown_minutes = 0
        for minutes in (0, 10, 20):
            happen(db, minutes, clip([], [], scene=snow))
        assert titles(db) == ["Snow on the ground at Porch"]
        happen(db, 30, clip([], [], scene="a photo of a driveway at night"))
        happen(db, 40, clip([], [], scene=snow))
        assert titles(db) == ["Snow on the ground at Porch"] * 2


def test_old_snow_does_not_use_up_the_alert(happen: Happen) -> None:
    snow = "a photo of a yard and driveway covered in snow"
    with session_scope() as db:
        happen(db, 0, clip([], [], scene=snow), days_ago=1)
        happen(db, 0, clip([], [], scene=snow))
        assert titles(db) == ["Snow on the ground at Porch"]


def test_a_likely_accident_is_told_right_after_a_possible_one(
    happen: Happen, pipeline: Pipeline
) -> None:
    with session_scope() as db:
        for minutes, sure in ((0, "possible"), (2, "likely")):
            event = happen(db, minutes, clip([thing("person")]))
            said = Description(summary="A fall.", incident=sure, incident_reason="A fall.")
            pipeline.described(db, event, said, "test")
        assert titles(db) == ["Please check this clip at Porch", "Accident or damage at Porch"]


def test_an_incident_is_told_after_the_description(happen: Happen, pipeline: Pipeline) -> None:
    with session_scope() as db:
        event = happen(db, 0, clip([thing("person")]))
        assert titles(db) == []
        fell = Description(
            summary="A person falls.", incident="likely", incident_reason="They fall on the steps."
        )
        pipeline.described(db, event, fell, "test")
        assert titles(db) == ["Accident or damage at Porch"]
        assert (event.category, event.important) == ("incident", True)
        calm = Description(summary="A person walks.", incident="none", incident_reason="")
        pipeline.described(db, event, calm, "test")
        assert event.category == "person"


def test_one_tag_teaches_the_car_and_spares_the_others(
    happen: Happen, config: Settings, archive: Archive
) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        both = [vehicle("alfa"), vehicle("other", x=450)]
        first = happen(db, 0, clip(both, both))
        later = happen(db, 20, clip([vehicle("other", x=300)]))
        event = ev.get_event(db, first.uuid, full=True)
        assert event
        frame = event.frames[0]
        alfa = min(frame.detections, key=lambda d: d.x)
        n = teach.teach(db, archive, config, her, alfa, frame, positive=True)
        assert n == 2
        assert people.example_counts(db)[her.id] == (1, 1)
        db.expire_all()
        assert (first.category, later.category) == ("known", "quiet")
        person = happen(db, 30, clip([thing("person")]))
        d = db.scalars(select(Detection).where(Detection.event_id == person.id)).one()
        with pytest.raises(teach.CannotTeach):
            teach.teach(db, archive, config, her, d, frame, positive=True)


def test_known_vehicles_teach_each_other(database: None) -> None:
    with session_scope() as db:
        for name in ("alfa", "other"):
            s = Subject(name=name, kind="vehicle")
            db.add(s)
            db.flush()
            v = vehicle(name)
            values = {"subject_id": s.id, "positive": True, "detection_uuid": uuid4()}
            db.add(people.SubjectExample(**values, embedding=v.embedding, color=v.color))
        db.flush()
        assert all(m.trained for m in people.load_known(db).vehicles)


def test_retention_keeps_what_matters(happen: Happen, config: Settings, archive: Archive) -> None:
    with session_scope() as db:
        old = {
            "routine": happen(db, 0, clip([], []), days_ago=20),
            "bear": happen(db, 1, clip([thing("bear")]), days_ago=20),
            "starred": happen(db, 2, clip([], []), days_ago=800),
        }
        old["starred"].starred = True
        for event in old.values():
            event.clip_path, event.clip_bytes = f"clips/{event.uuid}.mp4", 10
            archive.write(event.clip_path, b"0123456789")
        db.flush()
        assert apply_retention(db, config, archive, datetime.now(UTC)) == 10
        kept = {name for name, e in old.items() if e.clip_path}
        assert kept == {"bear", "starred"}
        routine = ev.get_event(db, old["routine"].uuid, full=True)
        assert routine
        assert [f.path is not None for f in routine.frames].count(True) == 1

        full = config.model_copy(update={"archive_max_gb": 0.0})
        apply_retention(db, full, archive, datetime.now(UTC))
        assert old["bear"].clip_path
        assert old["starred"].clip_path


def test_an_old_clip_downloaded_ahead_of_its_analysis_is_kept(
    config: Settings, archive: Archive
) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        waiting = Event(
            camera=camera,
            kind="motion",
            occurred_at=datetime.now(UTC) - timedelta(days=100),
            clip_path="clips/waiting.mp4",
            clip_bytes=10,
        )
        db.add(waiting)
        archive.write("clips/waiting.mp4", b"0123456789")
        db.flush()
        full = config.model_copy(update={"archive_max_gb": 0.0})
        assert apply_retention(db, full, archive, datetime.now(UTC)) == 0
    assert archive.path("clips/waiting.mp4").is_file()


@pytest.mark.parametrize(
    ("days_ago", "seen", "quiet_too", "described"),
    [
        (0, [], False, True),  # new: always
        (30, [], False, False),  # old, nothing in it
        (30, [thing("backpack")], False, False),
        (30, [thing("person")], False, True),
        (30, [vehicle()], False, True),
        (30, [thing("deer")], False, True),
        (30, [], True, True),  # BACKFILL_DESCRIBE_QUIET
    ],
)
def test_old_clips_with_nothing_in_them_are_not_described(
    happen: Happen,
    config: Settings,
    days_ago: int,
    seen: list[Any],
    quiet_too: bool,
    described: bool,
) -> None:
    config.vlm_url, config.vlm_model = "http://vlm.test", "vision"
    config.backfill_describe_quiet = quiet_too
    with session_scope() as db:
        event = happen(db, 0, clip(seen), days_ago=days_ago)
        assert event.describe_status == ("pending" if described else "none")


def test_faces_of_strangers_go_with_their_clip(
    happen: Happen, config: Settings, archive: Archive
) -> None:
    with session_scope() as db:
        guest = thing("person")
        guest.face = direction("guest")
        for days in (20, 0):
            event = happen(db, 0, clip([guest]), days_ago=days)
            event.clip_path = f"clips/{days}.mp4"
        db.flush()
        apply_retention(db, config, archive, datetime.now(UTC))
        faces = db.scalars(select(Detection.face).order_by(Detection.id)).all()
        assert [f is not None for f in faces] == [False, True]


def test_the_queue_gives_each_event_to_one_worker(database: None) -> None:
    now = datetime.now(UTC)
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        assert ev.add_event(db, camera.id, 11, "motion", now)
        assert ev.add_event(db, camera.id, 11, "motion", now, "A car arrives") is None
    with session_scope() as one, session_scope() as two:
        mine = ev.claim_next(one, now + timedelta(minutes=1), timedelta(minutes=10))
        assert mine
        assert mine.ring_description == "A car arrives"
        assert ev.claim_next(two, now + timedelta(minutes=1), timedelta(minutes=10)) is None


def test_new_clips_go_first_then_old_ones_newest_first(database: None) -> None:
    now = datetime.now(UTC)
    ages = {1: 30, 2: 600, 3: 90, 4: 200, 5: 10, 6: 700}  # ring event: minutes ago
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        for ring_id, age in ages.items():
            ev.add_event(db, camera.id, ring_id, "motion", now - timedelta(minutes=age))
        db.execute(text("UPDATE events SET clip_path = 'clips/6.mp4' WHERE ring_event_id = 6"))
    hold, later = timedelta(minutes=10), now + timedelta(minutes=1)
    with session_scope() as db:
        taken = [ev.claim_next(db, later, hold) for _ in ages]
        # The old ones only once the backfill downloaded their clip.
        assert [e.ring_event_id for e in taken if e] == [3, 1, 5, 6]
        fetched = [ev.claim_backfill(db, later, hold) for _ in ages]
        assert [e.ring_event_id for e in fetched if e] == [4, 2]


def test_both_ends_of_the_queue_use_its_index(database: None) -> None:
    """At a year's size, as the server plans it: on a near-empty table any index will do."""
    with get_engine().begin() as conn:
        conn.execute(text("INSERT INTO cameras (name) VALUES ('Queue load')"))
        conn.execute(
            text(
                "INSERT INTO events (camera_id, kind, occurred_at, status, clip_path)"
                " SELECT c.id, 'motion', now() - n * interval '30 minutes', 'done',"
                " CASE WHEN n % 2 = 0 THEN 'clips/' || n || '.mp4' END"
                " FROM cameras c, generate_series(1, 20000) n WHERE c.name = 'Queue load'"
            )
        )
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text("VACUUM ANALYZE events"))
    asked: list[tuple[str, Any]] = []

    def note(_c: object, _cur: object, sql: str, args: object, *_: object) -> None:
        asked.append((sql, args))

    with session_scope() as db:
        sa_event.listen(get_engine(), "before_cursor_execute", note)
        try:
            assert ev.claim_next(db, datetime.now(UTC), timedelta(minutes=1)) is None
            assert ev.claim_backfill(db, datetime.now(UTC), timedelta(minutes=1)) is None
        finally:
            sa_event.remove(get_engine(), "before_cursor_execute", note)
        plans = [
            "\n".join(db.connection().exec_driver_sql("EXPLAIN " + sql, args).scalars())
            for sql, args in asked
        ]
    assert len(plans) == 3  # new, old with their clip, old still at Ring
    for plan, index in zip(plans, ["queue", "fetched", "queue"], strict=True):
        assert f"ix_events_{index}" in plan, plan
        assert "Sort" not in plan, plan


OLD = datetime(2023, 9, 18, 22, 33, tzinfo=UTC)


def past(db: Session) -> list[tuple[datetime, datetime | None, int | None, int | None]]:
    rows = db.scalars(select(Visit).where(Visit.from_history).order_by(Visit.arrived_at))
    return [(v.arrived_at, v.departed_at, v.arrival_event_id, v.departure_event_id) for v in rows]


def test_an_old_clip_is_a_closed_past_visit_and_no_live_one(
    happen: Happen, pipeline: Pipeline
) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        here = clip([vehicle(subject=her.id)], [vehicle(subject=her.id)])
        old = happen(db, 0, here, at=OLD)
        visit = db.scalars(select(Visit)).one()
        assert past(db) == [(OLD, OLD, old.id, None)]
        assert (visit.payment_due, visit.paid_at, visit.amount) == (False, None, Decimal("150"))
        assert not people.open_visits(db)
        assert titles(db) == []
        happen(db, 0, here)
        assert people.open_visits(db)[0].arrived_at > datetime.now(UTC) - timedelta(hours=3)
        assert titles(db) == ["Housekeeper arrived at Porch"]


def test_old_clips_twenty_minutes_apart_are_one_past_visit(happen: Happen) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        here = clip([vehicle(subject=her.id)])
        later = happen(db, 0, here, at=OLD + timedelta(minutes=20))
        first = happen(db, 0, here, at=OLD)  # the history is read newest first
        assert past(db) == [(OLD, OLD + timedelta(minutes=20), first.id, later.id)]


def test_an_old_clip_during_an_open_visit_changes_nothing(
    happen: Happen, pipeline: Pipeline
) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        porch = ev.upsert_camera(db, 1, "Porch")
        pipeline.look(
            db, her, porch.id, Look(datetime.now(UTC) - timedelta(hours=5), True, True), None
        )
        visit = people.open_visits(db)[0]
        before = (visit.arrived_at, visit.last_seen_at, visit.parked, visit.misses)
        happen(db, -70, clip([vehicle(subject=her.id)], [], []))  # four hours ago
        assert db.scalars(select(Visit)).one() is visit
        assert (visit.arrived_at, visit.last_seen_at, visit.parked, visit.misses) == before


def test_rebuilding_past_visits_twice_gives_the_same_rows(happen: Happen, config: Settings) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        here = clip([vehicle(subject=her.id)])
        for at in (OLD, OLD + timedelta(minutes=30), OLD + timedelta(days=7)):
            happen(db, 0, here, at=at)
        first = db.scalars(select(Visit).order_by(Visit.arrived_at)).first()
        assert first
        first.paid_at, first.payment_due = OLD + timedelta(days=1), True
        db.execute(
            text("DELETE FROM visits WHERE arrived_at > :at"), {"at": OLD + timedelta(days=1)}
        )
        before = past(db)
        assert past_visits.rebuild(db, Rules.of(config)) == 2
        rebuilt = past(db)
        assert past_visits.rebuild(db, Rules.of(config)) == 2
        assert past(db) == rebuilt
        assert rebuilt[0] == before[0]
        assert len(rebuilt) == 2
        assert db.scalars(select(Visit).where(Visit.paid_at.is_not(None))).one().arrived_at == OLD


def test_the_owner_can_rebuild_past_visits_from_the_clips(
    happen: Happen, monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        happen(db, 0, clip([vehicle(subject=her.id)]), at=OLD)
        db.execute(text("DELETE FROM visits"))
    for _ in range(2):
        monkeypatch.setattr("sys.argv", ["ringd", "visits", "--rebuild"])
        cli.main()
        with session_scope() as db:
            assert [(a, d) for a, d, _, _ in past(db)] == [(OLD, OLD)]


def test_an_old_clip_does_not_move_todays_visit(happen: Happen) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        happen(db, 0, clip([vehicle(subject=her.id)], [vehicle(subject=her.id)]))
        visit = people.open_visits(db)[0]
        before = (visit.arrived_at, visit.last_seen_at, visit.parked, visit.misses)
        happen(db, 0, clip([], []), days_ago=1)
        happen(db, 0, clip([vehicle(subject=her.id)], [], []), days_ago=1)
        assert db.scalars(select(Visit).where(~Visit.from_history)).one() is visit
        assert visit.departed_at is None
        assert (visit.arrived_at, visit.last_seen_at, visit.parked, visit.misses) == before
        assert len(past(db)) == 1


def test_an_old_clip_between_new_ones_keeps_the_cooldown(happen: Happen) -> None:
    with session_scope() as db:
        happen(db, 0, clip([thing("bear")]))
        happen(db, 0, clip([thing("bear")]), days_ago=10)
        happen(db, 5, clip([thing("bear")]))
        assert titles(db) == ["Bear at Porch"]


def test_search_finds_words_and_looks(happen: Happen) -> None:
    with session_scope() as db:
        a = happen(db, 0, clip([], scene="ladder"))
        b = happen(db, 5, clip([], scene="porch"))
        b.summary = "Someone carries a 100% steel ladder."
        db.flush()
        hits = ev.search(db, "ladder", direction("ladder"), ev.EventFilter(), 10, 0.22)
        assert [e.id for e, _ in hits] == [b.id, a.id]
        assert ev.search(db, "100%", direction("zzz"), ev.EventFilter(), 10, 0.22)[0][0].id == b.id
        assert not ev.search(db, "_", direction("zzz"), ev.EventFilter(), 10, 0.22)


def test_search_knows_labels_names_and_alerts(happen: Happen) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        bear = happen(db, 0, clip([thing("bear")]))
        car = happen(db, 5, clip([vehicle(subject=her.id)]))
        crowd = happen(db, 9, clip([thing("person")]))

        def ids(words: str) -> list[int]:
            hits = ev.search(db, words, direction("zzz"), ev.EventFilter(), 10, 0.22)
            return [e.id for e, _ in hits]

        assert (ids("bears"), ids("housekeeper"), ids("people")) == (
            [bear.id],
            [car.id],
            [crowd.id],
        )
        assert bear.alerts == ["Bear"]


def test_a_thing_is_found_by_its_crop(happen: Happen) -> None:
    with session_scope() as db:
        event = happen(db, 0, clip([thing("person")]))
        hits = ev.search(db, "ladder", direction("person"), ev.EventFilter(), 10, 0.22)
        assert [e.id for e, _ in hits] == [event.id]


def test_search_and_similar_reach_past_the_nearest_few(happen: Happen) -> None:
    with session_scope() as db:
        recent = happen(db, 0, clip([], scene="ladder"))
        long_ago = recent.occurred_at - timedelta(days=60)
        old = [
            Event(camera_id=recent.camera_id, kind="motion", occurred_at=long_ago, status="done")
            for _ in range(60)
        ]
        db.add_all(old)
        db.flush()
        size = {"t_s": 0, "width": 1, "height": 1}
        frames = [Frame(event_id=e.id, embedding=direction("ladder"), **size) for e in old]
        db.add_all(frames)
        db.flush()
        box = {"label": "car", "score": 1, "x": 0, "y": 0, "w": 1, "h": 1}
        crops = [
            Detection(event_id=f.event_id, frame_id=f.id, embedding=direction("car"), **box)
            for f in frames
        ]
        db.add_all(crops)
        db.flush()
        last_week = ev.EventFilter(since=datetime.now(UTC) - timedelta(days=7))
        hits = ev.search(db, "xyz", direction("ladder"), last_week, 2, 0.22)
        assert [e.id for e, _ in hits] == [recent.id]
        db.execute(text("SET LOCAL enable_seqscan = off"))
        db.execute(text("SET LOCAL enable_sort = off"))
        assert len(ev.similar(db, crops[0], 50)) == 50


def test_look_with_no_event(happen: Happen, pipeline: Pipeline) -> None:
    with session_scope() as db:
        her = housekeeper(db)
        camera = ev.upsert_camera(db, 1, "Porch")
        pipeline.look(db, her, camera.id, Look(datetime.now(UTC), True, True), None)
        assert titles(db) == ["Housekeeper arrived at Porch"]


def test_vectors_are_stored(happen: Happen) -> None:
    with session_scope() as db:
        event = happen(db, 0, clip([], scene="porch"))
        stored = db.scalars(select(Frame.embedding).where(Frame.event_id == event.id)).one()
        assert np.allclose(np.asarray(stored), direction("porch"), atol=1e-5)
