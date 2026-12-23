"""Migrations, and that each frequent query uses its index."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, select, text

from alembic import command
from ring_detector.db import (
    actions,
    activity,
    alerts,
    llm,
    people,
    stays,
    summaries,
    wildlife,
    zones,
)
from ring_detector.db import events as ev
from ring_detector.db import snow as db_snow
from ring_detector.db.migrate import migrate
from ring_detector.db.models import Detection, Event, Visit, Watch
from ring_detector.db.session import get_engine, session_scope
from tests.conftest import recreate_database

from .conftest import direction

pytestmark = pytest.mark.db
ALEMBIC = Config("alembic.ini")


def test_one_head() -> None:
    assert len(ScriptDirectory.from_config(ALEMBIC).get_heads()) == 1


def test_models_and_migrations_agree(database: None) -> None:
    command.check(ALEMBIC)


def test_visits_kept_before_notes_get_empty_ones(database: None) -> None:
    command.downgrade(ALEMBIC, "0105")
    try:
        with get_engine().begin() as conn:
            for sql in (
                "INSERT INTO cameras (name) VALUES ('Porch')",
                "INSERT INTO subjects (name, kind) VALUES ('Housekeeper', 'vehicle')",
                (
                    "INSERT INTO visits (subject_id, camera_id, arrived_at, last_seen_at)"
                    " SELECT s.id, c.id, now(), now() FROM subjects s, cameras c"
                ),
            ):
                conn.execute(text(sql))
        for _ in range(2):
            command.upgrade(ALEMBIC, "head")
            command.check(ALEMBIC)
            with get_engine().connect() as conn:
                assert conn.scalar(text("SELECT notes FROM visits")) == ""
            command.downgrade(ALEMBIC, "0105")
    finally:
        command.upgrade(ALEMBIC, "head")


def test_down_and_up_again(database: None) -> None:
    command.downgrade(ALEMBIC, "base")
    assert inspect(get_engine()).get_table_names() == ["alembic_version"]
    migrate()
    migrate()
    with session_scope() as db:
        assert len(db.scalars(select(Watch)).all()) == 6


def test_a_database_with_rows_gets_the_summaries_and_back(database: None) -> None:
    command.downgrade(ALEMBIC, "0100")
    try:
        with get_engine().begin() as conn:
            for sql in (
                "INSERT INTO cameras (name) VALUES ('Porch')",
                (
                    "INSERT INTO events (camera_id, kind, occurred_at, summary, ring_description)"
                    " SELECT id, 'motion', now(), 'A person carries two boxes', 'A dog barks'"
                    " FROM cameras"
                ),
                (
                    "INSERT INTO notifications (channel, title, body, dedupe_key)"
                    " VALUES ('ntfy', 't', 'b', 'k')"
                ),
            ):
                conn.execute(text(sql))
        for _ in range(2):
            command.upgrade(ALEMBIC, "head")
            command.check(ALEMBIC)
            with get_engine().connect() as conn:
                found = conn.scalar(
                    text(
                        "SELECT count(*) FROM events WHERE words @@"
                        " websearch_to_tsquery('english', 'carrying a box, dogs barking')"
                    )
                )
                assert found == 1
                assert conn.scalar(text("SELECT replaces FROM notifications")) is None
            command.downgrade(ALEMBIC, "0100")
            assert "summaries" not in inspect(get_engine()).get_table_names()
    finally:
        command.upgrade(ALEMBIC, "head")


def test_visits_kept_before_the_past_ones_are_live_ones(database: None) -> None:
    command.downgrade(ALEMBIC, "0101")
    try:
        with get_engine().begin() as conn:
            for sql in (
                "INSERT INTO cameras (name) VALUES ('Porch')",
                "INSERT INTO subjects (name, kind) VALUES ('Housekeeper', 'vehicle')",
                (
                    "INSERT INTO visits (subject_id, camera_id, arrived_at, last_seen_at)"
                    " SELECT s.id, c.id, now(), now() FROM subjects s, cameras c"
                ),
            ):
                conn.execute(text(sql))
        for _ in range(2):
            command.upgrade(ALEMBIC, "head")
            with get_engine().connect() as conn:
                assert conn.scalar(text("SELECT from_history FROM visits")) is False
            command.downgrade(ALEMBIC, "0101")
    finally:
        command.upgrade(ALEMBIC, "head")


def test_a_v2_database_is_set_aside_with_its_rows(database: None) -> None:
    recreate_database()
    with get_engine().begin() as conn:
        for sql in (
            "CREATE TABLE visit_events (id int, name text)",
            "INSERT INTO visit_events VALUES (1, 'cleaner')",
            "CREATE TABLE detections (id int)",
            'CREATE TABLE "references" (id int)',
            "CREATE TABLE alembic_version (version_num varchar(32))",
            "INSERT INTO alembic_version VALUES ('004')",
        ):
            conn.execute(text(sql))
    migrate()
    with get_engine().connect() as conn:
        assert conn.scalar(text("SELECT name FROM v2.visit_events")) == "cleaner"
        assert conn.scalar(text("SELECT count(*) FROM detections")) == 0


def plan(run: Callable[..., object], *, forced: bool = True, match: str = "") -> str:
    """The plan of the first query of a table that `run` sends, or of the first that has `match`.

    Forced: with sequential scans and sorts discouraged, as the tables here are nearly empty.
    """
    from sqlalchemy import event

    seen: list[tuple[str, object]] = []

    def note(_c: object, _cur: object, sql: str, args: object, *_: object) -> None:
        if sql.lstrip().upper().startswith(("SELECT", "UPDATE", "DELETE")):
            seen.append((sql, args))

    engine = get_engine()
    event.listen(engine, "before_cursor_execute", note)
    try:
        with session_scope() as db:
            run(db)
    finally:
        event.remove(engine, "before_cursor_execute", note)
    tables = (
        "events",
        "frames",
        "visits",
        "summaries",
        "notifications",
        "action_tokens",
        "stays",
        "snow_pictures",
        "zones",
    )
    sql, args = next(
        s for s in seen if (match in s[0] if match else any(t in s[0] for t in tables))
    )
    with engine.connect() as conn:
        if forced:
            conn.exec_driver_sql("SET enable_seqscan = off")
            conn.exec_driver_sql("SET enable_sort = off")
        rows = conn.exec_driver_sql("EXPLAIN " + sql, args)  # type: ignore[call-overload]
        return "\n".join(r[0] for r in rows)


NOW = datetime.now(UTC)
QUERIES: dict[str, tuple[Callable[..., object], str]] = {
    "timeline": (lambda db: ev.page(db, ev.EventFilter(), None, 30), "ix_events_occurred_at_id"),
    "category": (
        lambda db: ev.page(db, ev.EventFilter(category="wildlife"), None, 30),
        "ix_events_category_occurred_at_id",
    ),
    "claim": (lambda db: ev.claim_next(db, NOW, timedelta(minutes=1)), "ix_events_queue"),
    "claim old": (
        lambda db: ev.claim_backfill(db, NOW, timedelta(minutes=1)),
        "ix_events_queue",
    ),
    "fetched ahead": (lambda db: ev.fetched_ahead(db, NOW), "ix_events_fetched"),
    "oldest unlisted": (lambda db: ev.oldest_unlisted(db), "ix_events_queue"),
    "release parked": (lambda db: ev.release_parked(db, NOW), "ix_events_queue"),
    "release sample": (
        lambda db: ev.release_sample(db, NOW, 10, "America/New_York"),
        "ix_events_queue",
    ),
    "backlog start": (lambda db: ev.backlog(db, NOW), "ix_events_queue"),
    "due soon": (lambda db: ev.due_count(db, NOW), "ix_events_queue"),
    "describe": (lambda db: ev.next_to_describe(db, NOW), "ix_events_describe_queue"),
    "recent descriptions": (lambda db: llm.recent(db, 5), "ix_events_described"),
    "notable": (lambda db: ev.notable(db, 12, NOW - timedelta(days=7)), "ix_events_notable"),
    "camera pictures": (lambda db: ev.latest_pictures(db), "ix_events_camera_pictured"),
    "footage": (lambda db: ev.oldest_footage(db, 10), "ix_events_footage"),
    "visits": (lambda db: people.visits(db), "ix_visits_arrived_at_id"),
    "open visit": (lambda db: people.open_visit(db, 1), "visits_.*subject"),
    "visits up to a time": (
        lambda db: people.visits(db, until=NOW, paid=True),
        "ix_visits_arrived_at_id",
    ),
    "visit before and after": (
        lambda db: people.neighbour_visits(db, Visit(id=1, subject_id=1, arrived_at=NOW)),
        "ix_visits_subject_id_arrived_at",
    ),
    "clips of a visit": (
        lambda db: ev.clips_between(db, 1, 1, NOW - timedelta(hours=2), NOW, 201),
        # A home has a camera or two, so the camera is a filter within the visit's hours.
        "ix_events_occurred_at_id",
    ),
    "visits going on in a clip": (
        lambda db: people.visits_of_at(db, [1, 2], NOW),
        "visits_.*subject|ix_visits_arrived_at_id",
    ),
    "clips beside a clip": (
        lambda db: ev.neighbours(
            db, Event(id=1, occurred_at=NOW), NOW - timedelta(days=1), NOW + timedelta(days=1)
        ),
        "ix_events_occurred_at_id",
    ),
    "last visit of each subject": (
        lambda db: people.last_visits(db),
        "ix_visits_subject_id_arrived_at",
    ),
    "visits of each subject this week": (
        lambda db: people.visits_by_subject(db, NOW - timedelta(days=7)),
        "ix_visits_arrived_at_id",
    ),
    "not named lately": (
        lambda db: people.unnamed(db, "vehicle", NOW - timedelta(days=30), 200),
        "ix_events_occurred_at_id",
    ),
    "clips to review": (
        lambda db: people.vehicle_clips(db, NOW - timedelta(days=30), None, 101),
        "ix_events_occurred_at_id",
    ),
    "vehicles of the clips to review": (
        lambda db: people.clip_vehicles(db, [1, 2]),
        "ix_detections_event_id",
    ),
    "frames by key": (lambda db: ev.frame_uuids(db, [1, 2]), "pk_frames"),
    "pictures of a clip": (lambda db: ev.stored_frames(db, 1), "ix_frames_event_id"),
    "areas of a camera": (lambda db: zones.of_camera(db, 1), "ix_zones_camera_id_id"),
    "visits of a subject": (lambda db: people.subject_visits(db, 1), "visits_.*subject"),
    "clips of a subject": (
        lambda db: people.sightings(db, 1, NOW),
        "ix_detections_subject_id_event_id",
    ),
    "visit of a time": (lambda db: people.visit_at(db, 1, NOW), "ix_visits_subject_id_arrived_at"),
    "visit totals": (lambda db: people.visit_totals(db, 1, NOW, NOW), "visits_.*subject"),
    "visits of a subject by day": (
        lambda db: people.visits_per_day(db, 1, "America/New_York", NOW - timedelta(days=99)),
        "ix_visits_subject_id_arrived_at",
    ),
    "habits of a subject": (
        lambda db: people.visit_habits(db, 1, "America/New_York", NOW - timedelta(days=99)),
        "ix_visits_subject_id_arrived_at",
    ),
    "clips of a time": (
        lambda db: ev.worth_telling(db, NOW - timedelta(days=1), NOW, 120),
        "ix_events_occurred_at_id",
    ),
    "counts of a time": (
        lambda db: ev.counts_since(db, NOW - timedelta(days=1), NOW),
        "ix_events_(category_)?occurred_at_id",
    ),
    "queue descriptions": (
        lambda db: ev.queue_descriptions(db, NOW),
        "ix_events_occurred_at_id",
    ),
    "undescribed": (lambda db: ev.undescribed(db, NOW), "ix_events_occurred_at_id"),
    "describe waiting": (lambda db: ev.describe_waiting(db), "ix_events_describe_queue"),
    "day list": (
        lambda db: summaries.days(db, date(2026, 1, 1), date(2026, 1, 31)),
        "uq_summaries_day",
    ),
    "latest day": (lambda db: summaries.latest_day(db), "uq_summaries_day"),
    "reopen": (lambda db: summaries.reopen(db, NOW), "ix_summaries_ends_at"),
    "pending summaries": (lambda db: summaries.pending(db, 20), "ix_summaries_queue"),
    "next summary": (lambda db: summaries.next_to_write(db), "ix_summaries_queue"),
    "visits of a time": (
        lambda db: summaries.visits_between(db, NOW - timedelta(days=1), NOW),
        "ix_visits_arrived_at_id",
    ),
    "last clip before a day": (
        lambda db: ev.page(db, ev.EventFilter(until=NOW), None, 1),
        "ix_events_occurred_at_id",
    ),
    "first clip after a day": (
        lambda db: activity.clip_from(db, NOW),
        "ix_events_occurred_at_id",
    ),
    "visits during a day": (
        lambda db: activity.visits_during(db, NOW - timedelta(days=1), NOW),
        "ix_visits_arrived_at_id",
    ),
    "clips by day": (
        lambda db: activity.counts_by_day(db, "America/New_York", NOW - timedelta(days=9), NOW),
        "ix_events_(category_)?occurred_at_id",
    ),
    "visits by day": (
        lambda db: activity.visits_by_day(db, "America/New_York", NOW - timedelta(days=9), NOW),
        "ix_visits_arrived_at_id",
    ),
    "house state": (lambda db: stays.at(db, NOW), "ix_stays_starts_at_id"),
    "rows of a stay": (lambda db: stays.upto(db, NOW, 50), "ix_stays_starts_at_id"),
    "rows after a stay": (lambda db: stays.since(db, NOW, 2), "ix_stays_starts_at_id"),
    "paid visits of a time": (
        lambda db: stays.paid_visits(db, NOW - timedelta(days=9), NOW, 500),
        "ix_visits_arrived_at_id|ix_visits_subject_id_arrived_at",
    ),
    "stay reports": (lambda db: summaries.stay_reports(db, None, 11), "ix_summaries_stays"),
    "stay reports after one": (
        lambda db: summaries.stay_reports(db, uuid4(), 11),
        "ix_summaries_stays",
    ),
    "unsent stay reports": (lambda db: summaries.unsent_stays(db, 20), "ix_summaries_unsent"),
    "ends of stays": (
        lambda db: summaries.stay_ends(db, NOW - timedelta(days=30), NOW),
        "ix_summaries_stays",
    ),
    "wildlife of a time": (
        lambda db: wildlife.labels_between(db, NOW - timedelta(days=3), NOW, 500),
        "ix_events_wildlife",
    ),
    "open stay": (lambda db: stays.open_stay(db), "uq_stays_open"),
    "recent clips for cars": (
        lambda db: stays.car_looks(db, NOW - timedelta(days=7), 500),
        "ix_events_occurred_at_id",
    ),
    "visits after one": (lambda db: people.visits(db, after=uuid4()), "ix_visits_arrived_at_id"),
    "alerts by key": (
        lambda db: alerts.by_keys(db, ["a", "b"], NOW),
        "uq_notifications_dedupe_key",
    ),
    "used buttons past their time": (
        lambda db: actions.prune(db, NOW),
        "ix_action_tokens_expires_at",
    ),
    "visits begun in a clip": (
        lambda db: people.visits_begun_in(db, Event(id=1, occurred_at=NOW)),
        "visits_.*subject",
    ),
    "wildlife log": (
        lambda db: wildlife.best(db, "America/New_York", NOW - timedelta(days=180), NOW, 3),
        "ix_events_wildlife",
    ),
    "newest wildlife": (lambda db: wildlife.newest_before(db, NOW), "ix_events_wildlife"),
    "snow pictures": (
        lambda db: db_snow.pictures(db, date(2026, 3, 1), 31),
        "uq_snow_pictures_day",
    ),
    "similar pictures": (
        lambda db: db.execute(
            select(ev.Frame.event_id)
            .order_by(ev.Frame.embedding.cosine_distance(direction("x")))
            .limit(9)
        ).all(),
        "ix_frames_embedding_vchordrq",
    ),
}

# Each nearest-neighbour query and the vchordrq index it must use.
NEAREST: dict[str, tuple[Callable[..., object], str, str]] = {
    "search by picture, frames": (
        lambda db: ev.search(db, "x", direction("x"), ev.EventFilter(), 30, 0.5),
        "frames.embedding <=>",
        "ix_frames_embedding_vchordrq",
    ),
    "search by picture, crops": (
        lambda db: ev.search(db, "x", direction("x"), ev.EventFilter(), 30, 0.5),
        "detections.embedding <=>",
        "ix_detections_embedding_vchordrq",
    ),
    "similar crops": (
        lambda db: ev.similar(db, Detection(event_id=0, embedding=direction("x")), 12),
        "detections.embedding <=>",
        "ix_detections_embedding_vchordrq",
    ),
}


@pytest.mark.parametrize("name", QUERIES)
def test_query_uses_its_index(database: None, name: str) -> None:
    run, index = QUERIES[name]
    shown = plan(run)
    assert re.search(index, shown), shown


def test_the_backlog_counts_use_their_index(database: None) -> None:
    with session_scope() as db:
        camera = ev.upsert_camera(db, 1, "Porch")
        ev.add_event(db, camera.id, 1, "motion", NOW - timedelta(days=30))
    shown = plan(lambda db: ev.backlog(db, NOW), match="FILTER")
    assert "ix_events_created_at" in shown, shown


@pytest.mark.parametrize("name", NEAREST)
def test_nearest_neighbour_query_uses_its_vchordrq_index(database: None, name: str) -> None:
    run, match, index = NEAREST[name]
    shown = plan(run, match=match)
    assert re.search(rf"Index Scan using {index}\b", shown), shown


def test_nearest_neighbours_use_vchordrq_at_a_years_size(database: None) -> None:
    """A year of clips with their frames and crops, planned as the server would."""
    with get_engine().begin() as conn:
        conn.execute(text("SELECT setseed(0.42)"))
        for sql in (
            "INSERT INTO cameras (name) VALUES ('Porch')",
            (
                "INSERT INTO events (camera_id, kind, occurred_at, status)"
                " SELECT c.id, 'motion', now() - n * interval '30 minutes', 'done'"
                " FROM cameras c, generate_series(1, 20000) n"
            ),
            (
                "INSERT INTO frames (event_id, t_s, width, height, embedding)"
                " SELECT id, 0, 640, 360, (SELECT array_agg(random() - 0.5)"
                " FROM generate_series(1, 512) WHERE id > 0)::vector FROM events"
            ),
            (
                "INSERT INTO detections (event_id, frame_id, label, score, x, y, w, h, embedding)"
                " SELECT event_id, id, 'car', 0.9, 0.1, 0.1, 0.4, 0.4, embedding FROM frames"
            ),
        ):
            conn.execute(text(sql))
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        conn.execute(text("VACUUM ANALYZE events, frames, detections"))
    for name, (run, match, index) in NEAREST.items():
        shown = plan(run, match=match, forced=False)
        assert re.search(rf"Index Scan using {index}\b", shown), (name, shown)


def test_search_of_descriptions_uses_its_index_at_a_years_size(database: None) -> None:
    """A year of clips, planned as the server would: nothing is forced."""
    with get_engine().begin() as conn:
        conn.execute(text("INSERT INTO cameras (name) VALUES ('Porch')"))
        conn.execute(
            text(
                "INSERT INTO events (camera_id, kind, occurred_at, status, summary)"
                " SELECT c.id, 'motion', now() - n * interval '30 minutes', 'done',"
                " CASE WHEN n % 1000 = 0 THEN 'A person carries two boxes'"
                " ELSE 'A car drives past the house number ' || n END"
                " FROM cameras c, generate_series(1, 20000) n"
            )
        )
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        # As autovacuum leaves it: statistics taken, the GIN pending list merged.
        conn.execute(text("VACUUM ANALYZE events"))
    shown = plan(
        lambda db: ev.search(db, "carrying boxes", direction("x"), ev.EventFilter(), 30, 1.1),
        forced=False,
    )
    assert "ix_events_words" in shown, shown
