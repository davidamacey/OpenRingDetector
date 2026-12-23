"""Migrations, and that each frequent query uses its index."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import inspect, select, text

from alembic import command
from ring_detector.db import people
from ring_detector.db import events as ev
from ring_detector.db.migrate import migrate
from ring_detector.db.models import Watch
from ring_detector.db.session import get_engine, session_scope
from tests.conftest import recreate_database

from .conftest import direction

pytestmark = pytest.mark.db
ALEMBIC = Config("alembic.ini")


def test_one_head() -> None:
    assert len(ScriptDirectory.from_config(ALEMBIC).get_heads()) == 1


def test_models_and_migrations_agree(database: None) -> None:
    command.check(ALEMBIC)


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
                "INSERT INTO events (camera_id, kind, occurred_at, summary, ring_description)"
                " SELECT id, 'motion', now(), 'A person carries two boxes', 'A dog barks'"
                " FROM cameras",
                "INSERT INTO notifications (channel, title, body, dedupe_key)"
                " VALUES ('ntfy', 't', 'b', 'k')",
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


def plan(run: Callable[..., object]) -> str:
    """The plan of the last SELECT that `run` sends, with sequential scans discouraged."""
    from sqlalchemy import event

    seen: list[tuple[str, object]] = []

    def note(_c: object, _cur: object, sql: str, args: object, *_: object) -> None:
        if sql.lstrip().upper().startswith("SELECT"):
            seen.append((sql, args))

    engine = get_engine()
    event.listen(engine, "before_cursor_execute", note)
    try:
        with session_scope() as db:
            run(db)
    finally:
        event.remove(engine, "before_cursor_execute", note)
    sql, args = next(s for s in seen if "events" in s[0] or "frames" in s[0] or "visits" in s[0])
    with engine.connect() as conn:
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
    "describe": (lambda db: ev.next_to_describe(db, NOW), "ix_events_describe_queue"),
    "notable": (lambda db: ev.notable(db, 12), "ix_events_notable"),
    "footage": (lambda db: ev.oldest_footage(db, 10), "ix_events_footage"),
    "visits": (lambda db: people.visits(db), "ix_visits_arrived_at_id"),
    "open visit": (lambda db: people.open_visit(db, 1), "visits_.*subject"),
    "similar pictures": (
        lambda db: db.execute(
            select(ev.Frame.event_id)
            .order_by(ev.Frame.embedding.cosine_distance(direction("x")))
            .limit(9)
        ).all(),
        "ix_frames_embedding",
    ),
}


@pytest.mark.parametrize("name", QUERIES)
def test_query_uses_its_index(database: None, name: str) -> None:
    run, index = QUERIES[name]
    shown = plan(run)
    assert re.search(index, shown), shown
