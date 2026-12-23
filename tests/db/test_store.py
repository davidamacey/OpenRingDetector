"""The queries behind descriptions, summaries and search."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ring_detector.db import events as ev
from ring_detector.db import people, summaries
from ring_detector.db.models import Event, Subject, Summary, Visit
from ring_detector.db.session import session_scope

from .conftest import clip, direction, thing

pytestmark = pytest.mark.db

Happen = Callable[..., Event]
NOON = datetime(2026, 1, 10, 12, tzinfo=UTC)


def day_row(day: int) -> dict[str, object]:
    start = datetime(2026, 1, day, 5, tzinfo=UTC)
    return {"day": date(2026, 1, day), "starts_at": start, "ends_at": start + timedelta(days=1)}


def visit_row(db: Session, arrived: datetime, name: str = "Cleaner") -> Visit:
    camera = ev.upsert_camera(db, 1, "Porch")
    subject = Subject(name=name, kind="person")
    db.add(subject)
    db.flush()
    visit = Visit(
        subject_id=subject.id, camera_id=camera.id, arrived_at=arrived, last_seen_at=arrived
    )
    db.add(visit)
    db.flush()
    return visit


def test_search_finds_words_in_another_form(happen: Happen) -> None:
    with session_scope() as db:
        boxes = happen(db, 0, clip([thing("person")]))
        boxes.summary = "A person carries two boxes"
        rings = happen(db, 10, clip([thing("person")]))
        rings.ring_description = "Someone walks a dog."
        db.flush()

        def found(words: str) -> list[int]:
            hits = ev.search(db, words, direction("zzz"), ev.EventFilter(), 10, 1.1)
            return [event.id for event, _ in hits]

        assert found("carrying boxes") == [boxes.id]
        assert found("walking dogs") == [rings.id]
        assert found("boxes -carrying") == []


def test_search_lists_descriptions_and_labels_newest_first(happen: Happen) -> None:
    with session_scope() as db:
        happen(db, 0, clip([thing("person")]))
        said = happen(db, 10, clip([thing("dog")]))
        said.summary = "A person waves."
        newer = happen(db, 20, clip([thing("person")]))
        db.flush()
        hits = ev.search(db, "person", direction("zzz"), ev.EventFilter(), 2, 1.1)
        assert [event.id for event, _ in hits] == [newer.id, said.id]


def test_a_summary_is_for_a_day_or_a_visit(database: None) -> None:
    times = {"starts_at": NOON, "ends_at": NOON + timedelta(hours=1)}
    with pytest.raises(IntegrityError, match="ck_summaries_day_or_visit"), session_scope() as db:
        summaries.add(db, [{**times, "day": None, "visit_id": None}])
    with pytest.raises(IntegrityError, match="ck_summaries_day_or_visit"), session_scope() as db:
        visit = visit_row(db, NOON)
        summaries.add(db, [{**times, "day": date(2026, 1, 10), "visit_id": visit.id}])


def test_adding_a_summary_twice_keeps_the_first(database: None) -> None:
    with session_scope() as db:
        summaries.add(db, [day_row(1)])
        summaries.add(db, [day_row(1), day_row(2)])
        summaries.add(db, [])
        rows = db.scalars(select(Summary)).all()
        assert sorted(r.day for r in rows if r.day) == [date(2026, 1, 1), date(2026, 1, 2)]
        assert {(r.status, r.facts, r.attempts, r.text) for r in rows} == {("pending", "", 0, None)}


def test_a_visit_loads_with_its_summary_and_takes_it_along(database: None) -> None:
    with session_scope() as db:
        visit = visit_row(db, NOON)
        summaries.add(
            db, [{"visit_id": visit.id, "starts_at": NOON, "ends_at": NOON + timedelta(hours=1)}]
        )
    with session_scope() as db:
        (listed,) = people.visits(db)
        assert listed.summary is not None and listed.summary.day is None
        (waiting,) = summaries.pending(db, 5)
        assert waiting.visit is not None and waiting.visit.subject.name == "Cleaner"
        db.delete(listed)
        db.flush()
        db.expire_all()
        assert db.scalars(select(Summary)).all() == []


def test_reopen_touches_only_the_rows_that_cover_the_moment(database: None) -> None:
    with session_scope() as db:
        visit = visit_row(db, NOON)
        summaries.add(db, [day_row(9), day_row(10), day_row(11)])
        summaries.add(
            db, [{"visit_id": visit.id, "starts_at": NOON, "ends_at": NOON + timedelta(hours=1)}]
        )
        for row in db.scalars(select(Summary)):
            row.status, row.attempts, row.text = "done", 3, "Old."

    def reopened(at: datetime) -> list[str]:
        with session_scope() as db:
            summaries.reopen(db, at)
        with session_scope() as db:
            rows = list(db.scalars(select(Summary).order_by(Summary.id)))
            names = [str(r.day or "visit") for r in rows if r.status == "pending"]
            assert all(r.attempts == (0 if r.status == "pending" else 3) for r in rows)
            assert {r.text for r in rows} == {"Old."}
            for row in rows:
                row.status, row.attempts = "done", 3
            return names

    assert reopened(NOON) == ["2026-01-10", "visit"]
    assert reopened(NOON + timedelta(hours=1)) == ["2026-01-10"]  # the end is not included
    assert reopened(datetime(2026, 1, 11, 5, tzinfo=UTC)) == ["2026-01-11"]  # the start is


def test_days_are_listed_newest_first_without_visits(database: None) -> None:
    with session_scope() as db:
        assert summaries.latest_day(db) is None
        visit = visit_row(db, NOON)
        summaries.add(db, [day_row(3), day_row(1), day_row(2), day_row(4)])
        summaries.add(
            db, [{"visit_id": visit.id, "starts_at": NOON, "ends_at": NOON + timedelta(hours=1)}]
        )
        listed = summaries.days(db, date(2026, 1, 2), date(2026, 1, 3))
        assert [r.day for r in listed] == [date(2026, 1, 3), date(2026, 1, 2)]
        latest = summaries.latest_day(db)
        assert latest is not None and latest.day == date(2026, 1, 4)


def test_a_day_with_waiting_clips_is_not_next_to_write(happen: Happen) -> None:
    now = datetime.now(UTC)
    with session_scope() as db:
        event = happen(db, 0, clip([thing("person")]))
        start = event.occurred_at - timedelta(hours=1)
        earlier = {"starts_at": start - timedelta(days=1), "ends_at": start}
        summaries.add(
            db,
            [
                {"day": date(2026, 1, 1), **earlier},
                {"day": date(2026, 1, 2), "starts_at": start, "ends_at": now},
                # Not over yet.
                {"day": date(2026, 1, 3), "starts_at": now, "ends_at": now + timedelta(hours=1)},
            ],
        )

        def next_day() -> date | None:
            db.flush()
            row = summaries.next_to_write(db)
            return row.day if row else None

        event.status, event.describe_status = "pending", "none"
        assert next_day() == date(2026, 1, 1)
        event.status, event.describe_status = "done", "pending"
        assert next_day() == date(2026, 1, 1)
        event.describe_status = "done"
        assert next_day() == date(2026, 1, 2)
        for row in db.scalars(select(Summary).where(Summary.day < date(2026, 1, 3))):
            row.status = "done"
        assert next_day() is None


def test_visits_between(database: None) -> None:
    with session_scope() as db:
        visit_row(db, NOON + timedelta(hours=2), "Gardener")
        visit_row(db, NOON)
        visit_row(db, NOON + timedelta(days=1), "Guest")
        found = summaries.visits_between(db, NOON, NOON + timedelta(days=1))
        assert [v.subject.name for v in found] == ["Cleaner", "Gardener"]
