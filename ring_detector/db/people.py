"""Queries on subjects (known vehicles and people), their examples and their visits."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import (
    ColumnElement,
    Row,
    Time,
    and_,
    case,
    cast,
    exists,
    func,
    or_,
    select,
    true,
    tuple_,
    update,
)
from sqlalchemy.orm import Session, joinedload

from ring_detector.db.models import Detection, Event, Frame, Subject, SubjectExample, Visit
from ring_detector.services.analysis import Known, KnownPerson
from ring_detector.services.visits import Sighting
from ring_detector.vision.subjects import VehicleMatcher, features


def subjects(db: Session) -> list[Subject]:
    return list(db.scalars(select(Subject).order_by(Subject.name)))


def get_subject(db: Session, uuid: UUID) -> Subject | None:
    return db.scalar(select(Subject).where(Subject.uuid == uuid))


def examples(db: Session, subject_id: int) -> list[SubjectExample]:
    return list(
        db.scalars(
            select(SubjectExample)
            .where(SubjectExample.subject_id == subject_id)
            .order_by(SubjectExample.id.desc())
        )
    )


def example_counts(db: Session) -> dict[int, tuple[int, int]]:
    """{subject: (positive, negative)}"""
    rows = db.execute(
        select(
            SubjectExample.subject_id,
            func.count().filter(SubjectExample.positive),
            func.count().filter(~SubjectExample.positive),
        ).group_by(SubjectExample.subject_id)
    )
    return {r[0]: (r[1], r[2]) for r in rows}


def get_example(db: Session, uuid: UUID) -> SubjectExample | None:
    return db.scalar(select(SubjectExample).where(SubjectExample.uuid == uuid))


def find_example(db: Session, subject_id: int, detection: UUID) -> SubjectExample | None:
    return db.scalar(
        select(SubjectExample).where(
            SubjectExample.subject_id == subject_id, SubjectExample.detection_uuid == detection
        )
    )


def load_known(db: Session) -> Known:
    """Trains the matchers from the examples. Takes milliseconds, so nothing is cached."""
    everyone = subjects(db)
    rows = list(db.scalars(select(SubjectExample)))
    known = Known()
    for subject in everyone:
        mine = [e for e in rows if e.subject_id == subject.id]
        positive = [np.asarray(e.embedding) for e in mine if e.positive]
        if subject.kind == "person":
            if positive:
                known.people.append(KnownPerson(subject.id, np.stack(positive)))
            continue
        if not positive and not subject.plate:
            continue
        # Another known vehicle is a ready-made "not this one".
        others = {s.id for s in everyone if s.kind == "vehicle" and s.id != subject.id}
        negative = [e for e in mine if not e.positive] + [
            e for e in rows if e.positive and e.subject_id in others
        ]
        known.vehicles.append(
            VehicleMatcher.fit(
                subject.id,
                subject.plate,
                _features([e for e in mine if e.positive]),
                _features(negative),
            )
        )
    return known


def _features(rows: list[SubjectExample]) -> np.ndarray:
    if not rows:
        return np.zeros((0, 560))
    return np.stack([features(np.asarray(e.embedding), np.asarray(e.color)) for e in rows])


def recent_vehicles(db: Session, limit: int) -> list[Detection]:
    return list(
        db.scalars(
            select(Detection)
            .where(Detection.color.is_not(None))
            .order_by(Detection.id.desc())
            .limit(limit)
        )
    )


def recent_faces(db: Session, limit: int) -> list[Detection]:
    return list(
        db.scalars(
            select(Detection)
            .where(Detection.face.is_not(None))
            .order_by(Detection.id.desc())
            .limit(limit)
        )
    )


def unnamed(
    db: Session, kind: str, since: datetime, limit: int
) -> list[tuple[Detection, UUID, datetime]]:
    """Vehicles, or faces, that are nobody known and still have their picture, newest first."""
    seen = Detection.color if kind == "vehicle" else Detection.face
    rows = db.execute(
        select(Detection, Event.uuid, Event.occurred_at)
        .join(Event, Event.id == Detection.event_id)
        .join(Frame, Frame.id == Detection.frame_id)
        .where(
            Event.occurred_at >= since,
            Detection.subject_id.is_(None),
            seen.is_not(None),
            Frame.path.is_not(None),
        )
        .order_by(Event.occurred_at.desc(), Event.id.desc())
        .limit(limit)
    )
    return [(detection, event, at) for detection, event, at in rows]


def frame_vehicles(db: Session, frame_id: int) -> list[Detection]:
    """The vehicles found in one picture."""
    return list(
        db.scalars(
            select(Detection).where(Detection.frame_id == frame_id, Detection.color.is_not(None))
        )
    )


def vehicle_clips(
    db: Session, since: datetime, after: UUID | None, limit: int
) -> list[tuple[int, UUID, datetime]]:
    """(key, uuid, time) of the clips with a vehicle in them, newest first, below `after`."""
    seen = exists().where(Detection.event_id == Event.id, Detection.color.is_not(None))
    query = select(Event.id, Event.uuid, Event.occurred_at).where(
        Event.occurred_at >= since, seen.correlate(Event)
    )
    if after:
        last = select(Event.occurred_at, Event.id).where(Event.uuid == after).subquery()
        query = query.where(
            tuple_(Event.occurred_at, Event.id)
            < tuple_(
                select(last.c.occurred_at).scalar_subquery(), select(last.c.id).scalar_subquery()
            )
        )
    rows = db.execute(query.order_by(Event.occurred_at.desc(), Event.id.desc()).limit(limit))
    return [(key, uuid, at) for key, uuid, at in rows]


def clip_vehicles(db: Session, event_ids: list[int]) -> list[Detection]:
    """The vehicles of these clips whose picture is still stored, in no order: there are few, and
    sorting them would cost the index."""
    return list(
        db.scalars(
            select(Detection)
            .join(Frame, Frame.id == Detection.frame_id)
            .where(
                Detection.event_id.in_(event_ids),
                Detection.color.is_not(None),
                Frame.path.is_not(None),
            )
        )
    )


def answered_clips(db: Session, event_ids: list[int]) -> set[tuple[int, int]]:
    """(clip, subject) where the owner, or a teach, already said yes or no about a crop."""
    rows = db.execute(
        select(Detection.event_id, SubjectExample.subject_id)
        .join(SubjectExample, SubjectExample.detection_uuid == Detection.uuid)
        .where(Detection.event_id.in_(event_ids))
    )
    return {(event_id, subject_id) for event_id, subject_id in rows}


def set_subjects(db: Session, changes: list[dict[str, object]]) -> None:
    """[{"id": detection, "subject_id": ..., "subject_score": ...}] in one statement."""
    if changes:
        db.execute(update(Detection), changes)


def refresh_known(db: Session) -> None:
    """Makes the `known` category agree with the detections after a rescan."""
    has_subject = exists().where(Detection.event_id == Event.id, Detection.subject_id.is_not(None))
    db.execute(
        update(Event)
        .where(Event.category.in_(["person", "vehicle", "animal", "quiet"]), has_subject)
        .values(category="known", important=True)
    )
    db.execute(
        update(Event)
        .where(Event.category == "known", ~has_subject)
        .values(category=case((Event.labels.has_key("person"), "person"), else_="vehicle"))
    )


# --- Visits ---


def open_visit(db: Session, subject_id: int) -> Visit | None:
    return db.scalar(
        select(Visit)
        .where(Visit.subject_id == subject_id, Visit.departed_at.is_(None))
        .with_for_update()
    )


def open_visits(db: Session) -> list[Visit]:
    return list(
        db.scalars(
            select(Visit)
            .where(Visit.departed_at.is_(None))
            .order_by(Visit.arrived_at)
            .options(
                joinedload(Visit.subject),
                joinedload(Visit.camera),
                joinedload(Visit.arrival_event),
                joinedload(Visit.departure_event),
            )
        )
    )


def has_payment(db: Session, visit: Visit, since: datetime, until: datetime) -> bool:
    """Does another visit of the same subject that began in this time carry the payment?"""
    other = select(Visit.id).where(
        Visit.subject_id == visit.subject_id,
        Visit.id != visit.id,
        Visit.payment_due,
        Visit.arrived_at >= since,
        Visit.arrived_at < until,
    )
    return db.scalar(other.limit(1)) is not None


def sightings(db: Session, subject_id: int, before: datetime) -> list[Sighting]:
    """The clips before this time that show the subject, oldest first. A vehicle that was
    outside every parking area then does not count."""
    shows = exists().where(
        Detection.event_id == Event.id,
        Detection.subject_id == subject_id,
        Detection.counts_for_visits,
    )
    rows = db.execute(
        select(Event.occurred_at, Event.id, Event.camera_id)
        .where(Event.occurred_at < before, shows)
        .order_by(Event.occurred_at, Event.id)
    )
    return [Sighting(at, event_id, camera_id) for at, event_id, camera_id in rows]


def subject_visits(db: Session, subject_id: int) -> list[Visit]:
    """In no order: a subject has few, and sorting them would cost the index."""
    return list(db.scalars(select(Visit).where(Visit.subject_id == subject_id)))


def last_departure(db: Session, subject_id: int) -> datetime | None:
    return db.scalar(select(func.max(Visit.departed_at)).where(Visit.subject_id == subject_id))


def last_seen(db: Session) -> dict[int, datetime]:
    rows = db.execute(
        select(Visit.subject_id, func.max(Visit.last_seen_at)).group_by(Visit.subject_id)
    )
    return {subject: at for subject, at in rows}


def visits(
    db: Session,
    *,
    subject: UUID | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    unpaid: bool = False,
    paid: bool | None = None,
    after: UUID | None = None,
    limit: int = 50,
) -> list[Visit]:
    query = select(Visit).options(
        joinedload(Visit.subject),
        joinedload(Visit.camera),
        joinedload(Visit.arrival_event).joinedload(Event.camera),
        joinedload(Visit.departure_event).joinedload(Event.camera),
    )
    if subject:
        query = query.where(
            Visit.subject_id == select(Subject.id).where(Subject.uuid == subject).scalar_subquery()
        )
    if since:
        query = query.where(Visit.arrived_at >= since)
    if until:
        query = query.where(Visit.arrived_at < until)
    if paid is not None:
        query = query.where(Visit.paid_at.is_not(None) if paid else Visit.paid_at.is_(None))
    if unpaid:
        query = query.where(
            Visit.payment_due, Visit.paid_at.is_(None), Visit.departed_at.is_not(None)
        )
    if after:
        last = select(Visit.arrived_at, Visit.id).where(Visit.uuid == after).subquery()
        query = query.where(
            tuple_(Visit.arrived_at, Visit.id)
            < tuple_(
                select(last.c.arrived_at).scalar_subquery(), select(last.c.id).scalar_subquery()
            )
        )
    return list(db.scalars(query.order_by(Visit.arrived_at.desc(), Visit.id.desc()).limit(limit)))


def _unpaid() -> ColumnElement[bool]:
    """Ended, and a payment still due."""
    return and_(Visit.payment_due, Visit.paid_at.is_(None), Visit.departed_at.is_not(None))


def visit_totals(
    db: Session, subject_id: int, month: datetime, week: datetime
) -> tuple[int, int, int, Decimal]:
    """Visits begun since the month began and since the week did, then the ended visits still to
    pay with what they come to."""
    row = db.execute(
        select(
            func.count().filter(Visit.arrived_at >= month),
            func.count().filter(Visit.arrived_at >= week),
            func.count().filter(_unpaid()),
            func.coalesce(func.sum(Visit.amount).filter(_unpaid()), 0),
        ).where(Visit.subject_id == subject_id)
    ).one()
    return row[0], row[1], row[2], Decimal(row[3])


def visits_per_day(
    db: Session, subject_id: int, tz: str, since: datetime
) -> list[tuple[date, int, Decimal, Decimal]]:
    """(day at the house, visits begun, paid, still to pay) for the days with any."""
    day = func.date(func.timezone(tz, Visit.arrived_at)).label("day")
    rows = db.execute(
        select(
            day,
            func.count(),
            func.coalesce(func.sum(Visit.amount).filter(Visit.paid_at.is_not(None)), 0),
            func.coalesce(func.sum(Visit.amount).filter(_unpaid()), 0),
        )
        .where(Visit.subject_id == subject_id, Visit.arrived_at >= since)
        .group_by(day)
        .order_by(day)
    )
    return [(d, n, Decimal(paid), Decimal(owed)) for d, n, paid, owed in rows]


def visit_habits(
    db: Session, subject_id: int, tz: str, since: datetime
) -> tuple[float | None, float | None]:
    """The median length in minutes of the visits seen to end after some time, and the median
    arrival in seconds after midnight at the house."""
    minutes = func.extract("epoch", Visit.departed_at - Visit.arrived_at) / 60
    clock = func.extract("epoch", cast(func.timezone(tz, Visit.arrived_at), Time))
    row = db.execute(
        select(
            func.percentile_cont(0.5)
            .within_group(minutes)
            .filter(Visit.departed_at > Visit.arrived_at),
            func.percentile_cont(0.5).within_group(clock),
        ).where(Visit.subject_id == subject_id, Visit.arrived_at >= since)
    ).one()
    return row[0], row[1]


def visit_at(db: Session, subject_id: int, at: datetime) -> Visit | None:
    """The visit of this subject that was going on at this time."""
    return db.scalar(
        select(Visit)
        .where(
            Visit.subject_id == subject_id,
            Visit.arrived_at <= at,
            or_(Visit.departed_at.is_(None), Visit.departed_at >= at),
        )
        .order_by(Visit.arrived_at.desc())
        .limit(1)
        .options(
            joinedload(Visit.subject),
            joinedload(Visit.camera),
            joinedload(Visit.arrival_event),
            joinedload(Visit.departure_event),
        )
    )


def neighbour_visits(db: Session, visit: Visit) -> tuple[UUID | None, UUID | None]:
    """The subject's visit before this one and the one after."""
    this = tuple_(visit.arrived_at, visit.id)
    mine = select(Visit.uuid).where(Visit.subject_id == visit.subject_id).limit(1)
    key = tuple_(Visit.arrived_at, Visit.id)
    before = mine.where(key < this).order_by(Visit.arrived_at.desc(), Visit.id.desc())
    after = mine.where(key > this).order_by(Visit.arrived_at, Visit.id)
    return db.scalar(before), db.scalar(after)


def last_visits(db: Session) -> list[Row[Any]]:
    """Every subject (`subject_uuid`, `subject`, `subject_id`) with its newest visit, if any."""
    newest = (
        select(Visit.uuid, Visit.arrived_at, Visit.departed_at, Visit.paid_at)
        .where(Visit.subject_id == Subject.id)
        .order_by(Visit.arrived_at.desc())
        .limit(1)
        .lateral()
    )
    query = select(
        Subject.id.label("subject_id"),
        Subject.uuid.label("subject_uuid"),
        Subject.name.label("subject"),
        newest,
    ).outerjoin(newest, true())
    return list(db.execute(query))


def visits_by_subject(db: Session, since: datetime) -> dict[int, int]:
    """Visits each subject began since then."""
    rows = db.execute(
        select(Visit.subject_id, func.count())
        .where(Visit.arrived_at >= since)
        .group_by(Visit.subject_id)
    )
    return {subject: n for subject, n in rows}


def visits_of_at(db: Session, subject_ids: list[int], at: datetime) -> list[Visit]:
    """The visits of these subjects that were going on at this time."""
    return list(
        db.scalars(
            select(Visit)
            .where(
                Visit.subject_id.in_(subject_ids),
                Visit.arrived_at <= at,
                or_(Visit.departed_at.is_(None), Visit.departed_at >= at),
            )
            .options(joinedload(Visit.subject))
            .order_by(Visit.arrived_at, Visit.id)
        )
    )


def visits_begun_in(db: Session, event: Event) -> list[Visit]:
    """The visits whose arrival this clip showed."""
    shown = select(Detection.subject_id).where(Detection.event_id == event.id)
    return list(
        db.scalars(
            select(Visit).where(
                Visit.subject_id.in_(shown),
                Visit.arrived_at == event.occurred_at,
                Visit.arrival_event_id == event.id,
            )
        )
    )


def get_visit(db: Session, uuid: UUID) -> Visit | None:
    return db.scalar(
        select(Visit)
        .where(Visit.uuid == uuid)
        .options(
            joinedload(Visit.subject),
            joinedload(Visit.camera),
            joinedload(Visit.arrival_event),
            joinedload(Visit.departure_event),
        )
    )
