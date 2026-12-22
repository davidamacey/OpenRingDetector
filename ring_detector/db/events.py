"""Queries on cameras, events, frames and detections."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import Select, and_, exists, func, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, joinedload, selectinload

from ring_detector.db.models import Camera, Detection, Event, Frame, Subject


def get_camera(db: Session, uuid: UUID) -> Camera | None:
    return db.scalar(select(Camera).where(Camera.uuid == uuid))


def cameras(db: Session) -> list[Camera]:
    return list(db.scalars(select(Camera).order_by(Camera.name)))


def upsert_camera(
    db: Session, ring_id: int | None, name: str, model: str = "", battery: int | None = None
) -> Camera:
    same = Camera.ring_id == ring_id if ring_id is not None else Camera.name == name
    camera = db.scalar(select(Camera).where(same))
    if camera is None:
        camera = Camera(ring_id=ring_id, name=name)
        db.add(camera)
    camera.name = name
    camera.model = model or camera.model or ""
    camera.battery = battery if battery is not None else camera.battery
    db.flush()
    return camera


def add_event(
    db: Session,
    camera_id: int,
    ring_event_id: int,
    kind: str,
    occurred_at: datetime,
    description: str | None = None,
) -> int | None:
    """The new event's key, or None when the push or the history already brought it."""
    values = {
        "camera_id": camera_id,
        "ring_event_id": ring_event_id,
        "kind": kind,
        "occurred_at": occurred_at,
        "ring_description": description,
    }
    new_id = db.scalar(
        insert(Event)
        .values(**values)
        .on_conflict_do_nothing(index_elements=["camera_id", "ring_event_id"])
        .returning(Event.id)
    )
    if new_id is None and description:
        db.execute(
            update(Event)
            .where(Event.camera_id == camera_id, Event.ring_event_id == ring_event_id)
            .values(ring_description=description)
        )
    return new_id


def claim_next(db: Session, now: datetime, hold: timedelta) -> Event | None:
    """The oldest event that is due. `hold` keeps other workers off it while this one works."""
    event = db.scalar(
        select(Event)
        .where(Event.status == "pending", Event.next_try_at <= now)
        .order_by(Event.occurred_at, Event.id)
        .limit(1)
        .with_for_update(skip_locked=True, of=Event)
        .options(selectinload(Event.camera))
    )
    if event:
        event.attempts += 1
        event.next_try_at = now + hold
    return event


def next_to_describe(db: Session) -> Event | None:
    return db.scalar(
        select(Event)
        .where(Event.describe_status == "pending")
        .order_by(Event.id.desc())
        .limit(1)
        .options(selectinload(Event.frames), selectinload(Event.camera))
    )


@dataclass
class EventFilter:
    since: datetime | None = None
    until: datetime | None = None
    camera: UUID | None = None
    category: str | None = None
    subject: UUID | None = None
    starred: bool = False


def _apply(query: Select[Any], f: EventFilter) -> Select[Any]:
    query = query.where(Event.status != "pending")
    if f.since:
        query = query.where(Event.occurred_at >= f.since)
    if f.until:
        query = query.where(Event.occurred_at < f.until)
    if f.camera:
        query = query.where(
            Event.camera_id == select(Camera.id).where(Camera.uuid == f.camera).scalar_subquery()
        )
    if f.category:
        query = query.where(Event.category == f.category)
    if f.starred:
        query = query.where(Event.starred)
    if f.subject:
        subject = select(Subject.id).where(Subject.uuid == f.subject).scalar_subquery()
        query = query.where(
            exists().where(and_(Detection.event_id == Event.id, Detection.subject_id == subject))
        )
    return query


def page(db: Session, f: EventFilter, after: UUID | None, limit: int) -> list[Event]:
    """Newest first. `after` is the last event of the page before."""
    query = _apply(select(Event), f).options(joinedload(Event.camera))
    if after:
        last = select(Event.occurred_at, Event.id).where(Event.uuid == after).subquery()
        query = query.where(
            tuple_(Event.occurred_at, Event.id)
            < tuple_(
                select(last.c.occurred_at).scalar_subquery(), select(last.c.id).scalar_subquery()
            )
        )
    query = query.order_by(Event.occurred_at.desc(), Event.id.desc()).limit(limit)
    return list(db.scalars(query))


def notable(db: Session, limit: int) -> list[Event]:
    return list(
        db.scalars(
            select(Event)
            .where(Event.important, Event.status == "done")
            .order_by(Event.occurred_at.desc(), Event.id.desc())
            .limit(limit)
            .options(joinedload(Event.camera))
        )
    )


def search(
    db: Session, words: str, vector: np.ndarray, f: EventFilter, limit: int, min_similarity: float
) -> list[tuple[Event, float]]:
    """Events whose summary has the words come first, then those whose pictures look like them."""
    like = "%" + words.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"
    texts = _apply(select(Event), f).where(
        or_(Event.summary.ilike(like), Event.ring_description.ilike(like))
    )
    found = {
        e.id: (e, 1.0)
        for e in db.scalars(
            texts.options(joinedload(Event.camera)).order_by(Event.occurred_at.desc()).limit(limit)
        )
    }
    distance = Frame.embedding.cosine_distance(vector)
    near = select(Frame.event_id, distance.label("d")).order_by(distance).limit(limit * 12)
    best: dict[int, float] = {}
    for event_id, d in db.execute(near):
        best.setdefault(event_id, 1 - d)
    ids = [i for i, s in best.items() if s >= min_similarity and i not in found]
    looks = _apply(select(Event).where(Event.id.in_(ids)), f).options(joinedload(Event.camera))
    ranked = sorted(((e, best[e.id]) for e in db.scalars(looks)), key=lambda p: -p[1])
    return [*found.values(), *ranked][:limit]


def get_event(db: Session, uuid: UUID, *, full: bool = False) -> Event | None:
    query = select(Event).where(Event.uuid == uuid).options(joinedload(Event.camera))
    if full:
        query = query.options(
            selectinload(Event.frames).selectinload(Frame.detections).joinedload(Detection.subject)
        )
    return db.scalar(query)


def poster_path(db: Session, event: Event) -> str | None:
    return db.scalar(select(Frame.path).where(Frame.id == event.poster_frame_id))


def get_frame(db: Session, uuid: UUID) -> Frame | None:
    return db.scalar(select(Frame).where(Frame.uuid == uuid))


def get_detection(db: Session, uuid: UUID) -> tuple[Detection, Frame] | None:
    row = db.execute(
        select(Detection, Frame)
        .join(Frame, Frame.id == Detection.frame_id)
        .where(Detection.uuid == uuid)
    ).first()
    return (row[0], row[1]) if row else None


def similar(db: Session, detection: Detection, limit: int) -> list[tuple[Detection, Event, float]]:
    """The closest crop of each of the nearest other events."""
    distance = Detection.embedding.cosine_distance(detection.embedding)
    near = (
        select(Detection.id, distance.label("d"))
        .where(Detection.embedding.is_not(None), Detection.event_id != detection.event_id)
        .order_by(distance)
        .limit(limit * 12)
        .subquery()
    )
    rows = db.execute(
        select(Detection, Event, near.c.d)
        .join(near, near.c.id == Detection.id)
        .join(Event, Event.id == Detection.event_id)
        .options(joinedload(Event.camera))
        .order_by(near.c.d)
    )
    seen: set[int] = set()
    out: list[tuple[Detection, Event, float]] = []
    for det, event, d in rows:
        if event.id not in seen and len(out) < limit:
            seen.add(event.id)
            out.append((det, event, 1 - d))
    return out


def subject_names(db: Session, event_ids: list[int]) -> dict[int, list[str]]:
    rows = db.execute(
        select(Detection.event_id, Subject.name)
        .join(Subject, Subject.id == Detection.subject_id)
        .where(Detection.event_id.in_(event_ids))
        .distinct()
        .order_by(Subject.name)
    )
    names: dict[int, list[str]] = {}
    for event_id, name in rows:
        names.setdefault(event_id, []).append(name)
    return names


def recent_frames(db: Session, limit: int) -> list[tuple[int, np.ndarray]]:
    rows = db.execute(
        select(Frame.event_id, Frame.embedding).order_by(Frame.id.desc()).limit(limit)
    )
    return [(r[0], np.asarray(r[1])) for r in rows]


def events_by_id(db: Session, ids: list[int]) -> dict[int, Event]:
    query = select(Event).where(Event.id.in_(ids)).options(joinedload(Event.camera))
    return {e.id: e for e in db.scalars(query)}


def counts_since(db: Session, since: datetime) -> dict[str, int]:
    rows = db.execute(
        select(Event.category, func.count())
        .where(Event.occurred_at >= since, Event.status != "pending")
        .group_by(Event.category)
    )
    return {category: n for category, n in rows}


def pending_count(db: Session) -> int:
    return db.scalar(select(func.count()).where(Event.status == "pending")) or 0


def expired(db: Session, routine: datetime, important: datetime, limit: int) -> list[Event]:
    """Events past their keep date that still have footage. Starred ones never expire."""
    old = or_(
        and_(~Event.important, Event.occurred_at < routine),
        and_(Event.important, Event.occurred_at < important),
    )
    return _with_footage(db, old, limit)


def oldest_footage(db: Session, limit: int) -> list[Event]:
    return _with_footage(db, ~Event.important, limit)


def _with_footage(db: Session, where: Any, limit: int) -> list[Event]:
    return list(
        db.scalars(
            select(Event)
            .where(where, ~Event.starred, Event.clip_path.is_not(None))
            .order_by(Event.occurred_at)
            .limit(limit)
            .options(selectinload(Event.frames))
        )
    )


def clip_bytes(db: Session) -> int:
    return int(db.scalar(select(func.coalesce(func.sum(Event.clip_bytes), 0))) or 0)
