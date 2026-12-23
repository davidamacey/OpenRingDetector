"""Queries on cameras, events, frames and detections."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal
from uuid import UUID

import numpy as np
from sqlalchemy import (
    ColumnElement,
    Select,
    and_,
    any_,
    delete,
    exists,
    func,
    literal_column,
    or_,
    select,
    true,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import array, insert
from sqlalchemy.orm import Session, joinedload, selectinload

from ring_detector.db.models import Camera, Detection, Event, Frame, Subject

Match = Literal["words", "picture"]
SINGULAR = {"people": "person", "persons": "person", "foxes": "fox", "buses": "bus"}


def get_camera(db: Session, uuid: UUID) -> Camera | None:
    return db.scalar(select(Camera).where(Camera.uuid == uuid))


def cameras(db: Session) -> list[Camera]:
    return list(db.scalars(select(Camera).order_by(Camera.name)))


def latest_pictures(db: Session) -> dict[int, tuple[UUID, datetime]]:
    """By camera, its newest event that has a picture, and when that was."""
    newest = (
        select(Event.uuid, Event.occurred_at)
        .join(Frame, Frame.id == Event.poster_frame_id)
        .where(
            Event.camera_id == Camera.id,
            Event.poster_frame_id.is_not(None),
            Frame.path.is_not(None),
        )
        .order_by(Event.occurred_at.desc(), Event.id.desc())
        .limit(1)
        .lateral()
    )
    rows = db.execute(select(Camera.id, newest.c.uuid, newest.c.occurred_at).join(newest, true()))
    return {camera_id: (uuid, at) for camera_id, uuid, at in rows}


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
    ring_row: dict[str, Any] | None = None,
) -> int | None:
    """The new event's key, or None when the push or the history already brought it.

    A later push may bring Ring's description, and a later history read what became of the
    recording: those are kept on the event that is there."""
    values = {
        "camera_id": camera_id,
        "ring_event_id": ring_event_id,
        "kind": kind,
        "occurred_at": occurred_at,
        "ring_description": description,
        "ring_row": ring_row,
    }
    new_id = db.scalar(
        insert(Event)
        .values(**values)
        .on_conflict_do_nothing(index_elements=["camera_id", "ring_event_id"])
        .returning(Event.id)
    )
    news = {k: v for k, v in (("ring_description", description), ("ring_row", ring_row)) if v}
    if new_id is None and news:
        db.execute(
            update(Event)
            .where(Event.camera_id == camera_id, Event.ring_event_id == ring_event_id)
            .values(**news)
        )
    return new_id


STALE = timedelta(hours=3)  # older news: not alerted, moves no visit, waits for the new
SOON = timedelta(days=1)  # a waiting event due later than this is parked, not queued


def _due(now: datetime) -> Select[Event]:
    return (
        select(Event)
        .where(Event.status == "pending", Event.next_try_at <= now)
        .limit(1)
        .with_for_update(skip_locked=True, of=Event)
        .options(selectinload(Event.camera))
    )


def _claimed(event: Event | None, now: datetime, hold: timedelta) -> Event | None:
    if event:
        event.attempts += 1
        event.next_try_at = now + hold
    return event


def _newest_first(query: Select[Event]) -> Select[Event]:
    return query.order_by(Event.occurred_at.desc(), Event.id.desc())


def claim_next(db: Session, now: datetime, hold: timedelta) -> Event | None:
    """The next event to analyse: new ones in the order they happened, then old ones whose clip
    is downloaded, newest first. `hold` keeps other workers off it while this one works."""
    due = _due(now)
    # Two queries: each is a range of an index; one ORDER BY for both would sort it all.
    new = due.where(Event.occurred_at >= now - STALE).order_by(Event.occurred_at, Event.id)
    old = due.where(Event.occurred_at < now - STALE, Event.clip_path.is_not(None))
    return _claimed(db.scalar(new) or db.scalar(_newest_first(old)), now, hold)


def claim_backfill(db: Session, now: datetime, hold: timedelta) -> Event | None:
    """The next old event whose clip is still at Ring, newest first."""
    old = _due(now).where(Event.occurred_at < now - STALE, Event.clip_path.is_(None))
    return _claimed(db.scalar(_newest_first(old)), now, hold)


def fetched_ahead(db: Session, now: datetime) -> tuple[int, int]:
    """How many old clips are downloaded and wait for their analysis, and their bytes."""
    count, size = db.execute(
        select(func.count(), func.coalesce(func.sum(Event.clip_bytes), 0)).where(
            Event.status == "pending",
            Event.clip_path.is_not(None),
            Event.occurred_at < now - STALE,
        )
    ).one()
    return int(count), int(size)


def oldest_unlisted(db: Session) -> datetime | None:
    """The oldest waiting Ring event that no history read has listed yet."""
    return db.scalar(
        select(Event.occurred_at)
        .where(
            Event.status == "pending",
            Event.ring_row.is_(None),
            Event.ring_event_id.is_not(None),
        )
        .order_by(Event.occurred_at, Event.id)
        .limit(1)
    )


def _parked(now: datetime) -> ColumnElement[bool]:
    return and_(Event.status == "pending", Event.next_try_at > now)


def release_parked(db: Session, now: datetime) -> int:
    """Makes every waiting event due now, with all its tries; says how many there were."""
    released = update(Event).where(_parked(now)).values(next_try_at=now, attempts=0)
    return len(db.scalars(released.returning(Event.id)).all())


def release_sample(db: Session, now: datetime, size: int, tz: str) -> dict[str, int]:
    """Releases `size` of the put-off events picked at random, as evenly over the calendar months
    as they go, and says how many of each month (`YYYY-MM`)."""
    month = func.to_char(func.timezone(tz, Event.occurred_at), "YYYY-MM")
    turn = func.row_number().over(partition_by=month, order_by=func.random())
    turns = select(Event.id, turn.label("turn")).where(_parked(now)).subquery()
    # Every month's first, then every month's second, and so on: a small month gives all it has.
    picked = select(turns.c.id).order_by(turns.c.turn, func.random()).limit(size)
    released = (
        update(Event)
        # An array is picked once; `IN (SELECT ... LIMIT)` may be run again for each row.
        .where(Event.id == any_(func.array(picked.scalar_subquery())))
        .values(next_try_at=now, attempts=0)
        .returning(month)
    )
    return dict(sorted(Counter(db.scalars(released)).items()))


@dataclass(frozen=True)
class Backlog:
    waiting: int  # due within SOON
    parked: int
    done: int
    failed: int


def backlog(db: Session, now: datetime) -> Backlog | None:
    """The old events stored late (by a history read), from the first that still waits.

    None when no old event waits, parked or not."""
    started = db.scalar(
        select(func.min(Event.created_at)).where(
            Event.status == "pending", Event.occurred_at < now - STALE
        )
    )
    if started is None:
        return None
    pending = Event.status == "pending"
    counts = db.execute(
        select(
            func.count().filter(pending, Event.next_try_at <= now + SOON),
            func.count().filter(pending, Event.next_try_at > now + SOON),
            func.count().filter(Event.status == "done"),
            func.count().filter(Event.status == "failed"),
        ).where(Event.created_at >= started, Event.occurred_at < Event.created_at - STALE)
    ).one()
    return Backlog(*counts)


def newest_from_ring(db: Session) -> datetime | None:
    return db.scalar(
        select(Event.occurred_at)
        .where(Event.ring_event_id.is_not(None))
        .order_by(Event.occurred_at.desc(), Event.id.desc())
        .limit(1)
    )


def next_to_describe(db: Session, now: datetime) -> Event | None:
    """The newest one that is due. It comes back later unless its description is stored."""
    event = db.scalar(
        select(Event)
        .where(Event.describe_status == "pending", Event.next_try_at <= now)
        .order_by(Event.id.desc())
        .limit(1)
        .with_for_update(skip_locked=True, of=Event)
        .options(selectinload(Event.frames), selectinload(Event.camera))
    )
    if event:
        event.attempts += 1
        event.next_try_at = now + timedelta(minutes=min(5 * 2**event.attempts, 240))
    return event


def show_picture(
    db: Session, event_id: int, path: str, width: int, height: int, embedding: np.ndarray
) -> int:
    """Makes a picture the event's poster before its analysis."""
    frame = Frame(
        event_id=event_id, t_s=0.0, path=path, width=width, height=height, embedding=embedding
    )
    db.add(frame)
    db.flush()
    db.execute(update(Event).where(Event.id == event_id).values(poster_frame_id=frame.id))
    return frame.id


def drop_frames(db: Session, event_id: int) -> list[str]:
    """Removes the frames of an event that is not analysed yet, and says their files."""
    paths = db.scalars(delete(Frame).where(Frame.event_id == event_id).returning(Frame.path))
    return [p for p in paths if p]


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
            exists()
            .where(and_(Detection.event_id == Event.id, Detection.subject_id == subject))
            .correlate(Event)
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


def notable(db: Session, limit: int, since: datetime) -> list[Event]:
    return list(
        db.scalars(
            select(Event)
            .where(Event.important, Event.status == "done", Event.occurred_at >= since)
            .order_by(Event.occurred_at.desc(), Event.id.desc())
            .limit(limit)
            .options(joinedload(Event.camera))
        )
    )


def search(
    db: Session, words: str, vector: np.ndarray, f: EventFilter, limit: int, min_similarity: float
) -> list[tuple[Event, Match]]:
    """Events that were labelled, named or described so come first, then those that look like it.

    "words" means a label, a name, an alert or the description says so; "picture" means it only
    looks similar, which can be a look-alike."""
    like = "%" + words.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"
    word = words.lower()
    names = {word, SINGULAR.get(word, word.removesuffix("s"))}
    named = exists().where(
        Detection.event_id == Event.id,
        Detection.subject_id.in_(select(Subject.id).where(Subject.name.ilike(like))),
    )
    described = Event.words.op("@@")(func.websearch_to_tsquery(literal_column("'english'"), words))
    otherwise = or_(
        Event.labels.has_any(array(sorted(names))),
        func.array_to_string(Event.alerts, " ").ilike(like),
        named,
    )
    newest = _apply(select(Event), f).options(joinedload(Event.camera))
    newest = newest.order_by(Event.occurred_at.desc()).limit(limit)
    # Two queries: in one OR, the branches without an index would keep it from the words' index.
    hits = [e for where in (described, otherwise) for e in db.scalars(newest.where(where))]
    said = sorted(hits, key=lambda e: e.occurred_at, reverse=True)
    found: dict[int, tuple[Event, Match]] = {e.id: (e, "words") for e in said}
    best: dict[int, float] = {}
    # The vchordrq indexes have one list (`lists = []`), so a scan reads every row nearest first and
    # filters until LIMIT is met; no setting like HNSW's iterative scan is needed
    # (https://vchord.pgsty.com/docs/vchord/usage/filtering/). Rows come back nearly sorted; the
    # 12-fold overfetch ranked here by exact distance is the docs' pattern for strict order
    # (https://vchord.pgsty.com/docs/vchord/usage/indexing/, "Result order").
    for table in (Frame, Detection):
        distance = table.embedding.cosine_distance(vector)
        near = _apply(
            select(table.event_id, distance.label("d")).join(Event, Event.id == table.event_id), f
        )
        near = near.order_by(distance).limit(limit * 12)
        rows: Any = db.execute(near)
        for event_id, d in rows:
            if d is not None:
                best[event_id] = max(best.get(event_id, -1.0), 1 - d)
    ids = [i for i, s in best.items() if s >= min_similarity and i not in found]
    looks = select(Event).where(Event.id.in_(ids)).options(joinedload(Event.camera))
    ranked = sorted(db.scalars(looks), key=lambda e: -best[e.id])
    return [*found.values(), *((e, "picture") for e in ranked)][:limit]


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


def stored_frames(db: Session, event_id: int) -> list[Frame]:
    """The clip's frames whose picture is still stored, in time order. A clip has a dozen."""
    query = select(Frame).where(Frame.event_id == event_id, Frame.path.is_not(None))
    return list(db.scalars(query.order_by(Frame.t_s)))


def get_detection(db: Session, uuid: UUID) -> tuple[Detection, Frame] | None:
    row = db.execute(
        select(Detection, Frame)
        .join(Frame, Frame.id == Detection.frame_id)
        .where(Detection.uuid == uuid)
    ).first()
    return (row[0], row[1]) if row else None


def similar(db: Session, detection: Detection, limit: int) -> list[tuple[Detection, Event, float]]:
    """The closest crop of each of the nearest other events.

    Overfetched, then ordered by exact distance: vchordrq returns rows only nearly sorted
    (https://vchord.pgsty.com/docs/vchord/usage/indexing/, "Result order")."""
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


def neighbours(
    db: Session, event: Event, since: datetime, until: datetime
) -> tuple[UUID | None, UUID | None]:
    """The clips before and after this one, within this time."""
    this = tuple_(event.occurred_at, event.id)
    key = tuple_(Event.occurred_at, Event.id)
    near = (
        select(Event.uuid)
        .where(Event.occurred_at >= since, Event.occurred_at < until, Event.status != "pending")
        .limit(1)
    )
    before = near.where(key < this).order_by(Event.occurred_at.desc(), Event.id.desc())
    after = near.where(key > this).order_by(Event.occurred_at, Event.id)
    return db.scalar(before), db.scalar(after)


def clips_between(
    db: Session,
    camera_id: int,
    subject_id: int,
    since: datetime,
    until: datetime,
    limit: int,
) -> list[tuple[Event, bool]]:
    """A camera's clips of this time, oldest first, each with whether it shows the subject."""
    shows = exists().where(Detection.event_id == Event.id, Detection.subject_id == subject_id)
    rows = db.execute(
        select(Event, shows.correlate(Event))
        .where(
            Event.camera_id == camera_id,
            Event.occurred_at >= since,
            Event.occurred_at <= until,
            Event.status != "pending",
        )
        .order_by(Event.occurred_at, Event.id)
        .limit(limit)
    )
    return [(event, shown) for event, shown in rows]


def frame_uuids(db: Session, ids: list[int]) -> dict[int, UUID]:
    """The public ids of those frames whose picture is still stored."""
    rows = db.execute(
        select(Frame.id, Frame.uuid).where(Frame.id.in_(ids), Frame.path.is_not(None))
    )
    return {frame_id: uuid for frame_id, uuid in rows}


def recent_vectors(db: Session, limit: int, *, crops: bool) -> list[tuple[int, np.ndarray]]:
    """(event, vector) of the latest pictures and, for things in them, their crops."""
    found: list[Any] = []
    for table in (Frame, Detection) if crops else (Frame,):
        query = select(table.event_id, table.embedding).where(table.embedding.is_not(None))
        found += db.execute(query.order_by(table.id.desc()).limit(limit)).all()
    return [(event_id, np.asarray(vector)) for event_id, vector in found]


def events_by_id(db: Session, ids: list[int]) -> dict[int, Event]:
    query = select(Event).where(Event.id.in_(ids)).options(joinedload(Event.camera))
    return {e.id: e for e in db.scalars(query)}


def counts_since(db: Session, since: datetime, until: datetime | None = None) -> dict[str, int]:
    query = select(Event.category, func.count()).where(
        Event.occurred_at >= since, Event.status != "pending"
    )
    if until:
        query = query.where(Event.occurred_at < until)
    return {category: n for category, n in db.execute(query.group_by(Event.category))}


def worth_telling(db: Session, since: datetime, until: datetime, limit: int) -> list[Event]:
    """The newest clips of this time that are not quiet or set off an alert, oldest first."""
    query = _apply(select(Event), EventFilter(since=since, until=until))
    query = query.where(or_(Event.category != "quiet", func.cardinality(Event.alerts) > 0))
    query = query.order_by(Event.occurred_at.desc(), Event.id.desc()).limit(limit)
    return list(db.scalars(query.options(joinedload(Event.camera))))[::-1]


def _undescribed(since: datetime) -> ColumnElement[bool]:
    """Analyzed, never described or given up on, and the picture to describe is still there."""
    return and_(
        Event.occurred_at >= since,
        Event.status != "pending",
        Event.describe_status.in_(["none", "failed"]),
        exists().where(Frame.id == Event.poster_frame_id, Frame.path.is_not(None)),
    )


def undescribed(db: Session, since: datetime) -> int:
    return db.scalar(select(func.count()).select_from(Event).where(_undescribed(since))) or 0


def queue_descriptions(db: Session, since: datetime) -> int:
    """Puts them in the describe queue with all their tries, and says how many."""
    queued = (
        update(Event)
        .where(_undescribed(since))
        .values(describe_status="pending", attempts=0, next_try_at=func.now())
        .returning(Event.id)
    )
    return len(db.scalars(queued).all())


def describe_waiting(db: Session) -> int:
    return db.scalar(select(func.count()).where(Event.describe_status == "pending")) or 0


def pending_count(db: Session) -> int:
    """Every event that waits, the parked ones too."""
    return db.scalar(select(func.count()).where(Event.status == "pending")) or 0


def due_count(db: Session, now: datetime) -> int:
    """The waiting events that are due within SOON."""
    due = select(func.count()).where(Event.status == "pending", Event.next_try_at <= now + SOON)
    return db.scalar(due) or 0


def expired(
    db: Session, routine: datetime, important: datetime, limit: int, keep: set[int]
) -> list[Event]:
    """Events past their keep date that still have footage. Starred and `keep` never expire."""
    old = or_(
        and_(~Event.important, Event.occurred_at < routine),
        and_(Event.important, Event.occurred_at < important),
    )
    return _with_footage(db, and_(old, Event.id.not_in(keep)), limit)


def oldest_footage(db: Session, limit: int) -> list[Event]:
    return _with_footage(db, ~Event.important, limit)


def _with_footage(db: Session, where: Any, limit: int) -> list[Event]:
    return list(
        db.scalars(
            select(Event)
            # A pending one waits for its analysis: the backfill downloads clips ahead of it.
            .where(where, ~Event.starred, Event.clip_path.is_not(None), Event.status != "pending")
            .order_by(Event.occurred_at)
            .limit(limit)
            .options(selectinload(Event.frames))
        )
    )


def forget_strangers(db: Session, event_ids: list[int]) -> None:
    """Drops the faces nobody named. An example of a known person has its own copy."""
    db.execute(
        update(Detection)
        .where(
            Detection.event_id.in_(event_ids),
            Detection.face.is_not(None),
            Detection.subject_id.is_(None),
        )
        .values(face=None)
    )


def clip_bytes(db: Session) -> int:
    return int(db.scalar(select(func.coalesce(func.sum(Event.clip_bytes), 0))) or 0)
