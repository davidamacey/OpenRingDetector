"""Rows to responses."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy.orm import Session

from ring_detector.api import schemas as s
from ring_detector.config import get_settings
from ring_detector.db import events as ev
from ring_detector.db import people
from ring_detector.db.models import Camera, Detection, Event, Subject, Visit


def camera(c: Camera) -> s.CameraOut:
    return s.CameraOut(
        uuid=c.uuid,
        name=c.name,
        model=c.model,
        battery=c.battery,
        snapshot_at=c.snapshot_at,
        snapshot_pending=c.snapshot_requested_at is not None,
        snapshot_error=c.snapshot_error,
    )


def overview_camera(c: Camera, seen: tuple[UUID, datetime] | None) -> s.OverviewCamera:
    """`seen` is the newest event with a picture. A newer live snapshot wins over it."""
    picture = s.CameraPicture(event=seen[0], at=seen[1]) if seen else None
    live = c.snapshot_at
    if c.snapshot_path and live and (picture is None or live > picture.at):
        picture = s.CameraPicture(event=None, at=live)
    return s.OverviewCamera(**camera(c).model_dump(), picture=picture)


def event(e: Event, names: dict[int, list[str]], match: ev.Match | None = None) -> s.EventOut:
    return s.EventOut(
        uuid=e.uuid,
        camera=e.camera.name,
        camera_uuid=e.camera.uuid,
        kind=e.kind,
        occurred_at=e.occurred_at,
        status=e.status,
        category=e.category,
        labels=e.labels,
        subjects=names.get(e.id, []),
        alerts=e.alerts,
        summary=e.summary or e.ring_description,
        incident=e.incident,
        important=e.important,
        starred=e.starred,
        has_clip=e.clip_path is not None,
        has_poster=e.poster_frame_id is not None,
        duration_s=e.duration_s,
        url=f"{get_settings().public_url.rstrip('/')}/events/{e.uuid}",
        match=match,
    )


def events(db: Session, rows: list[Event]) -> list[s.EventOut]:
    names = ev.subject_names(db, [e.id for e in rows]) if rows else {}
    return [event(e, names) for e in rows]


def found(db: Session, hits: list[tuple[Event, ev.Match]]) -> list[s.EventOut]:
    """Search results, each saying why it matched."""
    names = ev.subject_names(db, [e.id for e, _ in hits]) if hits else {}
    return [event(e, names, match) for e, match in hits]


def _teachable(d: Detection) -> str | None:
    if d.color is not None:
        return "vehicle"
    return "person" if d.face is not None else None


def detection(d: Detection) -> s.DetectionOut:
    return s.DetectionOut(
        uuid=d.uuid,
        label=d.label,
        score=d.score,
        x=d.x,
        y=d.y,
        w=d.w,
        h=d.h,
        plate=d.plate,
        subject_uuid=d.subject.uuid if d.subject else None,
        subject=d.subject.name if d.subject else None,
        subject_score=d.subject_score,
        teachable=_teachable(d),
    )


def event_detail(db: Session, e: Event) -> s.EventDetail:
    [base] = events(db, [e])
    return s.EventDetail(
        **base.model_dump(),
        error=e.error,
        ring_description=e.ring_description,
        described_by=e.described_by,
        describe_status=e.describe_status,
        frames=[
            s.FrameOut(
                uuid=f.uuid,
                t_s=f.t_s,
                available=f.path is not None,
                detections=[detection(d) for d in sorted(f.detections, key=lambda d: -d.w * d.h)],
            )
            for f in e.frames
        ],
    )


AROUND = timedelta(minutes=5)  # a visit's clips start this long before it and end this long after
VISIT_CLIPS = 200


def visit_detail(db: Session, v: Visit) -> s.VisitDetail:
    end = v.departed_at or datetime.now(UTC)
    rows = ev.clips_between(
        db, v.camera_id, v.subject_id, v.arrived_at - AROUND, end + AROUND, VISIT_CLIPS + 1
    )
    shown = rows[:VISIT_CLIPS]
    names = ev.subject_names(db, [e.id for e, _ in shown]) if shown else {}
    ends = (v.arrival_event, v.departure_event)
    pictures = ev.frame_uuids(db, [e.poster_frame_id for e in ends if e and e.poster_frame_id])
    arrival, departure = (pictures.get(e.poster_frame_id or 0) if e else None for e in ends)
    previous, after = people.neighbour_visits(db, v)
    return s.VisitDetail(
        **visit(v).model_dump(),
        notes=v.notes,
        arrival_frame=arrival,
        departure_frame=departure,
        clips=[
            s.VisitClip(
                uuid=e.uuid,
                occurred_at=e.occurred_at,
                category=e.category,
                headline_labels=e.labels,
                subjects=names.get(e.id, []),
                has_poster=e.poster_frame_id is not None,
                duration_s=e.duration_s,
                shows_subject=shows,
            )
            for e, shows in shown
        ],
        clips_more=len(rows) > VISIT_CLIPS,
        previous=previous,
        next=after,
    )


def visit(v: Visit) -> s.VisitOut:
    end = v.departed_at or datetime.now(UTC)
    return s.VisitOut(
        uuid=v.uuid,
        subject=v.subject.name,
        subject_uuid=v.subject.uuid,
        camera=v.camera.name,
        arrived_at=v.arrived_at,
        last_seen_at=v.last_seen_at,
        departed_at=v.departed_at,
        departure_reason=v.departure_reason,
        minutes=max(0, int((end - v.arrived_at).total_seconds() // 60)),
        payment_due=v.payment_due,
        amount=v.amount,
        paid_at=v.paid_at,
        pay_url=v.subject.pay_url,
        pay_per_visit=v.subject.pay_on_departure,
        from_history=v.from_history,
        arrival_event=v.arrival_event.uuid if v.arrival_event else None,
        departure_event=v.departure_event.uuid if v.departure_event else None,
        notes_preview=v.notes[:80],
    )


def subject(
    row: Subject, examples: tuple[int, int], here_since: datetime | None, last: datetime | None
) -> s.SubjectOut:
    return s.SubjectOut(
        uuid=row.uuid,
        name=row.name,
        kind=row.kind,
        description=row.description,
        plate=row.plate,
        notify_arrival=row.notify_arrival,
        notify_departure=row.notify_departure,
        pay_on_departure=row.pay_on_departure,
        pay_amount=row.pay_amount,
        pay_url=row.pay_url,
        examples=examples[0],
        counter_examples=examples[1],
        here_since=here_since,
        last_seen_at=last,
    )
