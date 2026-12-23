"""Rows to responses."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast
from uuid import UUID

from sqlalchemy import Row
from sqlalchemy.orm import Session

from ring_detector.api import schemas as s
from ring_detector.config import Settings, get_settings
from ring_detector.db import events as ev
from ring_detector.db import people
from ring_detector.db.models import Camera, Detection, Event, Stay, Subject, Summary, Visit
from ring_detector.services import clip_processing, describers
from ring_detector.services.days import day_bounds, now


def camera(c: Camera, seen: tuple[UUID, datetime] | None) -> s.CameraOut:
    """`seen` is its newest event with a picture."""
    return s.CameraOut(
        uuid=c.uuid,
        name=c.name,
        model=c.model,
        battery=c.battery,
        snapshot_at=c.snapshot_at,
        snapshot_pending=c.snapshot_requested_at is not None,
        snapshot_requested_at=c.snapshot_requested_at,
        snapshot_error=c.snapshot_error,
        last_motion_at=seen[1] if seen else None,
    )


def overview_camera(c: Camera, seen: tuple[UUID, datetime] | None) -> s.OverviewCamera:
    """`seen` is the newest event with a picture. A newer live snapshot wins over it."""
    picture = s.CameraPicture(event=seen[0], at=seen[1]) if seen else None
    live = c.snapshot_at
    if c.snapshot_path and live and (picture is None or live > picture.at):
        picture = s.CameraPicture(event=None, at=live)
    return s.OverviewCamera(**camera(c, seen).model_dump(), picture=picture)


def event(e: Event, names: dict[int, list[str]], match: ev.Match | None = None) -> s.EventOut:
    return s.EventOut(
        uuid=e.uuid,
        camera=e.camera.name,
        camera_uuid=e.camera.uuid,
        kind=cast(s.EventKind, e.kind),
        occurred_at=e.occurred_at,
        status=cast(s.EventStatus, e.status),
        category=cast(s.Category, e.category),
        labels=e.labels,
        subjects=names.get(e.id, []),
        alerts=e.alerts,
        summary=e.summary or e.ring_description,
        incident=cast(s.Incident | None, e.incident),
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


_PLURALS = {"person": "people", "deer": "deer", "bus": "buses", "fox": "foxes"}


def _things(labels: dict[str, int]) -> str:
    """{"car": 2, "person": 1} as "2 cars, 1 person", the most first."""
    ranked = sorted(labels.items(), key=lambda item: -item[1])
    return ", ".join(
        f"{n} {label if n == 1 else _PLURALS.get(label, label + 's')}" for label, n in ranked
    )


def category_counts(counts: dict[str, int]) -> dict[s.Category, int]:
    """The stored categories are the known ones; the response model checks it."""
    return cast("dict[s.Category, int]", counts)


def headline(e: Event, names: list[str]) -> str:
    """What to call an event in a list, as the web app's `headline` does."""
    seen = _things(e.labels)
    if names:
        return " and ".join(names)
    if e.kind == "ding":
        return "Doorbell"
    if e.category == "quiet" and e.alerts:
        return " and ".join(e.alerts)
    if not seen and e.incident not in (None, "none"):
        return f"{'Likely' if e.incident == 'likely' else 'Possible'} accident or damage"
    if e.category == "quiet":
        return f"Nothing new ({seen} parked)" if seen else "Motion only"
    return seen[:1].upper() + seen[1:]


def marks(db: Session, since: datetime, until: datetime, limit: int) -> tuple[list[s.Mark], bool]:
    """The clips of this time, oldest first, and whether older ones than those were left out."""
    rows = ev.page(db, ev.EventFilter(since, until), None, limit + 1)
    shown = rows[:limit][::-1]
    names = ev.subject_names(db, [e.id for e in shown]) if shown else {}
    return [
        s.Mark(
            uuid=e.uuid,
            at=e.occurred_at,
            category=cast(s.Category, e.category),
            alert=bool(e.alerts),
            headline=headline(e, names.get(e.id, [])),
            subjects=names.get(e.id, []),
            has_poster=e.poster_frame_id is not None,
            duration_s=e.duration_s,
        )
        for e in shown
    ], len(rows) > limit


def known_lately(rows: list[Row[Any]], this_week: dict[int, int]) -> list[s.KnownLately]:
    """`rows` are `people.last_visits`. Who came last is first; who never came is last."""
    ordered = sorted(
        rows, key=lambda r: r.arrived_at or datetime.min.replace(tzinfo=UTC), reverse=True
    )
    return [
        s.KnownLately(
            subject=r.subject,
            subject_uuid=r.subject_uuid,
            visits_this_week=this_week.get(r.subject_id, 0),
            last_visit=None
            if r.uuid is None
            else s.VisitSpan(
                uuid=r.uuid,
                subject=r.subject,
                subject_uuid=r.subject_uuid,
                arrived_at=r.arrived_at,
                departed_at=r.departed_at,
                paid=r.paid_at is not None,
            ),
        )
        for r in ordered
    ]


def visit_span(v: Visit) -> s.VisitSpan:
    return s.VisitSpan(
        uuid=v.uuid,
        subject=v.subject.name,
        subject_uuid=v.subject.uuid,
        arrived_at=v.arrived_at,
        departed_at=v.departed_at,
        paid=v.paid_at is not None,
    )


def _teachable(d: Detection) -> Literal["vehicle", "person"] | None:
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


def event_detail(db: Session, e: Event, settings: Settings) -> s.EventDetail:
    tz = settings.tz
    [base] = events(db, [e])
    seen = sorted({d.subject_id for f in e.frames for d in f.detections if d.subject_id})
    visits = people.visits_of_at(db, seen, e.occurred_at) if seen else []
    previous, after = ev.neighbours(db, e, *day_bounds(e.occurred_at.astimezone(tz).date(), tz))
    return s.EventDetail(
        **base.model_dump(),
        visits=[visit_span(v) for v in visits],
        previous=previous,
        next=after,
        error=e.error,
        ring_description=e.ring_description,
        described_by=e.described_by,
        describe_status=cast(s.DescribeStatus, e.describe_status),
        frames=[
            s.FrameOut(
                uuid=f.uuid,
                t_s=f.t_s,
                available=f.path is not None,
                detections=[detection(d) for d in sorted(f.detections, key=lambda d: -d.w * d.h)],
            )
            for f in e.frames
        ],
        processing=s.ProcessingOut.model_validate(
            clip_processing.processing(e, settings, describers.choices(db, settings))
        ),
    )


AROUND = timedelta(minutes=5)  # a visit's clips start this long before it and end this long after
VISIT_CLIPS = 200


def visit_detail(db: Session, v: Visit) -> s.VisitDetail:
    end = v.departed_at or now()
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
                category=cast(s.Category, e.category),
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
    end = v.departed_at or now()
    return s.VisitOut(
        uuid=v.uuid,
        subject=v.subject.name,
        subject_uuid=v.subject.uuid,
        camera=v.camera.name,
        arrived_at=v.arrived_at,
        last_seen_at=v.last_seen_at,
        departed_at=v.departed_at,
        departure_reason=cast(s.DepartureReason | None, v.departure_reason),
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
        summary=v.summary.text if v.summary else None,
    )


def summary(row: Summary) -> s.SummaryOut:
    """A day's row."""
    return s.SummaryOut.model_validate(row)


PATTERN_VISITS = 3  # fewer say nothing about habits


def subject_stats(
    days: list[tuple[date, int, Decimal, Decimal]],
    habits: tuple[float | None, float | None],
    first_week: date,
    weeks: int,
) -> s.SubjectStats:
    """`days` begin no later than the first week; months may reach back further than it."""
    per_week = dict.fromkeys((first_week + timedelta(weeks=n) for n in range(weeks)), 0)
    months: dict[date, s.MonthTotal] = {}
    weekdays: Counter[int] = Counter()
    for day, visits, paid, owed in days:
        first = day.replace(day=1)
        month = months.setdefault(
            first,
            s.MonthTotal(month=first, visits=0, paid_total=Decimal(0), unpaid_total=Decimal(0)),
        )
        month.visits += visits
        month.paid_total += paid
        month.unpaid_total += owed
        if day >= first_week:
            per_week[day - timedelta(days=day.weekday())] += visits
            weekdays[day.weekday()] += visits
    enough = sum(weekdays.values()) >= PATTERN_VISITS
    minutes, clock = habits if enough else (None, None)
    most = max(weekdays.values(), default=0)
    return s.SubjectStats(
        per_week=[s.WeekCount(week_start=w, visits=n) for w, n in per_week.items()],
        # A usual day has two visits or more, and half as many as the busiest.
        usual_weekdays=sorted(d for d, n in weekdays.items() if enough and n >= max(2, most / 2)),
        usual_arrival=None
        if clock is None
        else f"{int(clock) // 3600:02}:{int(clock) // 60 % 60:02}",
        median_minutes=None if minutes is None else round(minutes),
        per_month=list(months.values()),
    )


def subject(
    row: Subject, examples: tuple[int, int], here_since: datetime | None, last: datetime | None
) -> s.SubjectOut:
    return s.SubjectOut(
        uuid=row.uuid,
        name=row.name,
        kind=cast(s.SubjectKind, row.kind),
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


def stay_report(row: Summary, turnover: list[Visit]) -> s.StayReportOut:
    """The row of a stay report, with its stay."""
    stay = cast(Stay, row.stay)
    return s.StayReportOut(
        uuid=stay.uuid,
        state=cast(Literal["guests", "owner"], stay.state),
        starts_at=row.starts_at,
        ends_at=row.ends_at,
        facts=row.facts,
        text=row.text,
        written_by=row.written_by,
        status=cast(Literal["pending", "done"], row.status),
        turnover=[visit(v) for v in turnover],
    )
