"""The house: overview, cameras, visits, and the vehicles and people it knows."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Annotated, Any, cast
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from ring_detector.api import present, schemas
from ring_detector.api.deps import Config, Db, Files, found, need_offsets
from ring_detector.config import Settings
from ring_detector.db import activity, alerts, people, summaries
from ring_detector.db import events as ev
from ring_detector.db.models import Stay, Subject
from ring_detector.services import house, paylog, stay_report, subjects, teach, visit_edits
from ring_detector.services.days import day_bounds, day_start, now, week_start
from ring_detector.services.pipeline import Pipeline

router = APIRouter()

JPEG: dict[int | str, dict[str, Any]] = {200: {"content": {"image/jpeg": {}}}}
NOTABLE = timedelta(days=7)
TODAY_MARKS = 200


@router.get("/overview", tags=["house"])
def overview(db: Db, settings: Config) -> schemas.Overview:
    """Who is there now, what needs paying, what today brought and what mattered lately."""
    latest = ev.page(db, ev.EventFilter(), None, 1)
    pictures = ev.latest_pictures(db)
    at = now()
    today = at.astimezone(settings.tz).date()
    since, until = day_bounds(today, settings.tz)
    week = day_start(week_start(today), settings.tz)
    told = summaries.latest_day(db)
    return schemas.Overview(
        summary=present.summary(told) if told else None,
        house=_house(db, settings),
        cameras=[present.overview_camera(c, pictures.get(c.id)) for c in ev.cameras(db)],
        here_now=[present.visit(v) for v in people.open_visits(db)],
        to_pay=[present.visit(v) for v in people.visits(db, unpaid=True, limit=20)],
        known_lately=present.known_lately(
            people.last_visits(db), people.visits_by_subject(db, week)
        ),
        today=schemas.Today(
            starts_at=since,
            ends_at=until,
            counts=present.category_counts(ev.counts_since(db, since, until)),
            marks=present.marks(db, since, until, TODAY_MARKS)[0],
            visits=[present.visit_span(v) for v in activity.visits_during(db, since, until)],
        ),
        notable=present.events(db, ev.notable(db, 12, at - NOTABLE)),
        scenes=[
            w.name
            for w in alerts.watches(db, enabled_only=True)
            if w.kind == "scene" and w.scene_on
        ],
        last_event_at=latest[0].occurred_at if latest else None,
    )


@router.put("/house", tags=["house"])
def set_house(edit: schemas.HouseEdit, db: Db, settings: Config, files: Files) -> schemas.HouseOut:
    """Says who has the house. A state holds until a booking begins or ends."""
    ended = Pipeline(settings, files).stay_ended
    house.set_by_hand(db, settings, edit.state, now(), ended)
    return _house(db, settings)


@router.get("/stays", tags=["house"])
def list_stays(
    db: Db, cursor: UUID | None = None, limit: Annotated[int, Query(ge=1, le=50)] = 10
) -> schemas.StayReportPage:
    """The end-of-stay reports, the last ended first."""
    rows = summaries.stay_reports(db, cursor, limit + 1)
    more = len(rows) > limit
    rows = rows[:limit]
    cleans = stay_report.turnovers(db, rows)
    return schemas.StayReportPage(
        items=[present.stay_report(r, cleans[r.id]) for r in rows],
        next=cast("Stay", rows[-1].stay).uuid if more else None,
    )


def _house(db: Session, settings: Settings) -> schemas.HouseOut:
    state = house.house_state(db, now())
    return schemas.HouseOut(**asdict(state), calendar=settings.ical_url is not None)


# --- Cameras ---


@router.get("/cameras", tags=["cameras"])
def list_cameras(db: Db) -> list[schemas.CameraOut]:
    pictures = ev.latest_pictures(db)
    return [present.camera(c, pictures.get(c.id)) for c in ev.cameras(db)]


@router.post("/cameras/{uuid}/snapshot", status_code=202, tags=["cameras"])
def request_snapshot(uuid: UUID, db: Db) -> schemas.CameraOut:
    """Asks the camera for a new picture. It takes a few seconds; read the camera again."""
    camera = found(ev.get_camera(db, uuid), "camera", uuid)
    if camera.ring_id is None:
        raise HTTPException(409, "This camera only has imported clips")
    camera.snapshot_requested_at, camera.snapshot_error = now(), None
    return present.camera(camera, ev.latest_pictures(db).get(camera.id))


@router.get(
    "/cameras/{uuid}/snapshot", tags=["cameras"], response_class=FileResponse, responses=JPEG
)
def last_snapshot(uuid: UUID, db: Db, files: Files) -> FileResponse:
    camera = found(ev.get_camera(db, uuid), "camera", uuid)
    path = files.path(camera.snapshot_path) if camera.snapshot_path else None
    if path is None or not path.is_file():
        raise HTTPException(404, "No picture was taken yet")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


# --- Visits ---


@router.get("/visits", tags=["visits"])
def list_visits(
    db: Db,
    subject: UUID | None = None,
    since: Annotated[datetime | None, Query(alias="from")] = None,
    until: Annotated[datetime | None, Query(alias="to", description="Arrived before this")] = None,
    unpaid: bool = False,
    paid: Annotated[bool | None, Query(description="Only paid, or only not paid")] = None,
    cursor: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> schemas.VisitPage:
    need_offsets(since, until)
    rows = people.visits(
        db,
        subject=subject,
        since=since,
        until=until,
        unpaid=unpaid,
        paid=paid,
        after=cursor,
        limit=limit + 1,
    )
    more = len(rows) > limit
    rows = rows[:limit]
    return schemas.VisitPage(
        items=[present.visit(v) for v in rows], next=rows[-1].uuid if more else None
    )


@router.get(
    "/visits.csv",
    tags=["visits"],
    response_class=StreamingResponse,
    responses={200: {"content": {"text/csv": {}}}},
)
def export_visits(
    settings: Config,
    subject: UUID | None = None,
    since: Annotated[datetime | None, Query(alias="from")] = None,
    until: Annotated[datetime | None, Query(alias="to", description="Arrived before this")] = None,
    unpaid: bool = False,
) -> StreamingResponse:
    """The pay log: the newest 5000 visits that match, newest first."""
    need_offsets(since, until)
    lines = paylog.export(settings.tz, subject=subject, since=since, until=until, unpaid=unpaid)
    return StreamingResponse(
        lines,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="pay-log.csv"'},
    )


@router.get("/visits/{uuid}", tags=["visits"])
def get_visit(uuid: UUID, db: Db) -> schemas.VisitDetail:
    """One stay: its clips, its pictures, and the visits before and after."""
    return present.visit_detail(db, found(people.get_visit(db, uuid), "visit", uuid))


@router.patch("/visits/{uuid}", tags=["visits"])
def edit_visit(
    uuid: UUID, edit: schemas.VisitEdit, db: Db, settings: Config, files: Files
) -> schemas.VisitOut:
    visit = found(people.get_visit(db, uuid), "visit", uuid)
    visit_edits.edit(db, settings, files, visit, **edit.model_dump())
    return present.visit(visit)


@router.delete("/visits/{uuid}", status_code=204, tags=["visits"])
def delete_visit(uuid: UUID, db: Db) -> None:
    """For a visit that was a mistake."""
    visit_edits.delete(db, found(people.get_visit(db, uuid), "visit", uuid))


# --- Known vehicles and people ---


@router.get("/subjects", tags=["subjects"])
def list_subjects(db: Db) -> list[schemas.SubjectOut]:
    return _subjects(db, people.subjects(db))


@router.post("/subjects", status_code=201, tags=["subjects"])
def add_subject(new: schemas.SubjectEdit, db: Db, settings: Config) -> schemas.SubjectOut:
    with _conflicts():
        subject = subjects.add(db, settings, _values(new))
    return _subjects(db, [subject])[0]


@router.get("/subjects/{uuid}", tags=["subjects"])
def get_subject(uuid: UUID, db: Db, settings: Config) -> schemas.SubjectDetail:
    """One subject, with its visits this week and month and what is still to pay."""
    subject = found(people.get_subject(db, uuid), "subject", uuid)
    today = now().astimezone(settings.tz).date()
    month, week = (day_start(d, settings.tz) for d in (today.replace(day=1), week_start(today)))
    visits, this_week, unpaid, total = people.visit_totals(db, subject.id, month, week)
    return schemas.SubjectDetail(
        **_subjects(db, [subject])[0].model_dump(),
        visits_this_month=visits,
        visits_this_week=this_week,
        unpaid_visits=unpaid,
        unpaid_total=total,
    )


@router.get("/subjects/{uuid}/stats", tags=["subjects"])
def subject_stats(
    uuid: UUID, db: Db, settings: Config, weeks: Annotated[int, Query(ge=1, le=52)] = 12
) -> schemas.SubjectStats:
    """When it usually comes and how long it stays, over the last weeks."""
    subject = found(people.get_subject(db, uuid), "subject", uuid)
    first_week = week_start(now().astimezone(settings.tz).date()) - timedelta(weeks=weeks - 1)
    # The month's totals are whole, so they reach back to the first of the month.
    month = day_start(first_week.replace(day=1), settings.tz)
    days = people.visits_per_day(db, subject.id, settings.timezone, month)
    habits = people.visit_habits(
        db, subject.id, settings.timezone, day_start(first_week, settings.tz)
    )
    return present.subject_stats(days, habits, first_week, weeks)


@router.put("/subjects/{uuid}", tags=["subjects"])
def edit_subject(uuid: UUID, edit: schemas.SubjectEdit, db: Db) -> schemas.SubjectOut:
    subject = found(people.get_subject(db, uuid), "subject", uuid)
    with _conflicts():
        subjects.edit(db, subject, _values(edit))
    return _subjects(db, [subject])[0]


@router.delete("/subjects/{uuid}", status_code=204, tags=["subjects"])
def delete_subject(uuid: UUID, db: Db, files: Files) -> None:
    """Forgets the subject with its examples and visits. Events stay."""
    subjects.forget(db, files, found(people.get_subject(db, uuid), "subject", uuid))


@router.get("/subjects/{uuid}/examples", tags=["subjects"])
def list_examples(uuid: UUID, db: Db) -> list[schemas.ExampleOut]:
    subject = found(people.get_subject(db, uuid), "subject", uuid)
    return [
        schemas.ExampleOut(
            uuid=e.uuid, positive=e.positive, automatic=e.automatic, has_crop=bool(e.crop_path)
        )
        for e in people.examples(db, subject.id)
    ]


@router.get("/subjects/{uuid}/visit", tags=["subjects"])
def visit_at(uuid: UUID, at: datetime, db: Db) -> schemas.VisitOut | None:
    """The visit of the subject that was going on at this time, if there was one."""
    subject = found(people.get_subject(db, uuid), "subject", uuid)
    visit = people.visit_at(db, subject.id, at)
    return present.visit(visit) if visit else None


@router.post("/subjects/{uuid}/examples", tags=["subjects"])
def teach_subject(
    uuid: UUID, given: schemas.TeachIn, db: Db, files: Files, settings: Config
) -> schemas.TeachOut:
    """This crop is, or is not, the subject. Applies to recent clips as well."""
    subject = found(people.get_subject(db, uuid), "subject", uuid)
    detection, frame = found(ev.get_detection(db, given.detection), "detection", given.detection)
    try:
        n = teach.teach(db, files, settings, subject, detection, frame, given.positive)
    except teach.CannotTeach as err:
        raise HTTPException(409, str(err)) from err
    return schemas.TeachOut(matches=n)


@router.get("/review", tags=["subjects"])
def review_queue(
    db: Db,
    settings: Config,
    cursor: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 5,
) -> schemas.ReviewPage:
    """Matches the monitor is not sure of, to answer with "teach". Newest clip first. A page can
    be empty and still have a cursor."""
    return schemas.ReviewPage.model_validate(teach.review(db, settings, cursor, limit))


@router.get("/examples/{uuid}/crop", tags=["subjects"], response_class=Response, responses=JPEG)
def example_crop(uuid: UUID, db: Db, files: Files) -> Response:
    example = found(people.get_example(db, uuid), "example", uuid)
    path = files.path(example.crop_path) if example.crop_path else None
    if path is None or not path.is_file():
        raise HTTPException(404, "This example has no picture")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private"})


@router.delete("/examples/{uuid}", tags=["subjects"])
def delete_example(uuid: UUID, db: Db, files: Files, settings: Config) -> schemas.TeachOut:
    example = found(people.get_example(db, uuid), "example", uuid)
    return schemas.TeachOut(matches=teach.unteach(db, files, settings, example))


def _values(edit: schemas.SubjectEdit) -> dict[str, object]:
    return edit.model_dump() | {"pay_url": str(edit.pay_url)}


@contextlib.contextmanager
def _conflicts() -> Iterator[None]:
    try:
        yield
    except subjects.Refused as err:
        raise HTTPException(409, str(err)) from err


def _subjects(db: Session, rows: list[Subject]) -> list[schemas.SubjectOut]:
    counts = people.example_counts(db)
    here = {v.subject_id: v.arrived_at for v in people.open_visits(db)}
    last = people.last_seen(db)
    return [
        present.subject(s, counts.get(s.id, (0, 0)), here.get(s.id), last.get(s.id)) for s in rows
    ]
