"""Events, their media, and the crops in them."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

import cv2
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse

from ring_detector.api import present, schemas
from ring_detector.api.deps import Config, Db, Files, Text, found, need_offsets
from ring_detector.db import events as ev
from ring_detector.services import describers, teach
from ring_detector.services.days import now
from ring_detector.services.storage import Archive
from ring_detector.vision.frames import encode_jpeg

router = APIRouter(tags=["events"])

CACHE = {"Cache-Control": "private, max-age=31536000, immutable"}
MIN_SIMILARITY = 0.22  # below this CLIP matches words to anything
JPEG: dict[int | str, dict[str, Any]] = {200: {"content": {"image/jpeg": {}}}}
MP4: dict[int | str, dict[str, Any]] = {200: {"content": {"video/mp4": {}}}}
Width = Annotated[int | None, Query(ge=80, le=1280, description="Scale the picture to this width")]


@router.get("/events")
def list_events(
    db: Db,
    text: Text,
    since: Annotated[datetime | None, Query(alias="from")] = None,
    until: Annotated[datetime | None, Query(alias="to")] = None,
    camera: UUID | None = None,
    category: schemas.Category | None = None,
    subject: UUID | None = None,
    starred: bool = False,
    q: Annotated[str, Query(max_length=200, description="Words, matched to the pictures")] = "",
    cursor: UUID | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> schemas.EventPage:
    """Newest first. With `q`, best match first and one page only."""
    need_offsets(since, until)
    where = ev.EventFilter(since, until, camera, category, subject, starred)
    if q.strip():
        vector = text().encode([f"a photo of {q.strip()}"])[0]
        hits = ev.search(db, q.strip(), vector, where, limit, MIN_SIMILARITY)
        return schemas.EventPage(items=present.found(db, hits), next=None)
    rows = ev.page(db, where, cursor, limit + 1)
    more = len(rows) > limit
    rows = rows[:limit]
    return schemas.EventPage(
        items=present.events(db, rows), next=rows[-1].uuid if more and rows else None
    )


@router.get("/events/{uuid}")
def get_event(uuid: UUID, db: Db, settings: Config) -> schemas.EventDetail:
    event = found(ev.get_event(db, uuid, full=True), "event", uuid)
    return present.event_detail(db, event, settings)


@router.patch("/events/{uuid}")
def edit_event(uuid: UUID, edit: schemas.EventEdit, db: Db) -> schemas.EventOut:
    """A starred event is never cleaned up."""
    event = found(ev.get_event(db, uuid), "event", uuid)
    event.starred = edit.starred
    return present.events(db, [event])[0]


@router.post("/events/{uuid}/retry", status_code=202)
def retry_event(uuid: UUID, db: Db) -> schemas.EventOut:
    """Analyses an event that failed once more."""
    event = found(ev.get_event(db, uuid), "event", uuid)
    if event.status != "failed":
        raise HTTPException(409, "Only an event that failed can be tried again")
    event.status, event.error, event.attempts = "pending", None, 0
    event.next_try_at = now()
    return present.events(db, [event])[0]


@router.post(
    "/events/describe",
    status_code=202,
    responses={409: {"model": schemas.Problem, "description": "No vision model is set up"}},
)
def describe_older(
    asked: schemas.DescribeOlder, db: Db, settings: Config
) -> schemas.DescribeQueued:
    """Describes the clips of the last days that have no description."""
    if not describers.ready(db, settings):
        raise HTTPException(409, "No vision model is set up")
    since = now() - timedelta(days=asked.days)
    return schemas.DescribeQueued(queued=ev.queue_descriptions(db, since))


@router.post("/events/{uuid}/describe", status_code=202)
def describe_event(uuid: UUID, db: Db, settings: Config) -> schemas.EventOut:
    if not describers.ready(db, settings):
        raise HTTPException(409, "No vision model is set up")
    event = found(ev.get_event(db, uuid), "event", uuid)
    if event.poster_frame_id is None:
        raise HTTPException(409, "This event has no pictures")
    event.describe_status = "pending"
    event.attempts, event.next_try_at = 0, now()
    return present.events(db, [event])[0]


@router.get("/events/{uuid}/poster", response_class=Response, responses=JPEG)
def poster(uuid: UUID, db: Db, files: Files, w: Width = None) -> Response:
    event = found(ev.get_event(db, uuid), "event", uuid)
    return _picture(files, ev.poster_path(db, event), w)


@router.get("/events/{uuid}/clip", response_class=FileResponse, responses=MP4)
def clip(uuid: UUID, db: Db, files: Files) -> FileResponse:
    event = found(ev.get_event(db, uuid), "event", uuid)
    path = files.path(event.clip_path) if event.clip_path else None
    if path is None or not path.is_file():
        raise HTTPException(404, "The clip is no longer stored")
    return FileResponse(path, media_type="video/mp4", headers=CACHE)


@router.get("/frames/{uuid}", response_class=Response, responses=JPEG)
def frame(uuid: UUID, db: Db, files: Files, w: Width = None) -> Response:
    return _picture(files, found(ev.get_frame(db, uuid), "frame", uuid).path, w)


@router.get("/detections/unnamed")
def unnamed_sightings(
    db: Db,
    settings: Config,
    kind: Literal["vehicle", "person"] = "vehicle",
    limit: Annotated[int, Query(ge=1, le=50)] = 12,
) -> list[schemas.UnnamedSighting]:
    """Vehicles or people seen lately that nobody has named, the most often seen first."""
    return [
        schemas.UnnamedSighting(
            detection=g.detection.uuid,
            event=g.event,
            at=g.at,
            label=g.detection.label,
            times_seen=len(g.events),
        )
        for g in teach.unnamed(db, settings, kind)[:limit]
    ]


@router.get("/detections/{uuid}/crop", response_class=Response, responses=JPEG)
def crop(uuid: UUID, db: Db, files: Files) -> Response:
    detection, frame = found(ev.get_detection(db, uuid), "detection", uuid)
    image = teach.cut(files, detection, frame)
    if image is None:
        raise HTTPException(404, "The picture is no longer stored")
    return Response(encode_jpeg(image, 85, 480), media_type="image/jpeg", headers=CACHE)


@router.get("/detections/{uuid}/similar")
def similar(
    uuid: UUID, db: Db, limit: Annotated[int, Query(ge=1, le=50)] = 24
) -> list[schemas.SimilarOut]:
    """Other events with something that looks like this crop."""
    detection, _ = found(ev.get_detection(db, uuid), "detection", uuid)
    if detection.embedding is None:
        return []
    hits = ev.similar(db, detection, limit)
    shown = present.events(db, [e for _, e, _ in hits])
    return [
        schemas.SimilarOut(detection_uuid=d.uuid, similarity=score, event=e)
        for (d, _, score), e in zip(hits, shown, strict=True)
    ]


def _picture(files: Archive, relative: str | None, width: int | None) -> Response:
    path: Path | None = files.path(relative) if relative else None
    if path is None or not path.is_file():
        raise HTTPException(404, "The picture is no longer stored")
    if width is None:
        return FileResponse(path, media_type="image/jpeg", headers=CACHE)
    image = cv2.imread(str(path))
    if image is None:
        raise HTTPException(404, "The picture cannot be read")
    return Response(encode_jpeg(image, 80, width), media_type="image/jpeg", headers=CACHE)
