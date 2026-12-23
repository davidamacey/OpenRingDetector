"""The wildlife log and the snow pictures."""

from __future__ import annotations

from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse

from ring_detector.api import schemas
from ring_detector.api.deps import Config, Db, Files, found
from ring_detector.db import snow as db_snow
from ring_detector.services import snow, wildlife
from ring_detector.services.days import now

router = APIRouter(tags=["wildlife"])

Month = Annotated[str | None, Query(pattern=r"^2\d{3}-(0[1-9]|1[0-2])$")]


@router.get("/wildlife")
def wildlife_log(
    db: Db,
    settings: Config,
    cursor: Month = None,
    limit: Annotated[int, Query(ge=1, le=12, description="Months in a page")] = 6,
) -> schemas.WildlifePage:
    """Wild animals by month, each with the pictures of its best clips."""
    months, older = wildlife.page(db, settings.timezone, cursor, limit, now())
    items = [schemas.WildlifeMonth.model_validate(m) for m in months]
    return schemas.WildlifePage(items=items, next=older)


@router.get("/snow")
def snow_report(
    db: Db,
    settings: Config,
    before: date | None = None,
    limit: Annotated[int, Query(ge=1, le=62)] = 14,
) -> schemas.SnowReport:
    """Whether there is snow on the ground, and the morning pictures of it."""
    watch = snow.watch(db)
    on = watch is not None and watch.scene_on
    rows = db_snow.pictures(db, before, limit + 1)
    shown = rows[:limit]
    newest = db_snow.pictures(db, None, 1)
    pictured = newest[0].taken_at if newest else None
    return schemas.SnowReport(
        on=on,
        line=snow.line(watch is not None, on, pictured, now(), settings.tz),
        items=[
            schemas.SnowPictureOut(uuid=p.uuid, day=p.day, at=p.taken_at, camera=p.camera.name)
            for p in shown
        ],
        next=shown[-1].day if len(rows) > limit else None,
    )


@router.get(
    "/snow/{uuid}/picture",
    response_class=FileResponse,
    responses={200: {"content": {"image/jpeg": {}}}},
)
def snow_picture(uuid: UUID, db: Db, files: Files) -> Response:
    picture = found(db_snow.get(db, uuid), "snow picture", uuid)
    path = files.path(picture.path)
    if not path.is_file():
        raise HTTPException(404, "The picture is no longer stored")
    return FileResponse(path, media_type="image/jpeg")
