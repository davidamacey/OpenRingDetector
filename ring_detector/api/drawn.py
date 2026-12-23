"""What the owner draws on pictures: areas on a camera, and a box around a vehicle on a clip."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException
from sqlalchemy.orm import Session

from ring_detector.api import present, schemas
from ring_detector.api.deps import Config, Db, Files, Pictures, found
from ring_detector.db import events as ev
from ring_detector.db import people, zones
from ring_detector.db.models import Camera
from ring_detector.services import teach

router = APIRouter()


@router.get("/cameras/{uuid}/zones", tags=["cameras"])
def get_zones(uuid: UUID, db: Db) -> schemas.CameraZones:
    """The camera's ignore and parking areas, and the newest picture to draw them on."""
    return _zones(db, found(ev.get_camera(db, uuid), "camera", uuid))


@router.put("/cameras/{uuid}/zones", tags=["cameras"])
def set_zones(uuid: UUID, edit: schemas.ZonesEdit, db: Db) -> schemas.CameraZones:
    """Replaces the camera's areas. Clips analysed from now on follow them."""
    camera = found(ev.get_camera(db, uuid), "camera", uuid)
    zones.replace(db, camera.id, ((z.kind, [list(p) for p in z.points]) for z in edit.zones))
    return _zones(db, camera)


@router.post("/subjects/{uuid}/examples/box", tags=["subjects"])
def teach_box(
    uuid: UUID,
    given: schemas.BoxTeachIn,
    db: Db,
    files: Files,
    settings: Config,
    encoder: Pictures,
) -> schemas.TeachOut:
    """The box on this picture is around the subject, a vehicle, whether it was detected or not."""
    subject = found(people.get_subject(db, uuid), "subject", uuid)
    event = found(ev.get_event(db, given.event), "event", given.event)
    frame = teach.frame_at(db, event.id, given.t_s)
    if frame is None:
        raise HTTPException(404, "No picture of this time is stored")
    box = given.box
    try:
        n = teach.teach_box(
            db, files, settings, encoder(), subject, frame, (box.x, box.y, box.w, box.h)
        )
    except teach.CannotTeach as err:
        raise HTTPException(409, str(err)) from err
    return schemas.TeachOut(matches=n)


def _zones(db: Session, camera: Camera) -> schemas.CameraZones:
    seen = ev.latest_pictures(db).get(camera.id)
    return schemas.CameraZones(
        zones=[schemas.ZoneOut.model_validate(z) for z in zones.of_camera(db, camera.id)],
        picture=present.overview_camera(camera, seen).picture,
    )
