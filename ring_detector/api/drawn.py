"""What the owner draws on pictures: the areas of a camera."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter
from sqlalchemy.orm import Session

from ring_detector.api import present, schemas
from ring_detector.api.deps import Db, found
from ring_detector.db import events as ev
from ring_detector.db import zones
from ring_detector.db.models import Camera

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


def _zones(db: Session, camera: Camera) -> schemas.CameraZones:
    seen = ev.latest_pictures(db).get(camera.id)
    return schemas.CameraZones(
        zones=[schemas.ZoneOut.model_validate(z) for z in zones.of_camera(db, camera.id)],
        picture=present.overview_camera(camera, seen).picture,
    )
