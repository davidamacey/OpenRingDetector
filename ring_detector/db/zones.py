"""Queries on the areas drawn on the camera pictures."""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ring_detector.db.models import Camera, Zone
from ring_detector.services.analysis import Polygon, Zones


def of_camera(db: Session, camera_id: int) -> list[Zone]:
    return list(db.scalars(select(Zone).where(Zone.camera_id == camera_id).order_by(Zone.id)))


def load(db: Session, camera_id: int) -> Zones:
    """The camera's areas as the analysis reads them."""
    rows = of_camera(db, camera_id)

    def polygons(kind: str) -> tuple[Polygon, ...]:
        return tuple(tuple((x, y) for x, y in z.points) for z in rows if z.kind == kind)

    return Zones(ignore=polygons("ignore"), parking=polygons("parking"))


def replace(db: Session, camera_id: int, drawn: Iterable[tuple[str, list[list[float]]]]) -> None:
    """(kind, points) pairs take the place of all the camera's areas."""
    db.execute(delete(Zone).where(Zone.camera_id == camera_id))
    db.add_all(Zone(camera_id=camera_id, kind=kind, points=points) for kind, points in drawn)
    db.flush()


def counts(db: Session) -> list[tuple[str, str]]:
    """(camera, kind) of every area, by camera name. A home has a handful."""
    rows = db.execute(
        select(Camera.name, Zone.kind)
        .join(Zone, Zone.camera_id == Camera.id)
        .order_by(Camera.name, Zone.id)
    )
    return [(camera, kind) for camera, kind in rows]
