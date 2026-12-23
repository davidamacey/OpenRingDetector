"""The vehicles and people the owner named."""

from __future__ import annotations

from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import people
from ring_detector.db.models import Subject
from ring_detector.services.storage import Archive


class Refused(Exception):
    """The change does not fit the settings or what is already there."""


def add(db: Session, settings: Settings, values: dict[str, Any]) -> Subject:
    if values["kind"] == "person" and not settings.face_recognition:
        raise Refused("Recognising people is off. Set FACE_RECOGNITION=true in .env")
    subject = Subject(**values)
    db.add(subject)
    _flush(db, values["name"])
    return subject


def edit(db: Session, subject: Subject, values: dict[str, Any]) -> None:
    if values["kind"] != subject.kind:
        raise Refused("A vehicle cannot become a person, or a person a vehicle")
    for key, value in values.items():
        setattr(subject, key, value)
    _flush(db, values["name"])


def forget(db: Session, archive: Archive, subject: Subject) -> None:
    """Forgets the subject with its examples and visits. Events stay."""
    crops = [e.crop_path for e in people.examples(db, subject.id) if e.crop_path]
    db.delete(subject)
    db.flush()
    people.refresh_known(db)
    for crop in crops:
        archive.remove(crop)


def _flush(db: Session, name: str) -> None:
    try:
        db.flush()
    except IntegrityError as err:
        raise Refused(f"There is already something called {name}") from err
