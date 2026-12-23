"""The owner's alerts: what they look for, and how the words score before saving."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ring_detector.db import events as ev
from ring_detector.db.models import Event, Watch
from ring_detector.services import pipeline
from ring_detector.vision.clip import TextEncoder

TRY_FRAMES = 3000
TRY_HITS = 12
SCENE_QUESTION = ("kind", "prompt", "contrast", "threshold")


class Incomplete(Exception):
    """The alert does not say what to look for."""


class NameTaken(Exception):
    """Another alert has this name."""


def add(db: Session, values: dict[str, Any]) -> Watch:
    _check(values)
    return _save(db, Watch(**values))


def edit(db: Session, watch: Watch, values: dict[str, Any]) -> Watch:
    _check(values)
    # "True now" belongs to the old question; the new one starts from false.
    if any(values[k] != getattr(watch, k) for k in SCENE_QUESTION):
        watch.scene_on = False
    for key, value in values.items():
        setattr(watch, key, value)
    return _save(db, watch)


def delete(db: Session, watch: Watch) -> None:
    db.delete(watch)


def try_words(db: Session, values: dict[str, Any], text: TextEncoder) -> list[tuple[float, Event]]:
    """How the words score on recent clips, the best first."""
    watch = Watch(**values)
    texts = pipeline.watch_texts(watch, text)
    frames: dict[int, list[np.ndarray]] = {}
    for event_id, vector in ev.recent_vectors(db, TRY_FRAMES, crops=watch.kind == "object"):
        frames.setdefault(event_id, []).append(vector)
    score = pipeline.scene_score if watch.kind == "scene" else pipeline.thing_score
    scored = [(score(np.stack(v), texts), event_id) for event_id, v in frames.items()]
    best = sorted(scored, reverse=True)[:TRY_HITS]
    rows = ev.events_by_id(db, [event_id for _, event_id in best])
    return [(s, rows[event_id]) for s, event_id in best]


def _check(values: dict[str, Any]) -> None:
    if values["kind"] == "scene" and not values["prompt"]:
        raise Incomplete("Describe what the picture should show")
    if values["kind"] == "object" and not (values["label"] or values["prompt"]):
        raise Incomplete("Say what to look for")


def _save(db: Session, watch: Watch) -> Watch:
    db.add(watch)
    try:
        db.flush()
    except IntegrityError as err:
        raise NameTaken(f"There is already an alert called {watch.name}") from err
    db.refresh(watch)
    return watch
