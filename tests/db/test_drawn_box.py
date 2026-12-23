"""Teaching a vehicle from a box drawn on a clip's picture."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from ring_detector.api.deps import image_encoder
from ring_detector.db.models import Detection, Event, Subject, SubjectExample
from ring_detector.db.session import session_scope

from .conftest import clip, direction, vehicle

pytestmark = pytest.mark.db


class Pictures:
    """Stands in for the CLIP picture model."""

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        return np.stack([direction("alfa") for _ in images])


def teach_box(client: TestClient, subject: str, event: str, t_s: float = 0.0) -> Any:
    # conftest's vehicle() stands at x 100 to 300, y 100 to 220 of an 800 by 400 picture.
    box = {"x": 0.12, "y": 0.25, "w": 0.25, "h": 0.3}
    return client.post(
        f"/api/subjects/{subject}/examples/box", json={"event": event, "t_s": t_s, "box": box}
    )


def test_a_drawn_box_teaches_a_vehicle(client: TestClient, happen: Callable[..., Event]) -> None:
    cast(FastAPI, client.app).dependency_overrides[image_encoder] = lambda: Pictures
    with session_scope() as db:
        subject, person = (
            Subject(name="Housekeeper", kind="vehicle"),
            Subject(name="Ann", kind="person"),
        )
        db.add_all([subject, person])
        db.flush()
        mine, other = vehicle(), vehicle("beta", x=500)
        event = str(happen(db, 0, clip([mine, other])).uuid)
        ids = str(subject.uuid), str(person.uuid)

    answer = teach_box(client, ids[0], event)
    assert answer.status_code == 200, answer.text
    with session_scope() as db:
        rows = db.scalars(select(SubjectExample).order_by(SubjectExample.id)).all()
        found = {d.uuid: d.x for d in db.scalars(select(Detection))}
        # The box itself, then the other car as "not this one"; the car under the box is neither.
        assert [(e.positive, e.automatic, e.detection_uuid is None) for e in rows] == [
            (True, False, True),
            (False, True, False),
        ]
        assert found[rows[1].detection_uuid] > 0.5
        assert rows[0].crop_path

    assert teach_box(client, ids[1], event).status_code == 409
    assert teach_box(client, ids[0], event, t_s=60).status_code == 404
