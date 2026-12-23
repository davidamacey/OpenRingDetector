"""The "How it works" page and the per-clip "How this clip was analysed" panel."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db.models import Subject
from ring_detector.db.session import session_scope
from ring_detector.services.timing import Lately

from .conftest import clip, thing, vehicle

pytestmark = pytest.mark.db

ORDER = [
    "ring",
    "download",
    "decode",
    "detect",
    "embed",
    "faces",
    "plates",
    "match",
    "describe",
    "visits",
    "alerts",
]


def stages(client: TestClient) -> dict[str, Any]:
    answer = client.get("/api/pipeline")
    assert answer.status_code == 200, answer.text
    return {s["key"]: s for s in answer.json()["stages"]}


def test_the_stages_come_in_order_with_their_models_and_settings(
    client: TestClient, config: Settings
) -> None:
    config.detector_threshold = 0.45
    found = stages(client)
    assert list(found) == ORDER
    detect = found["detect"]
    [yolo] = detect["models"]
    assert (yolo["name"], yolo["file"]) == ("YOLO26s", "yolo26s.onnx")
    assert {"key": "DETECTOR_THRESHOLD", "label": "Confidence threshold", "value": "0.45"} in (
        detect["settings"]
    )
    assert any("person" in fact and "truck" in fact for fact in detect["facts"])
    assert found["faces"]["on"] is False  # FACE_RECOGNITION is off by default


def test_a_device_is_only_what_the_worker_reported(client: TestClient) -> None:
    before = stages(client)
    assert before["detect"]["models"][0]["device"] is None  # not reported yet
    # The 8-bit CLIP is opened with the processor's provider only.
    assert {m["device"] for m in before["embed"]["models"]} == {"Processor"}
    with session_scope() as db:
        got = {"yolo26s.onnx": "CUDAExecutionProvider"}
        alerts.set_state(db, "models", {"device": "cuda", "models": got})
    after = client.get("/api/pipeline").json()
    [yolo] = next(s for s in after["stages"] if s["key"] == "detect")["models"]
    assert yolo["device"] == "Graphics card (CUDA)"
    assert after["devices_at"] is not None


def test_timings_and_plates_come_from_the_worker_s_last_clips(client: TestClient) -> None:
    assert stages(client)["detect"]["timing"] is None
    lately = Lately()
    for ms in (40.0, 50.0, 60.0, 70.0, 200.0):
        lately.clip({"decode": 10.0, "detect": ms}, plates_tried=3, plates_read=0)
    with session_scope() as db:
        alerts.set_state(db, "timings", lately.summary())
    answer = client.get("/api/pipeline").json()
    detect = next(s for s in answer["stages"] if s["key"] == "detect")
    assert detect["timing"] == {"median_ms": 60.0, "p90_ms": 148.0, "clips": 5}
    assert answer["window"] == 100
    plates = [lim for lim in answer["limits"] if "plates" in lim["text"]]
    assert plates == [
        {
            "can": False,
            "text": "Reads no plates from this camera so far: none of 15 vehicle box(es) in the"
            " last 5 clips gave one",
        }
    ]


def test_the_description_says_where_the_pictures_go(client: TestClient, config: Settings) -> None:
    off = stages(client)["describe"]
    assert (off["on"], off["models"]) == (False, [])
    config.anthropic_api_key = SecretStr("key")
    on = stages(client)["describe"]
    assert on["on"] is True
    assert on["models"][0]["device"] == "Anthropic's servers"
    assert "The pictures leave this server for Anthropic's servers" in on["facts"]


def test_a_clip_tells_how_it_was_analysed(
    client: TestClient,
    config: Settings,
    happen: Any,
) -> None:
    with session_scope() as db:
        her = Subject(name="Alfa", kind="vehicle")
        db.add(her)
        db.flush()
        analysis = clip([vehicle(subject=her.id), thing("person", 0.7)], [thing("person", 0.8)])
        analysis.stages_ms = {"match": 1.0, "decode": 812.34, "detect": 95.0}
        analysis.plates_tried = 1
        uuid = happen(db, 0, analysis).uuid
    config.vehicle_threshold = 0.9  # changed later: the clip keeps the threshold it was held to
    shown = client.get(f"/api/events/{uuid}").json()["processing"]
    assert shown["frames"] == 2
    assert [(s["key"], s["ms"]) for s in shown["stages"]] == [
        ("decode", 812.3),
        ("detect", 95.0),
        ("match", 1.0),
    ]
    assert shown["found"] == [
        {"label": "person", "boxes": 2, "best_score": 0.8},
        {"label": "car", "boxes": 1, "best_score": 0.9},
    ]
    assert shown["matches"] == [
        {
            "subject": "Alfa",
            "kind": "vehicle",
            "score": 1.0,
            "threshold": 0.35,
            "sure": 0.6,
            "by_plate": False,
        }
    ]
    assert (shown["people"], shown["faces"], shown["plates_tried"]) == (2, 0, 1)
    assert shown["thresholds_then"] is True
    assert shown["written_by"] is None
