"""The Setup page says where the models run, not where they were asked to run."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.services import status
from ring_detector.vision import clip, detector, onnx
from ring_detector.worker import Worker

CUDA, CPU = "CUDAExecutionProvider", "CPUExecutionProvider"


def settings(tmp_path: Path, device: str = "cuda") -> Settings:
    for name in (detector.MODEL, clip.VISION_MODEL, clip.TEXT_MODEL, clip.TOKENIZER):
        (tmp_path / name).write_bytes(b"")
    return Settings(_env_file=None, models_dir=tmp_path, onnx_device=device)


def card_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """ONNX Runtime opens the model on the processor when it cannot use the graphics card."""

    class Session:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def get_providers(self) -> list[str]:
            return [CPU]

    monkeypatch.setattr(onnx.ort, "InferenceSession", Session)
    monkeypatch.setattr(onnx.ort, "preload_dlls", lambda **_: None)
    monkeypatch.setattr(onnx, "opened", {})


def test_what_a_model_got_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card_fails(monkeypatch)
    given = settings(tmp_path)
    onnx.open_model(given, detector.MODEL)
    onnx.open_model(given, clip.TEXT_MODEL, gpu=False)  # meant for the processor
    assert onnx.opened == {detector.MODEL: CPU}


def test_the_processor_by_choice_is_recorded_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    card_fails(monkeypatch)
    onnx.open_model(settings(tmp_path, "cpu"), detector.MODEL)
    assert onnx.opened == {detector.MODEL: CPU}


def test_the_worker_reports_what_it_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(onnx, "opened", {detector.MODEL: CPU})
    saved: dict[str, Any] = {}
    worker = Worker.__new__(Worker)  # no models, no Ring: only what the heartbeat needs
    worker._busy, worker._settings = {}, settings(tmp_path)
    monkeypatch.setattr(worker, "_save", saved.__setitem__)
    asyncio.run(worker._heartbeat())
    assert saved["models"] == {"device": "cuda", "models": {detector.MODEL: CPU}}


@pytest.mark.parametrize(
    ("asked", "got", "state", "words"),
    [
        ("cuda", {detector.MODEL: CUDA}, "ok", "graphics card"),
        ("cuda", {detector.MODEL: CUDA, "arcface.onnx": CPU}, "error", "arcface.onnx"),
        ("cpu", {detector.MODEL: CPU}, "ok", "processor"),
        (None, {}, "todo", "not reported"),
    ],
)
def test_the_check_says_where_the_models_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    asked: str | None,
    got: dict[str, str],
    state: str,
    words: str,
) -> None:
    saved = None if asked is None else SimpleNamespace(value={"device": asked, "models": got})
    monkeypatch.setattr(alerts, "get_state", lambda *_: saved)
    # The API's own ONNX_DEVICE says nothing: compose sets it for the worker only.
    for own in ("cpu", "cuda"):
        check = status._models(cast(Session, None), settings(tmp_path, own))
        assert (check.state, words in check.detail) == (state, True), own
