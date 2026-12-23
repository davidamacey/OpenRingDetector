"""One way to open an ONNX model."""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort

from ring_detector.config import Settings


class ModelMissing(Exception):
    """A model file is not on disk, or is not the expected one."""


def open_model(settings: Settings, name: str) -> ort.InferenceSession:
    path: Path = settings.models_dir / name
    if not path.is_file():
        raise ModelMissing(f"{path} is missing; run scripts/download_models.sh")
    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.onnx_threads
    providers = ["CPUExecutionProvider"]
    if settings.onnx_device == "cuda":
        providers.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(str(path), options, providers=providers)
