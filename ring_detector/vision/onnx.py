"""One way to open an ONNX model."""

from __future__ import annotations

import logging
from pathlib import Path

import onnxruntime as ort

from ring_detector.config import Settings

log = logging.getLogger(__name__)

CUDA = "CUDAExecutionProvider"
# The models this process asked the graphics card for, and what each got. The worker reports it.
opened: dict[str, str] = {}


class ModelMissing(Exception):
    """A model file is not on disk, or is not the expected one."""


def open_model(settings: Settings, name: str, *, gpu: bool = True) -> ort.InferenceSession:
    path: Path = settings.models_dir / name
    if not path.is_file():
        raise ModelMissing(f"{path} is missing; run scripts/download_models.sh")
    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.onnx_threads
    providers = ["CPUExecutionProvider"]
    if gpu and settings.onnx_device == "cuda":
        ort.preload_dlls(directory="")  # the CUDA libraries that pip installed
        providers.insert(0, CUDA)
    session = ort.InferenceSession(str(path), options, providers=providers)
    if providers[0] == CUDA:
        opened[name] = session.get_providers()[0]
        if opened[name] != CUDA:
            log.warning("%s runs on the processor: the graphics card could not be used", name)
    return session
