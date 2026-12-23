"""CLIP ViT-B/32 (OpenAI weights, int8 ONNX): pictures and words in one space."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from tokenizers import Tokenizer

from ring_detector.config import Settings
from ring_detector.vision.frames import Image
from ring_detector.vision.onnx import open_model

VISION_MODEL = "clip_vision_int8.onnx"
TEXT_MODEL = "clip_text_int8.onnx"
TOKENIZER = "clip_tokenizer.json"
# https://huggingface.co/openai/clip-vit-base-patch32/blob/main/preprocessor_config.json
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
MAX_TOKENS = 77
BATCH = 16
# The 8-bit graph gains little on a graphics card (72 against 88 ms a picture).
ON_GPU = False
BEAR_FIRST = 0.4  # a bear wins at this share: missing one costs more

NO_ANIMAL = "nothing"
WILDLIFE = {
    "bear": "a photo of a black bear",
    "deer": "a photo of a deer",
    "raccoon": "a photo of a raccoon",
    "dog": "a photo of a dog",
    "cat": "a photo of a cat",
    "fox": "a photo of a fox",
    "coyote": "a photo of a coyote",
    "bobcat": "a photo of a bobcat",
    "squirrel": "a photo of a squirrel",
    "turkey": "a photo of a wild turkey",
    "bird": "a photo of a bird",
    "skunk": "a photo of a skunk",
    NO_ANIMAL: "a photo of an object with no animal",
}


def unit(v: np.ndarray) -> np.ndarray:
    return np.asarray(v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9))


def softmax_first(image: np.ndarray, texts: np.ndarray) -> float:
    """How strongly the first text wins over the others, with CLIP's own temperature of 100."""
    z = 100 * texts @ image
    z = np.exp(z - z.max())
    return float(z[0] / z.sum())


class ImageEncoder:
    def __init__(self, settings: Settings) -> None:
        self._session = open_model(settings, VISION_MODEL, gpu=ON_GPU)

    def encode(self, images: list[Image]) -> np.ndarray:
        """One unit vector per image, shape (n, 512)."""
        out = [np.zeros((0, 512), np.float32)]
        for start in range(0, len(images), BATCH):
            batch = np.stack(
                [
                    cv2.resize(i, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                    for i in images[start : start + BATCH]
                ]
            )
            x = ((batch.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)
            out.append(np.asarray(self._session.run(None, {"pixel_values": x})[0]))
        return unit(np.concatenate(out))


class TextEncoder:
    def __init__(self, settings: Settings) -> None:
        self._session = open_model(settings, TEXT_MODEL, gpu=ON_GPU)
        self._tokenizer = Tokenizer.from_file(str(settings.models_dir / TOKENIZER))
        self._tokenizer.enable_truncation(MAX_TOKENS)
        self._one = lru_cache(maxsize=512)(self._encode)

    def _encode(self, text: str) -> np.ndarray:
        ids = np.array([self._tokenizer.encode(text).ids], np.int64)
        return unit(np.asarray(self._session.run(None, {"input_ids": ids})[0])[0])

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts])


def name_animal(image: np.ndarray, text: TextEncoder) -> tuple[str, float]:
    """The animal in a crop. A bear wins on a weaker score: missing one costs more."""
    names = list(WILDLIFE)
    z = 100 * text.encode(list(WILDLIFE.values())) @ image
    p = np.exp(z - z.max())
    p /= p.sum()
    if p[names.index("bear")] >= BEAR_FIRST:
        return "bear", float(p[names.index("bear")])
    best = int(p.argmax())
    return names[best], float(p[best])
