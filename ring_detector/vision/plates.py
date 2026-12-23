"""Licence plates with fast-alpr (https://github.com/ankandrew/fast-alpr)."""

from __future__ import annotations

from statistics import mean

from ring_detector.vision.frames import Image

MIN_CONFIDENCE = 0.85
MIN_WIDTH = 200  # a plate on a smaller crop has too few pixels to read
PLATE_FINDER = "yolo-v9-t-384-license-plate-end2end"
PLATE_READER = "cct-xs-v2-global-model"
PLATE_PROVIDER = "CPUExecutionProvider"


class PlateReader:
    def __init__(self) -> None:
        # Here, not at the top: the API names these models without loading the library.
        from fast_alpr import ALPR

        cpu = [PLATE_PROVIDER]
        self._alpr = ALPR(
            detector_model=PLATE_FINDER,
            detector_providers=cpu,
            ocr_model=PLATE_READER,
            ocr_providers=cpu,
        )

    def read(self, vehicle: Image) -> str | None:
        if vehicle.shape[1] < MIN_WIDTH:
            return None
        best: tuple[float, str] | None = None
        for result in self._alpr.predict(vehicle):
            if result.ocr is None or not result.ocr.text:
                continue
            c = result.ocr.confidence
            confidence = mean(c) if isinstance(c, list) else float(c)
            if confidence >= MIN_CONFIDENCE and (best is None or confidence > best[0]):
                best = (confidence, result.ocr.text)
        return best[1] if best else None
