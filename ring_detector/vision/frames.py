"""Pick the frames of a clip worth looking at, and lay frames out on a contact sheet."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

Image = np.ndarray

SHEET_CELL = (480, 270)
SAMPLE_EVERY_S = 1


class ClipError(Exception):
    """The file is not a playable video."""


@dataclass
class ClipFrames:
    duration_s: float
    frames: list[tuple[float, Image]]  # (seconds, BGR), in time order
    decode_ms: float = 0.0


def pick_times(motion: list[float], max_frames: int) -> list[int]:
    """Indexes to keep: the first, the last two, then where most happens, spread over the clip."""
    n = len(motion)
    if n <= max_frames:
        return list(range(n))
    keep = {0, n - 2, n - 1}
    # Half by motion, never next to a frame already kept, so one long movement cannot take them all.
    for i in sorted(range(n), key=lambda i: motion[i], reverse=True):
        if len(keep) >= 3 + (max_frames - 3) // 2:
            break
        if not keep & {i - 1, i, i + 1}:
            keep.add(i)
    # The rest fill the widest gaps, so a still scene is covered too.
    while len(keep) < max_frames:
        order = sorted(keep)
        gap, start = max((b - a, a) for a, b in pairwise(order))
        keep.add(start + gap // 2)
    return sorted(keep)


def read_clip(path: Path, max_frames: int) -> ClipFrames:
    """Looks at one frame every `SAMPLE_EVERY_S` and keeps `max_frames` of them."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        if not cap.isOpened() or fps <= 0:
            raise ClipError(f"cannot read {path.name}")
        step = max(1, round(fps * SAMPLE_EVERY_S))
        small: list[Image] = []
        jpegs: list[tuple[float, Image]] = []
        index = 0
        while cap.grab():
            if index % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                    small.append(gray)
                    # A minute of raw 1080p frames is 500 MB; as JPEG it is a few.
                    jpegs.append(
                        (
                            index / fps,
                            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1],
                        )
                    )
            index += 1
    finally:
        cap.release()
    if not small:
        raise ClipError(f"no frames in {path.name}")
    background = np.median(np.stack(small), axis=0)
    motion = [float(np.abs(g - background).mean()) for g in small]
    frames = [
        (jpegs[i][0], cv2.imdecode(jpegs[i][1], cv2.IMREAD_COLOR))
        for i in pick_times(motion, max_frames)
    ]
    return ClipFrames(duration_s=index / fps, frames=[(t, f) for t, f in frames if f is not None])


def contact_sheet(frames: list[tuple[str, Image]], columns: int = 3) -> bytes:
    """A JPEG grid of captioned frames, in reading order."""
    cw, ch = SHEET_CELL
    rows = -(-len(frames) // columns)
    sheet = np.zeros((rows * ch, columns * cw, 3), np.uint8)
    for i, (caption, frame) in enumerate(frames):
        cell = cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_AREA)
        for color, width in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(
                cell,
                caption,
                (8, ch - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                width,
                cv2.LINE_AA,
            )
        r, c = divmod(i, columns)
        sheet[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = cell
    return encode_jpeg(sheet, 80)


def encode_jpeg(image: Image, quality: int = 85, width: int | None = None) -> bytes:
    if width and image.shape[1] > width:
        height = round(image.shape[0] * width / image.shape[1])
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
