"""Where files live. Paths in the database are relative to the archive folder."""

from __future__ import annotations

import contextlib
import os
import re
from datetime import date, datetime
from pathlib import Path
from uuid import UUID

from ring_detector.config import Settings


class OutsideArchive(Exception):
    """A stored path points outside the archive folder."""


class NotWritable(Exception):
    """Docker creates a missing folder for root, and the app does not run as root."""


def need_folders(*folders: Path) -> None:
    for folder in folders:
        with contextlib.suppress(OSError):
            folder.mkdir(parents=True, exist_ok=True)
        if not os.access(folder, os.W_OK | os.X_OK):
            raise NotWritable(
                f"Cannot write to {folder}. Docker creates a missing folder for root. Give the one "
                f"behind it (ARCHIVE_DIR or TOKENS_DIR in .env) to the app: "
                f"sudo chown -R {os.getuid()}:{os.getgid()} <folder>"
            )


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "camera"


class Archive:
    def __init__(self, settings: Settings) -> None:
        self.root = settings.archive_dir.resolve()
        self._tz = settings.tz

    def _day(self, folder: str, at: datetime) -> str:
        return f"{folder}/{at.astimezone(self._tz):%Y/%m/%d}"

    def clip(self, camera: str, at: datetime, event: UUID) -> str:
        time = at.astimezone(self._tz).strftime("%H%M%S")
        return f"{self._day('clips', at)}/{time}_{_slug(camera)}_{event.hex[:8]}.mp4"

    def frame(self, at: datetime, event: UUID, index: int) -> str:
        return f"{self._day('frames', at)}/{event.hex}/{index:02d}.jpg"

    def snapshot(self, camera: UUID) -> str:
        return f"snapshots/{camera.hex}.jpg"

    def example(self, subject: UUID, detection: UUID) -> str:
        return f"examples/{subject.hex}/{detection.hex}.jpg"

    def snow(self, day: date) -> str:
        return f"snow/{day:%Y/%m/%d}.jpg"

    def path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise OutsideArchive(relative)
        return path

    def write(self, relative: str, data: bytes) -> None:
        """Readers see the old file or the new one, never half of one."""
        path = self.path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        part.write_bytes(data)
        part.replace(path)

    def remove(self, relative: str) -> None:
        self.path(relative).unlink(missing_ok=True)
