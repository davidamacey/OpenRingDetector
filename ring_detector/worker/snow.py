"""The morning picture while snow is on the ground."""

from __future__ import annotations

import asyncio
from typing import Any

from ring_detector.db import events as ev
from ring_detector.db.session import session_scope
from ring_detector.services import snow
from ring_detector.services.analysis import Known
from ring_detector.worker.ring_link import RingLink


class Snow(RingLink):
    async def _morning_snow(self) -> bool:
        if self._connected.is_set():
            wanted = await asyncio.to_thread(self._snow_camera)
            if wanted:
                uuid, ring_id = wanted
                path = await self._take_snapshot(uuid, ring_id)
                if path:
                    await asyncio.to_thread(self._keep_snow, uuid, path)
        return False

    def _snow_camera(self) -> tuple[Any, int] | None:
        with session_scope() as db:
            camera = snow.wanted(db, self._settings, self._now())
            return (camera.uuid, camera.ring_id) if camera and camera.ring_id else None

    def _keep_snow(self, uuid: Any, path: str) -> None:
        file = self._archive.path(path)
        with self._models:
            analysis = self._analyzer.snapshot(file, Known())
        with session_scope() as db:
            camera = ev.get_camera(db, uuid)
            if camera:
                vectors = analysis.frames[0].embedding[None]
                text, tz = self._analyzer.text, self._settings.tz
                picture = file.read_bytes()
                snow.keep(db, self._archive, tz, camera, picture, vectors, text, self._now())
