"""How the monitor works: its stages, models, settings and timings."""

from __future__ import annotations

from fastapi import APIRouter

from ring_detector.api import schemas
from ring_detector.api.deps import Config, Db
from ring_detector.services import explain

router = APIRouter(tags=["system"])


@router.get("/pipeline")
def pipeline(db: Db, settings: Config) -> schemas.PipelineOut:
    """Each stage a clip goes through, in order, with where it runs and how long it takes."""
    return schemas.PipelineOut.model_validate(explain.explain(db, settings))
