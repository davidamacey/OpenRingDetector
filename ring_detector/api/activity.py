"""What happened, by day: the clips, and the days told."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from ring_detector.api import present, schemas
from ring_detector.api.deps import Config, Db
from ring_detector.db import activity, summaries
from ring_detector.db import events as ev
from ring_detector.services.days import day_bounds

router = APIRouter(tags=["activity"])

MAX_DAYS = 92
Day = Annotated[date, Query(ge=date(2000, 1, 1), le=date(2999, 12, 31))]
DAY_MARKS = 500


@router.get("/activity")
def day_activity(day: Day, db: Db, settings: Config) -> schemas.DayActivity:
    """One day at the house: its clips as marks, its visits and counts."""
    since, until = day_bounds(day, settings.tz)
    marks, more = present.marks(db, since, until, DAY_MARKS)
    before = ev.page(db, ev.EventFilter(until=since), None, 1)
    after = activity.clip_from(db, until)
    return schemas.DayActivity(
        day=day,
        starts_at=since,
        ends_at=until,
        marks=marks,
        marks_more=more,
        visits=[present.visit_span(v) for v in activity.visits_during(db, since, until)],
        counts=present.category_counts(ev.counts_since(db, since, until)),
        previous_day=before[0].occurred_at.astimezone(settings.tz).date() if before else None,
        next_day=after.astimezone(settings.tz).date() if after else None,
    )


def _span(first: date, last: date) -> int:
    """How many days, both ends included."""
    days = (last - first).days + 1
    if not 0 < days <= MAX_DAYS:
        raise HTTPException(422, f"Ask for 1 to {MAX_DAYS} days")
    return days


@router.get("/summaries")
def list_summaries(
    db: Db,
    first: Annotated[Day, Query(alias="from")],
    last: Annotated[Day, Query(alias="to", description="Included")],
) -> list[schemas.SummaryOut]:
    """The days of the span that were told, newest first."""
    _span(first, last)
    return [present.summary(row) for row in summaries.days(db, first, last)]


@router.get("/activity/days")
def activity_days(
    db: Db,
    settings: Config,
    first: Annotated[Day, Query(alias="from")],
    last: Annotated[Day, Query(alias="to", description="Included")],
) -> list[schemas.DayCount]:
    """Every day of the span, oldest first, with its clips by category and the visits begun."""
    days = _span(first, last)
    since, until = day_bounds(first, settings.tz)[0], day_bounds(last, settings.tz)[1]
    counts: dict[date, dict[str, int]] = {first + timedelta(days=n): {} for n in range(days)}
    for day, category, n in activity.counts_by_day(db, settings.timezone, since, until):
        counts[day][category] = n
    visits = activity.visits_by_day(db, settings.timezone, since, until)
    return [
        schemas.DayCount(day=day, counts=present.category_counts(found), visits=visits.get(day, 0))
        for day, found in counts.items()
    ]
