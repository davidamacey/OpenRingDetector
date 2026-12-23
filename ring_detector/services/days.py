"""The clock, and days and weeks at the house. A day is 23 or 25 hours when the clocks change."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo


def now() -> datetime:
    """The one clock of the services, the API and the worker, in UTC."""
    return datetime.now(UTC)


def day_start(day: date, tz: ZoneInfo) -> datetime:
    """Midnight at the house, in UTC: subtracting two local times would ignore the clock change."""
    return datetime.combine(day, time(), tz).astimezone(UTC)


def week_start(day: date) -> date:
    """The Monday of its week."""
    return day - timedelta(days=day.weekday())


def day_bounds(day: date, tz: ZoneInfo) -> tuple[datetime, datetime]:
    """When the day begins and, not included, when it ends."""
    return day_start(day, tz), day_start(day + timedelta(days=1), tz)


def clock_time(at: datetime, tz: ZoneInfo) -> str:
    """The time at the house as alerts and summaries say it: 9:05 AM."""
    return at.astimezone(tz).strftime("%-I:%M %p")
