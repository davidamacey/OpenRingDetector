"""The report of a stay that is over: the facts by code, two sentences by the model, one alert.

The row is a summary like a day's (`services.summarize` writes it). The alert waits for the
turnover clean, so that it can say whether that is paid.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import cast
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import events as ev
from ring_detector.db import people, stays, summaries, wildlife
from ring_detector.db.models import Event, Stay, Summary, Visit
from ring_detector.services.days import clock_time
from ring_detector.services.stays import came_back, stay_start

MIN_STAY = timedelta(hours=1)  # shorter is a slip of the hand
TURNOVER_WINDOW = timedelta(days=7)
TEXT_WAIT = timedelta(minutes=30)  # for the model's sentences
ROWS = 50  # of the house state that one stay can be made of
LISTED = 12  # visits and incidents named in the facts
ANIMAL_CLIPS = 500
PAID_VISITS = 500
UNSENT = 20
TITLES = {"guests": "Guests have left", "owner": "The owner has left"}
THERE = {"guests": "Guests", "owner": "The owner was there"}


@dataclass(frozen=True)
class Notice:
    """One report to send."""

    key: str
    title: str
    body: str


def begin(db: Session, stay: Stay) -> None:
    """The row of the report of a stay that just ended."""
    starts_at = stay_start(stays.upto(db, stay.starts_at, ROWS))
    if stay.ends_at is None or stay.ends_at - starts_at < MIN_STAY:
        return
    summaries.add(db, [{"stay_id": stay.id, "starts_at": starts_at, "ends_at": stay.ends_at}])


# --- Words ---


def _day(at: datetime, tz: ZoneInfo) -> str:
    return f"{at.astimezone(tz):%a %-d %b}"


def _times(visit: Visit, tz: ZoneInfo) -> str:
    came = f"{visit.subject.name} {_day(visit.arrived_at, tz)} {clock_time(visit.arrived_at, tz)}"
    if visit.departed_at is None:
        return f"{came}, still there"
    return f"{came} to {clock_time(visit.departed_at, tz)}"


def facts(
    state: str,
    starts_at: datetime,
    ends_at: datetime,
    visits: Sequence[Visit],
    animals: Mapping[str, int],
    incidents: Sequence[Event],
    tz: ZoneInfo,
) -> str:
    """When, who came, which animals and what went wrong, one sentence each."""
    nights = (ends_at.astimezone(tz).date() - starts_at.astimezone(tz).date()).days
    slept = f" ({nights} night{'' if nights == 1 else 's'})" if nights else ""
    came_at = f"{_day(starts_at, tz)}, {clock_time(starts_at, tz)}"
    left_at = f"{_day(ends_at, tz)}, {clock_time(ends_at, tz)}"
    said = [f"{THERE[state]} from {came_at} to {left_at}{slept}."]
    came = [_times(v, tz) for v in visits[:LISTED]]
    if len(visits) > LISTED:
        came.append("and more")
    said.append(f"Came: {'; '.join(came) or 'nobody you named'}.")
    seen = [f"{a} ({n} clip{'' if n == 1 else 's'})" for a, n in animals.items()]
    said.append(f"Wildlife: {', '.join(seen) or 'none'}.")
    wrong = [
        f"{e.incident} on {_day(e.occurred_at, tz)} at {clock_time(e.occurred_at, tz)}"
        for e in incidents[:LISTED]
    ]
    if len(incidents) > LISTED:
        wrong.append("and more")
    said.append(f"Incidents: {', '.join(wrong) or 'none'}.")
    return " ".join(said)


def turnover_line(cleans: Sequence[Visit], paid_anyone: bool, tz: ZoneInfo) -> str:
    """Empty when nobody is paid per visit."""
    if not cleans:
        return "Turnover: no paid visit seen." if paid_anyone else ""
    said = []
    for visit in cleans:
        parts = [_times(visit, tz)]
        if visit.amount is not None:
            parts.append(f"${visit.amount:,.2f}")
        if visit.paid_at:
            parts.append("paid")
        elif visit.payment_due:
            parts.append("not paid")
        said.append(", ".join(parts))
    return f"Turnover: {'; '.join(said)}."


def body(text: str | None, facts: str, turnover: str) -> str:
    return "\n".join(filter(None, [text, facts, turnover]))


# --- Rules ---


def until(ends_at: datetime, later_ends: Sequence[datetime]) -> datetime:
    """A turnover belongs to this stay until the next one is over."""
    after = [end for end in later_ends if end > ends_at]
    return min([ends_at + TURNOVER_WINDOW, *after])


def turnover(
    paid: Sequence[Visit], starts_at: datetime, ends_at: datetime, last: datetime
) -> list[Visit]:
    """Of `paid`, oldest first: each one's first visit that was not over before the stay was."""
    first: dict[int, Visit] = {}
    for v in paid:
        after = v.departed_at is None or v.departed_at >= ends_at
        if starts_at <= v.arrived_at < last and after:
            first.setdefault(v.subject_id, v)
    return list(first.values())


def is_due(cleans: Sequence[Visit], ends_at: datetime, now: datetime, wait: timedelta) -> bool:
    cleaned = bool(cleans) and all(v.departed_at is not None for v in cleans)
    return cleaned or now - ends_at >= wait


# --- Rows ---


def turnovers(db: Session, rows: Sequence[Summary]) -> dict[int, list[Visit]]:
    """{row id: its turnover visits}, read in two queries for all the rows."""
    if not rows:
        return {}
    ends = [r.ends_at for r in rows]
    later = summaries.stay_ends(db, min(ends), max(ends) + TURNOVER_WINDOW)
    last = {r.id: until(r.ends_at, later) for r in rows}
    first = min(r.starts_at for r in rows)
    paid = stays.paid_visits(db, first, max(last.values()), PAID_VISITS)
    return {r.id: turnover(paid, r.starts_at, r.ends_at, last[r.id]) for r in rows}


def write_facts(db: Session, settings: Settings, row: Summary) -> list[Visit]:
    """Writes the row's facts from what is stored now; answers the visits during the stay."""
    stay = cast("Stay", row.stay)  # only rows of stays come here
    visits = summaries.visits_between(db, row.starts_at, row.ends_at)
    cleans = {v.id for v in turnovers(db, [row])[row.id]}
    during = [v for v in visits if v.id not in cleans]
    clips = wildlife.labels_between(db, row.starts_at, row.ends_at, ANIMAL_CLIPS)
    animals = dict(Counter(label for labels in clips for label in labels).most_common())
    found = ev.EventFilter(category="incident", since=row.starts_at, until=row.ends_at)
    incidents = ev.page(db, found, None, LISTED + 1)[::-1]
    row.facts = facts(
        stay.state, row.starts_at, row.ends_at, during, animals, incidents, settings.tz
    )
    return during


def due(db: Session, settings: Settings, now: datetime, told: bool) -> list[Notice]:
    """The reports to send now, marked as sent. One superseded by a longer stay is dropped."""
    rows = summaries.unsent_stays(db, UNSENT)
    if not rows:
        return []
    wait = timedelta(hours=settings.stay_report_hours)
    cleans = turnovers(db, rows)
    paid_anyone = any(s.pay_on_departure for s in people.subjects(db))
    notices = []
    for row in rows:
        stay = cast("Stay", row.stay)  # only rows of stays come here
        if came_back(stay, stays.since(db, row.ends_at, 2)):
            db.delete(row)  # the report of the whole stay comes when they leave
            continue
        writing = told and row.status == "pending" and now - row.ends_at < TEXT_WAIT
        if writing or not is_due(cleans[row.id], row.ends_at, now, wait):
            continue
        write_facts(db, settings, row)
        row.sent_at = now
        line = turnover_line(cleans[row.id], paid_anyone, settings.tz)
        notices.append(
            Notice(f"stay:{stay.uuid}", TITLES[stay.state], body(row.text, row.facts, line))
        )
    return notices
