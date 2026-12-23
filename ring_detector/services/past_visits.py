"""Visits found afterwards in old clips: an imported clip, Ring's history, a car named later."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from sqlalchemy.orm import Session

from ring_detector.db import events as ev
from ring_detector.db import people
from ring_detector.db.models import Subject, Visit
from ring_detector.services.days import now
from ring_detector.services.visits import Rules, Sighting, past_visits


def rebuild(
    db: Session,
    rules: Rules,
    subject_ids: Iterable[int] | None = None,
    around: datetime | None = None,
) -> int:
    """Makes the past visits agree with the clips too old for the live rules. Returns how many.

    Given `around`, only the stay that includes that moment is written. A past visit never alerts,
    never touches a live one, and is owed only once the owner marks it paid: nobody remembers
    whether a visit from last spring was paid, and a reminder for each would bury the new ones.
    A paid one stays as the record of the payment even when no clip shows it any more.
    """
    before = now() - ev.STALE
    wanted = None if subject_ids is None else set(subject_ids)
    written = 0
    for subject in people.subjects(db):
        if wanted is not None and subject.id not in wanted:
            continue
        everything = sorted(
            people.subject_visits(db, subject.id), key=lambda v: (v.arrived_at, v.id)
        )
        live = [(v.arrived_at, v.departed_at) for v in everything if not v.from_history]
        stays = past_visits(people.sightings(db, subject.id, before), live, rules)
        old = [v for v in everything if v.from_history]
        if around is not None:
            stays = [s for s in stays if s[0].at <= around <= s[-1].at]
            old = [v for v in old if any(_overlaps(v, s) for s in stays)]
        for stay in stays:
            mine = [v for v in old if _overlaps(v, stay)]
            old = [v for v in old if v not in mine]
            _write(db, subject, stay, mine)
            written += 1
        for visit in old:
            if visit.paid_at is None:
                db.delete(visit)
    db.flush()
    return written


def _overlaps(visit: Visit, stay: list[Sighting]) -> bool:
    return visit.arrived_at <= stay[-1].at and (visit.departed_at or visit.arrived_at) >= stay[0].at


def _write(db: Session, subject: Subject, stay: list[Sighting], mine: list[Visit]) -> None:
    """Into the first past visit it overlaps, which takes over a payment of the others."""
    first, last = stay[0], stay[-1]
    if mine:
        visit = mine[0]
    else:
        visit = Visit(subject_id=subject.id, from_history=True)
        visit.amount = subject.pay_amount if subject.pay_on_departure else None
        db.add(visit)
    visit.camera_id, visit.arrived_at = first.camera_id, first.at
    visit.last_seen_at = visit.departed_at = last.at
    visit.arrival_event_id = first.event_id
    visit.departure_event_id = last.event_id if last is not first else None
    paid = next((v for v in mine if v.paid_at), None)
    if paid is not None and paid is not visit:
        visit.paid_at, visit.payment_due, visit.amount = paid.paid_at, True, paid.amount
    for other in mine[1:]:
        db.delete(other)
