"""What the owner changes on a visit: that it ended, its notes and its payment."""

from __future__ import annotations

from decimal import Decimal

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import summaries
from ring_detector.db.models import Visit
from ring_detector.services.days import now
from ring_detector.services.pipeline import Pipeline
from ring_detector.services.storage import Archive


def edit(
    db: Session,
    settings: Settings,
    archive: Archive,
    visit: Visit,
    *,
    departed: bool | None,
    notes: str | None,
    amount: Decimal | None,
    paid: bool | None,
) -> None:
    """None leaves a field as it is."""
    if departed and visit.departed_at is None:
        Pipeline(settings, archive).depart(db, visit, now(), "manual", None)
    if notes is not None:
        visit.notes = notes
    if amount is not None:
        visit.amount = amount
    if paid is not None:
        visit.paid_at = now() if paid else None
        # A past visit is owed only while marked paid: it is a record, not a debt.
        visit.payment_due = paid or (visit.payment_due and not visit.from_history)


def delete(db: Session, visit: Visit) -> None:
    db.delete(visit)  # its summary goes with it
    summaries.reopen(db, visit.arrived_at)
