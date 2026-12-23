"""The pay log as CSV: every visit with its times, length and payment."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterator
from datetime import datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from ring_detector.db import people
from ring_detector.db.models import Visit
from ring_detector.db.session import session_scope

PAGE = 200
MAX_ROWS = 5000  # years of a housekeeper's visits; the newest are kept
COLUMNS = (
    "Visitor",
    "Arrived",
    "Left",
    "Minutes",
    "Amount",
    "Status",
    "Paid on",
    "How it ended",
    "Camera",
    "Notes",
)
ENDED = {
    "seen_leaving": "seen leaving",
    "gone": "not seen leaving",
    "timeout": "not seen leaving",
    "manual": "ended by you",
}


def header() -> str:
    return _csv(COLUMNS)


def line(v: Visit, tz: ZoneInfo) -> str:
    def local(at: datetime | None, form: str = "%Y-%m-%d %H:%M") -> str:
        return at.astimezone(tz).strftime(form) if at else ""

    if v.departed_at is None:
        status = "still there"
    elif v.paid_at:
        status = "paid"
    else:
        status = "to pay" if v.payment_due else "nothing due"
    minutes = int((v.departed_at - v.arrived_at).total_seconds() // 60) if v.departed_at else ""
    return _csv(
        (
            v.subject.name,
            local(v.arrived_at),
            local(v.departed_at),
            minutes,
            "" if v.amount is None else f"{v.amount:.2f}",
            status,
            local(v.paid_at, "%Y-%m-%d"),
            ENDED.get(v.departure_reason or "", ""),
            v.camera.name,
            v.notes,
        )
    )


def export(
    tz: ZoneInfo,
    *,
    subject: UUID | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    unpaid: bool = False,
) -> Iterator[str]:
    """Newest first, a page at a time, each in a session of its own: the request's is closed
    before a streamed answer is sent."""
    yield header()
    after: UUID | None = None
    left = MAX_ROWS
    while left > 0:
        size = min(PAGE, left)
        with session_scope() as db:
            rows = people.visits(
                db,
                subject=subject,
                since=since,
                until=until,
                unpaid=unpaid,
                after=after,
                limit=size,
            )
            page = "".join(line(v, tz) for v in rows)
            after = rows[-1].uuid if rows else None
        yield page
        if len(rows) < size:
            return
        left -= size


def _csv(cells: tuple[object, ...]) -> str:
    """A text a spreadsheet would run as a formula is kept as text.

    https://owasp.org/www-community/attacks/CSV_Injection
    """
    safe = [
        f"'{c}" if isinstance(c, str) and c.startswith(("=", "+", "-", "@", "\t", "\r")) else c
        for c in cells
    ]
    out = io.StringIO()
    csv.writer(out).writerow(safe)
    return out.getvalue()
