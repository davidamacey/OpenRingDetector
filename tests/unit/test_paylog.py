"""The pay log as CSV, against a golden file."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from ring_detector.db.models import Camera, Subject, Visit
from ring_detector.services import paylog

GOLDEN = Path("tests/unit/data/pay_log.csv")


def at(day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 1, day, hour, minute, tzinfo=UTC)


def visit(
    name: str,
    camera: str,
    arrived: datetime,
    departed: datetime | None,
    reason: str | None = None,
    amount: str | None = None,
    paid: datetime | None = None,
    notes: str = "",
) -> Visit:
    return Visit(
        subject=Subject(name=name, kind="vehicle"),
        camera=Camera(name=camera),
        arrived_at=arrived,
        departed_at=departed,
        departure_reason=reason,
        amount=Decimal(amount) if amount else None,
        paid_at=paid,
        payment_due=amount is not None,
        notes=notes,
    )


def test_the_pay_log_is_the_golden_file() -> None:
    visits = [
        visit(
            "Housekeeper",
            "Porch",
            at(10, 14),
            at(10, 17, 30),
            "seen_leaving",
            "150.00",
            at(12, 15),
            "Left a key, took the bins out",
        ),
        # A note that a spreadsheet would run as a formula is kept as text.
        visit(
            "Housekeeper",
            "Porch",
            at(3, 14, 15),
            at(3, 16),
            "gone",
            "150.00",
            notes='=HYPERLINK("http://x.test")',
        ),
        visit("@Gardener, Jr.", "Side", at(2, 19), None),
    ]
    tz = ZoneInfo("America/New_York")
    written = paylog.header() + "".join(paylog.line(v, tz) for v in visits)
    # CSV ends its lines with CRLF (RFC 4180); the file in git ends them as every other does.
    assert written.encode() == GOLDEN.read_bytes().replace(b"\n", b"\r\n")
