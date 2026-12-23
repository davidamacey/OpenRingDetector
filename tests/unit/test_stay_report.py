"""The end-of-stay report: which rows make one stay, what it says and when it goes. No database."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from ring_detector.api.schemas import UserEdit
from ring_detector.config import Settings
from ring_detector.db import stays as db_stays
from ring_detector.db import summaries
from ring_detector.services import routing, stay_report, summarize
from ring_detector.services.stays import came_back, stay_start

TZ = ZoneInfo("America/New_York")
FRI = datetime(2026, 1, 9, 21, 12, tzinfo=UTC)  # 4:12 PM at the house
SUN = datetime(2026, 1, 11, 15, 40, tzinfo=UTC)  # 10:40 AM


def at(hours: float) -> datetime:
    return FRI + timedelta(hours=hours)


def row(state: str, begin: float, end: float | None, source: str = "car", ref: str = "c") -> Any:
    ends = None if end is None else at(end)
    return SimpleNamespace(state=state, source=source, ref=ref, starts_at=at(begin), ends_at=ends)


def gap(begin: float, end: float | None, source: str = "none") -> Any:
    return row("empty", begin, end, source, "")


@pytest.mark.parametrize(
    ("name", "newest_first", "starts"),
    [
        ("one row", [row("guests", 10, 20), gap(0, 10)], 10),
        (
            "a car, then the booking of the same people",
            [row("guests", 10, 20, "ical", "a"), row("guests", 8, 10), gap(0, 8)],
            8,
        ),
        (
            "the booking before is another stay",
            [row("guests", 10, 20, "ical", "b"), row("guests", 0, 10, "ical", "a")],
            10,
        ),
        (
            "guests out for the afternoon",
            [row("guests", 10, 20), gap(5, 10), row("guests", 0, 5)],
            0,
        ),
        (
            "gone for a night and a day",
            [row("guests", 40, 50), gap(5, 40), row("guests", 0, 5)],
            40,
        ),
        (
            "said to be empty by hand",
            [row("guests", 10, 20), gap(5, 10, "manual"), row("guests", 0, 5)],
            10,
        ),
        (
            "a booking is not joined over a gap",
            [row("guests", 10, 20, "ical", "b"), gap(5, 10), row("guests", 0, 5)],
            10,
        ),
    ],
)
def test_where_a_stay_began(name: str, newest_first: list[Any], starts: float) -> None:
    assert stay_start(newest_first) == at(starts), name


@pytest.mark.parametrize(
    ("name", "later", "back"),
    [
        ("still away", [gap(5, None)], False),
        ("back the same day", [gap(5, 9), row("guests", 9, None)], True),
        ("someone else days later", [gap(5, 90), row("guests", 90, None)], False),
        ("the next booking", [gap(5, 9), row("guests", 9, None, "ical", "b")], False),
    ],
)
def test_guests_who_come_back_have_not_left(name: str, later: list[Any], back: bool) -> None:
    assert came_back(row("guests", 0, 5), later) is back, name


def visit(
    who: str,
    came: float,
    left: float | None,
    *,
    subject: int = 1,
    due: bool = False,
    paid: float | None = None,
    amount: str | None = None,
) -> Any:
    return SimpleNamespace(
        subject=SimpleNamespace(name=who),
        subject_id=subject,
        arrived_at=at(came),
        departed_at=None if left is None else at(left),
        payment_due=due,
        paid_at=None if paid is None else at(paid),
        amount=None if amount is None else Decimal(amount),
    )


def test_the_facts_say_the_dates_who_came_animals_and_incidents() -> None:
    incident = SimpleNamespace(occurred_at=at(20), incident="likely")
    said = stay_report.facts(
        "guests", FRI, SUN, [visit("Ann", 18, 19)], {"bear": 2, "deer": 1}, [incident], TZ
    )
    assert said == (
        "Guests from Fri 9 Jan, 4:12 PM to Sun 11 Jan, 10:40 AM (2 nights). "
        "Came: Ann Sat 10 Jan 10:12 AM to 11:12 AM. "
        "Wildlife: bear (2 clips), deer (1 clip). "
        "Incidents: likely on Sat 10 Jan at 12:12 PM."
    )


def test_a_quiet_stay_says_none() -> None:
    said = stay_report.facts("owner", FRI, at(3), [], {}, [], TZ)
    assert said == (
        "The owner was there from Fri 9 Jan, 4:12 PM to Fri 9 Jan, 7:12 PM. "
        "Came: nobody you named. Wildlife: none. Incidents: none."
    )


def test_the_turnover_is_the_first_paid_visit_after_the_stay() -> None:
    during = visit("Sam", 5, 6, subject=1)
    after = visit("Sam", 44, 46, subject=1)
    again = visit("Sam", 60, 61, subject=1)
    early = visit("Plough", 40, 43, subject=2)  # there as the guests left
    later = visit("Sweep", 200, 201, subject=3)
    found = stay_report.turnover([during, early, after, again, later], FRI, SUN, at(100))
    assert found == [early, after]


def test_the_window_ends_with_the_next_stay() -> None:
    week = SUN + stay_report.TURNOVER_WINDOW
    assert stay_report.until(SUN, []) == week
    assert stay_report.until(SUN, [FRI, SUN, at(90), at(70)]) == at(70)
    assert stay_report.until(SUN, [week + timedelta(days=1)]) == week


def test_the_turnover_line_says_whether_it_is_paid() -> None:
    owed = visit("Sam", 44, 46, due=True, amount="150")
    paid = visit("Plough", 44, 46, paid=50, amount="40")
    free = visit("Bo", 44, None)
    assert stay_report.turnover_line([owed, paid, free], True, TZ) == (
        "Turnover: Sam Sun 11 Jan 12:12 PM to 2:12 PM, $150.00, not paid; "
        "Plough Sun 11 Jan 12:12 PM to 2:12 PM, $40.00, paid; "
        "Bo Sun 11 Jan 12:12 PM, still there."
    )
    assert stay_report.turnover_line([], True, TZ) == "Turnover: no paid visit seen."
    assert stay_report.turnover_line([], False, TZ) == ""  # nobody is paid per visit


@pytest.mark.parametrize(
    ("name", "cleans", "hours_after", "due"),
    [
        ("nobody came yet", [], 2, False),
        ("the cleaner is there", [visit("Sam", 44, None)], 4, False),
        ("the clean is done", [visit("Sam", 44, 46)], 4, True),
        ("waited long enough", [], 24, True),
    ],
)
def test_the_report_goes_after_the_clean_or_the_wait(
    name: str, cleans: list[Any], hours_after: float, due: bool
) -> None:
    now = SUN + timedelta(hours=hours_after)
    assert stay_report.is_due(cleans, SUN, now, timedelta(hours=24)) is due, name


def test_the_message_leads_with_the_model_s_sentences() -> None:
    assert stay_report.body("A bear came.", "Facts.", "Turnover: x.") == (
        "A bear came.\nFacts.\nTurnover: x."
    )
    assert stay_report.body(None, "Facts.", "") == "Facts."


def began(monkeypatch: pytest.MonkeyPatch, stay: Any, before: list[Any]) -> list[dict[str, Any]]:
    added: list[dict[str, Any]] = []
    monkeypatch.setattr(db_stays, "upto", lambda db, at, limit: [stay, *before])
    monkeypatch.setattr(summaries, "add", lambda db, rows: added.extend(rows))
    db: Any = None
    stay_report.begin(db, stay)
    return added


def test_a_stay_that_ends_gets_one_report_row(monkeypatch: pytest.MonkeyPatch) -> None:
    stay = row("guests", 2, 20)
    stay.id = 7
    added = began(monkeypatch, stay, [row("guests", 0, 2), gap(-10, 0)])
    assert added == [{"stay_id": 7, "starts_at": FRI, "ends_at": at(20)}]


def test_a_slip_of_the_hand_gets_none(monkeypatch: pytest.MonkeyPatch) -> None:
    stay = row("guests", 0, 0.5, "manual", "")
    stay.id = 7
    assert began(monkeypatch, stay, []) == []


def test_the_model_is_asked_for_two_sentences_about_a_stay() -> None:
    asked = summarize.system_prompt(None, stay="guests")
    assert "one stay of guests" in asked
    assert "one or two plain sentences" in asked
    assert "one to four plain sentences" in summarize.system_prompt(None)


def test_people_can_choose_the_report() -> None:
    assert "stay" in routing.KINDS
    assert UserEdit(name="Ann", kinds=["stay"]).kinds == ["stay"]
    user: Any = SimpleNamespace(id=1, uuid="u", kinds=["stay"], ntfy_topic="ann", email="")
    settings = Settings(ntfy_url="http://ntfy.test/house")
    found = routing.recipients(settings, [user], ["stay"], None)
    assert [r.user_id for r in found] == [None, 1]


def test_the_wait_is_a_setting() -> None:
    assert Settings().stay_report_hours == 24
    with pytest.raises(ValueError, match="stay_report_hours"):
        Settings(stay_report_hours=-1)
