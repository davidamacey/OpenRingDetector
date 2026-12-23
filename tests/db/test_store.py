"""The queries behind descriptions, summaries and search."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ring_detector.db import events as ev
from ring_detector.db.models import Event
from ring_detector.db.session import session_scope

from .conftest import clip, direction, thing

pytestmark = pytest.mark.db

Happen = Callable[..., Event]


def test_search_finds_words_in_another_form(happen: Happen) -> None:
    with session_scope() as db:
        boxes = happen(db, 0, clip([thing("person")]))
        boxes.summary = "A person carries two boxes"
        rings = happen(db, 10, clip([thing("person")]))
        rings.ring_description = "Someone walks a dog."
        db.flush()

        def found(words: str) -> list[int]:
            hits = ev.search(db, words, direction("zzz"), ev.EventFilter(), 10, 1.1)
            return [event.id for event, _ in hits]

        assert found("carrying boxes") == [boxes.id]
        assert found("walking dogs") == [rings.id]
        assert found("boxes -carrying") == []


def test_search_lists_descriptions_and_labels_newest_first(happen: Happen) -> None:
    with session_scope() as db:
        happen(db, 0, clip([thing("person")]))
        said = happen(db, 10, clip([thing("dog")]))
        said.summary = "A person waves."
        newer = happen(db, 20, clip([thing("person")]))
        db.flush()
        hits = ev.search(db, "person", direction("zzz"), ev.EventFilter(), 2, 1.1)
        assert [event.id for event, _ in hits] == [newer.id, said.id]
