"""Who gets an alert: the house channels of .env get everything, each person what they chose."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Literal, get_args

from ring_detector.config import Settings
from ring_detector.db.models import User
from ring_detector.services import notify

# object, scene, incident and ding are the kinds of a watch.
AlertKind = Literal[
    "arrival",
    "departure",
    "payment",
    "ding",
    "incident",
    "object",
    "scene",
    "trouble",
    "digest",
    "stay",
]
KINDS: tuple[AlertKind, ...] = get_args(AlertKind)


@dataclass(frozen=True)
class Recipient:
    channel: str
    key: str  # ends the dedupe key
    user_id: int | None = None  # null: the house channel


def recipients(
    settings: Settings,
    people: Iterable[User],
    kinds: Collection[str],
    only: Collection[str] | None,
) -> list[Recipient]:
    """One per message to send. `kinds` are those the message is about, `only` the channels an
    alert is limited to. An address is told once, however many names are behind it."""
    found = [Recipient(c, c) for c in notify.channels(settings)]
    taken = {(r.channel, notify.house_address(settings, r.channel)) for r in found}
    for user in people:
        if set(user.kinds).isdisjoint(kinds):
            continue
        for channel in ("ntfy", "email"):
            to = notify.address(settings, channel, user.ntfy_topic, user.email)
            if to and (channel, to) not in taken:
                taken.add((channel, to))
                found.append(Recipient(channel, f"{channel}:{user.uuid}", user.id))
    return [r for r in found if only is None or r.channel in only]
