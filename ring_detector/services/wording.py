"""What an alert says was seen, in plain words."""

from __future__ import annotations

from ring_detector.services.analysis import WILD

PLURALS = {"person": "people", "bus": "buses", "deer": "deer", "sheep": "sheep", "mouse": "mice"}


def _rank(label: str) -> tuple[int, str]:
    """What matters most comes first."""
    return (0 if label in WILD else 1 if label == "person" else 2, label)


def _counted(label: str, n: int) -> str:
    if n == 1:
        return f"{'an' if label[0] in 'aeiou' else 'a'} {label}"
    return f"{n} {PLURALS.get(label, label + 's')}"


def seen(labels: dict[str, int]) -> str:
    """ "A bear, a person and 2 cars", or nothing when nothing was recognised."""
    parts = [_counted(label, labels[label]) for label in sorted(labels, key=_rank)]
    if not parts:
        return ""
    said = " and ".join(filter(None, [", ".join(parts[:-1]), parts[-1]]))
    return said[0].upper() + said[1:]
