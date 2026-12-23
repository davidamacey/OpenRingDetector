"""What the monitor does to each clip, stage by stage, read from the code and the worker.

Every number here is a constant of the code, a setting, or what the worker reported. Nothing is
written down twice: a changed threshold or model shows here at once.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import alerts, people, zones
from ring_detector.db import events as ev
from ring_detector.services import describe, describers, notify
from ring_detector.services.analysis import PLATE_CROPS
from ring_detector.services.pipeline import span
from ring_detector.services.status import RING
from ring_detector.services.timing import STAGES
from ring_detector.vision import clip, detector, faces, frames, onnx, plates, subjects

PROVIDERS = {onnx.CUDA: "Graphics card (CUDA)", "CPUExecutionProvider": "Processor"}
PROCESSOR = PROVIDERS["CPUExecutionProvider"]
STALE = span(ev.STALE)


@dataclass(frozen=True)
class Setting:
    key: str  # the environment variable
    label: str
    value: str


@dataclass(frozen=True)
class Model:
    name: str
    role: str
    file: str | None
    size_bytes: int | None  # None: not a file of the models folder, or missing
    device: str | None  # where it runs, as the worker reported; None until it does


@dataclass(frozen=True)
class Timing:
    median_ms: float
    p90_ms: float
    clips: int


@dataclass(frozen=True)
class Stage:
    key: str
    title: str
    does: str
    on: bool
    models: list[Model]
    settings: list[Setting]
    facts: list[str]
    timing: Timing | None


@dataclass(frozen=True)
class Limit:
    can: bool
    text: str


@dataclass(frozen=True)
class Explained:
    stages: list[Stage]
    limits: list[Limit]
    window: int  # the clips the timings are taken over, at most
    timings_at: datetime | None
    devices_at: datetime | None


def setting(settings: Settings, field: str, label: str, shown: str | None = None) -> Setting:
    value = getattr(settings, field)
    if shown is None:
        shown = ("on" if value else "off") if isinstance(value, bool) else str(value)
    return Setting(field.upper(), label, shown)


class Reader:
    """The worker's reports, read once per answer."""

    def __init__(self, db: Session, settings: Settings) -> None:
        self.settings = settings
        self.chain = describe.providers(settings, describers.choices(db, settings))
        self._models = alerts.get_state(db, "models")
        self._timings = alerts.get_state(db, "timings")
        self.timings: dict[str, Any] = self._timings.value if self._timings else {}
        ring = alerts.get_state(db, "ring")
        self.ring: str | None = ring.value.get("state") if ring else None

    @property
    def models_at(self) -> datetime | None:
        return self._models.updated_at if self._models else None

    @property
    def timings_at(self) -> datetime | None:
        return self._timings.updated_at if self._timings else None

    def model(self, name: str, role: str, file: str, *, gpu: bool = True) -> Model:
        path = self.settings.models_dir / file
        size = path.stat().st_size if path.is_file() else None
        device = None
        if not gpu:
            device = PROCESSOR  # opened with the processor's provider only
        elif self._models:
            got = self._models.value.get("models", {}).get(file)
            device = PROVIDERS.get(got, got) if got else None
        return Model(name, role, file, size, device)

    def timing(self, stage: str) -> Timing | None:
        found = self.timings.get("stages", {}).get(stage)
        return Timing(found["median_ms"], found["p90_ms"], found["clips"]) if found else None


def explain(db: Session, settings: Settings) -> Explained:
    r = Reader(db, settings)
    known = people.subjects(db)
    watches = [w.name for w in alerts.watches(db, enabled_only=True)]
    areas = zones.counts(db)
    stages = [
        _ring(r),
        _download(r),
        _frames(r),
        _objects(r, areas),
        _vectors(r),
        _faces(r),
        _plates(r),
        _match(r, len(known)),
        _describe(r),
        _visits(r, areas),
        _alerts(r, watches),
    ]
    return Explained(
        stages,
        _limits(r, len(known)),
        int(r.timings.get("window", 0)),
        r.timings_at,
        r.models_at,
    )


def _ring(r: Reader) -> Stage:
    s = r.settings
    state = RING[r.ring][1] if r.ring in RING else "not reported yet by the monitor"
    cameras = ", ".join(sorted(s.camera_names)) or "every camera"
    return Stage(
        "ring",
        "Ring event",
        "Ring pushes each motion and doorbell press as it happens. Its history is also read"
        f" every {s.history_minutes} min, for any push that did not arrive.",
        True,
        [],
        [
            setting(s, "history_minutes", "Read the history every (min)"),
            setting(s, "ring_camera_name", "Cameras watched", cameras),
        ],
        [f"Connection: {state}"],
        None,
    )


def _download(r: Reader) -> Stage:
    s = r.settings
    return Stage(
        "download",
        "Clip download",
        "The recording is downloaded once Ring has it ready. When none comes within"
        f" {s.clip_wait_minutes} min, Ring's picture of the event is analysed instead.",
        True,
        [],
        [
            setting(s, "clip_wait_minutes", "Wait for a clip (min)"),
            setting(s, "backfill_gap_s", "Old clips: seconds between calls to Ring"),
            setting(s, "backfill_ahead", "Old clips downloaded ahead"),
        ],
        ["Clips are stored on this server, not sent anywhere else"],
        None,
    )


def _frames(r: Reader) -> Stage:
    s = r.settings
    return Stage(
        "decode",
        STAGES["decode"],
        f"One frame every {frames.SAMPLE_EVERY_S} s is decoded, and at most {s.max_frames} are"
        " kept: the first, the last two, those with the most movement, then frames that fill"
        " the widest gaps.",
        True,
        [],
        [setting(s, "max_frames", "Frames kept per clip")],
        ["The sound of the clip is not read"],
        r.timing("decode"),
    )


def area_list(areas: list[tuple[str, str]], kind: str) -> str:
    """Such as `Porch (2 areas), Drive (1 area)`; empty when no area of this kind is drawn."""
    drawn = Counter(camera for camera, k in areas if k == kind)
    return ", ".join(f"{name} ({n} area{'' if n == 1 else 's'})" for name, n in drawn.items())


def _objects(r: Reader, areas: list[tuple[str, str]]) -> Stage:
    s = r.settings
    kept = sorted(set(detector.LABELS.values()) - {"animal"})
    skipped = area_list(areas, "ignore")
    return Stage(
        "detect",
        STAGES["detect"],
        f"Each kept frame is scaled to {detector.SIZE} × {detector.SIZE} px and searched for"
        " people, vehicles and animals. A box below the confidence threshold is dropped.",
        True,
        [r.model("YOLO26s", "Finds objects", detector.MODEL)],
        [
            setting(s, "detector_threshold", "Confidence threshold"),
            setting(s, "onnx_device", "Asked to run on"),
            setting(s, "onnx_threads", "Processor threads per model"),
        ],
        [
            "Kept: " + ", ".join(kept) + " and animals. Every other COCO class (chairs, clocks)"
            " is dropped",
            f"Boxes under {detector.MIN_BOX} px a side are dropped",
            f"Two boxes overlapping by {detector.SAME_BOX_IOU:.0%} or more count as one object",
            f"A box whose bottom middle is in an ignore area is dropped: {skipped}"
            if skipped
            else "No ignore area is drawn (Setup): the whole picture is searched",
        ],
        r.timing("detect"),
    )


def _vectors(r: Reader) -> Stage:
    animals = [n for n in clip.WILDLIFE if n != clip.NO_ANIMAL]
    return Stage(
        "embed",
        STAGES["embed"],
        "Every frame and every box becomes a vector of 512 numbers. Search by words, find"
        " similar and the naming of animals and known vehicles all compare these vectors.",
        True,
        [
            r.model("CLIP ViT-B/32, 8-bit", "Pictures", clip.VISION_MODEL, gpu=clip.ON_GPU),
            r.model("CLIP ViT-B/32, 8-bit", "Words", clip.TEXT_MODEL, gpu=clip.ON_GPU),
        ],
        [],
        [
            "An animal box is named by comparing it with "
            f"{len(animals)} descriptions: " + ", ".join(animals),
            f"A bear is chosen from a {clip.BEAR_FIRST:.0%} share: missing one costs more",
        ],
        r.timing("embed"),
    )


def _faces(r: Reader) -> Stage:
    s = r.settings
    return Stage(
        "faces",
        STAGES["faces"],
        "The largest face in each person box is found, aligned on its five landmarks and turned"
        " into 512 numbers, which are compared with the people you named.",
        s.face_recognition,
        [
            r.model("SCRFD-10G", "Finds faces", faces.DETECTOR_MODEL),
            r.model("ArcFace w600k_r50", "Compares faces", faces.RECOGNIZER_MODEL),
        ],
        [
            setting(s, "face_recognition", "Face recognition"),
            setting(s, "face_threshold", "Match threshold"),
        ],
        [
            f"A face with a side under {faces.MIN_FACE} px is skipped",
            f"A face is found from a score of {faces.FACE_FOUND}",
        ],
        r.timing("faces"),
    )


def _plates(r: Reader) -> Stage:
    s = r.settings
    seen = r.timings.get("plates", {})
    facts = [f"Plates are read only on vehicle boxes at least {plates.MIN_WIDTH} px wide"]
    if seen.get("tried"):
        facts.append(
            f"Lately: {seen['read']} plate(s) read on {seen['tried']} vehicle box(es) tried,"
            f" over the last {seen['clips']} clips"
        )
    device = PROVIDERS[plates.PLATE_PROVIDER]
    return Stage(
        "plates",
        STAGES["plates"],
        f"The {PLATE_CROPS} largest vehicle boxes of a clip are searched for a licence plate. A"
        f" read counts from {plates.MIN_CONFIDENCE:.0%} confidence; a plate that matches a named"
        " vehicle's names it.",
        s.read_plates,
        [
            Model("fast-alpr plate finder", "Finds plates", plates.PLATE_FINDER, None, device),
            Model("fast-alpr plate reader", "Reads plates", plates.PLATE_READER, None, device),
        ],
        [setting(s, "read_plates", "Read plates")],
        facts,
        r.timing("plates"),
    )


def _match(r: Reader, known: int) -> Stage:
    s = r.settings
    return Stage(
        "match",
        STAGES["match"],
        "Each car or truck is scored against the vehicles you named: its picture vector and its"
        f" colour (hue and saturation, weight {subjects.COLOR_WEIGHT}) go through a small"
        " classifier trained on the boxes you marked as them and as not them.",
        True,
        [],
        [
            setting(s, "vehicle_threshold", "A frame matches from"),
            setting(s, "vehicle_sure", "One frame of the clip must reach"),
        ],
        [
            f"{known} named so far" if known else "Nobody named yet",
            f"A box must also resemble one of your examples ({subjects.RESEMBLES:.2f} or more)",
            (
                "Without a 'not this' example, only near-identical boxes count"
                f" ({subjects.COSINE_ONLY_THRESHOLD:.2f} or more)"
            ),
            "A frame names one vehicle once, its best-scoring box",
        ],
        r.timing("match"),
    )


def _describe(r: Reader) -> Stage:
    s = r.settings
    chain = r.chain
    models = [_writer(p.kind, p.name, i) for i, p in enumerate(chain)]
    facts = [
        (
            "The frames go as one picture,"
            f" {frames.SHEET_CELL[0]} × {frames.SHEET_CELL[1]} px each,"
            " with the seconds into the clip on each"
        ),
        "Runs after the alerts are out, so it never delays one",
        f"A clip older than {STALE} is described only when someone or something came"
        if not s.backfill_describe_quiet
        else f"Clips older than {STALE} are described too, even the quiet ones",
    ]
    away = sorted({m.device for m in models if m.device and m.device != LOCAL})
    if away:
        facts.append("The pictures leave this server for " + " and ".join(away))
    return Stage(
        "describe",
        STAGES["describe"],
        "A vision model writes one or two sentences about the clip and says whether it sees an"
        " accident: someone hurt, a vehicle hitting something, fire, a break-in or damage.",
        bool(chain),
        models,
        [
            setting(
                s,
                "llm_provider",
                "Order (changed under Setup)",
                " then ".join(p.kind for p in chain) or "none set up",
            ),
            setting(s, "backfill_describe_quiet", "Describe quiet old clips"),
        ],
        facts,
        r.timing("describe"),
    )


LOCAL = "Your own model server"


WHERE = {"local": LOCAL, "claude": "Anthropic's servers", "openai": "OpenAI's servers"}


def _writer(kind: str, model: str, order: int) -> Model:
    role = "First choice" if order == 0 else "When the one before fails"
    return Model(model, role, None, None, WHERE[kind])


def writer_label(name: str, choices: list[describe.Choice]) -> str:
    """Where a description was written, by the model name it carries. The name is not said."""
    for choice in choices:
        if choice.model == name:
            return WHERE[choice.name]
    return "A model no longer set"


def _visits(r: Reader, areas: list[tuple[str, str]]) -> Stage:
    s = r.settings
    parking = area_list(areas, "parking")
    return Stage(
        "visits",
        "Arrivals and departures",
        "A named vehicle or person seen in a clip starts a visit. It ends when a clip shows them"
        f" leaving after {s.min_visit_minutes} min, when a parked one is missing from"
        f" {s.departure_misses} clips in a row, or after {s.visit_timeout_hours:g} h with no"
        " sighting.",
        True,
        [],
        [
            setting(s, "min_visit_minutes", "Shortest visit (min)"),
            setting(s, "departure_misses", "Missed clips that mean gone"),
            setting(s, "visit_timeout_hours", "Ends with no sighting after (h)"),
            setting(s, "snapshot_check_minutes", "Picture asked for during a visit (min)"),
            setting(s, "payment_reminder_hours", "Payment reminder after (h)"),
        ],
        [
            f"A clip older than {STALE} only rebuilds past visits: it moves no open visit",
            f"Only a vehicle standing in a parking area counts: {parking}"
            if parking
            else "No parking area is drawn (Setup): a named vehicle counts wherever it is",
        ],
        None,
    )


def _alerts(r: Reader, watches: list[str]) -> Stage:
    s = r.settings
    channels = notify.channels(s)
    return Stage(
        "alerts",
        "Alerts",
        "Arrivals, departures, the doorbell and what your alerts watch for go to your phone,"
        " with the best picture of the clip.",
        bool(channels),
        [],
        [
            Setting("NTFY_URL, SMTP_HOST", "Channels", " and ".join(channels) or "none"),
            setting(
                s,
                "digest_hour",
                "Daily digest at",
                "off" if s.digest_hour is None else f"{s.digest_hour}:00",
            ),
        ],
        [
            "Watching for: " + (", ".join(watches) if watches else "nothing"),
            f"A clip older than {STALE} sends no alert",
        ],
        None,
    )


def _limits(r: Reader, known: int) -> list[Limit]:
    s = r.settings
    kept = sorted(set(detector.LABELS.values()) - {"animal"})
    animals = [n for n in clip.WILDLIFE if n != clip.NO_ANIMAL]
    seen = r.timings.get("plates", {})
    limits = [
        Limit(True, "Spots " + ", ".join(kept) + " and animals (" + ", ".join(animals) + ")"),
        Limit(True, "Finds clips by words, such as 'a white van', and finds similar pictures"),
        Limit(
            known > 0,
            f"Recognises the {known} vehicle(s) and people you named"
            if known
            else "Recognises nobody yet: name a car on a clip first",
        ),
        Limit(False, "Hears nothing: the sound of a clip is not read"),
        Limit(
            False,
            f"Sees one frame every {frames.SAMPLE_EVERY_S} s and at most {s.max_frames} per clip:"
            " something that passes in under a second can be missed",
        ),
        Limit(
            False,
            "Colour helps only in daylight: infrared night pictures have none, so at night a"
            " vehicle is told apart by its shape",
        ),
    ]
    if not s.read_plates:
        limits.append(Limit(False, "Reads no licence plates: READ_PLATES is off"))
    elif seen.get("tried") and not seen.get("read"):
        limits.append(
            Limit(
                False,
                f"Reads no plates from this camera so far: none of {seen['tried']} vehicle"
                f" box(es) in the last {seen['clips']} clips gave one",
            )
        )
    else:
        limits.append(
            Limit(True, f"Reads licence plates on vehicles at least {plates.MIN_WIDTH} px wide")
        )
    limits.append(
        Limit(True, "Recognises faces of the people you named")
        if s.face_recognition
        else Limit(False, "Recognises no faces: FACE_RECOGNITION is off")
    )
    limits.append(
        Limit(True, "Describes clips and recognises accidents")
        if r.chain
        else Limit(False, "Describes nothing and recognises no accident: no vision model is set up")
    )
    return limits
