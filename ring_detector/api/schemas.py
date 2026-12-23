"""What the API sends and accepts."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
)

from ring_detector.services.routing import KINDS, AlertKind
from ring_detector.services.users import Role

Category = Literal["incident", "wildlife", "known", "person", "vehicle", "animal", "quiet"]
# The stored values of text columns; Pydantic checks them when it builds a response.
EventKind = Literal["motion", "ding"]
EventStatus = Literal["pending", "done", "failed"]
DescribeStatus = Literal["none", "pending", "done", "failed"]
Incident = Literal["none", "possible", "likely"]
SubjectKind = Literal["vehicle", "person"]
DepartureReason = Literal["seen_leaving", "gone", "timeout", "manual"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)]
Notes = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class CameraOut(Out):
    uuid: UUID
    name: str
    model: str
    battery: int | None
    snapshot_at: datetime | None
    snapshot_pending: bool
    snapshot_requested_at: datetime | None = Field(description="Since when it is being taken")
    snapshot_error: str | None
    last_motion_at: datetime | None = Field(description="The newest clip with a stored picture")


class EventOut(Out):
    uuid: UUID
    camera: str
    camera_uuid: UUID
    kind: EventKind
    occurred_at: datetime
    status: EventStatus
    category: Category
    labels: dict[str, int]
    subjects: list[str]
    alerts: list[str] = Field(description="Alerts it set off")
    summary: str | None = Field(description="From the vision model, else Ring's own description")
    incident: Incident | None
    important: bool
    starred: bool
    has_clip: bool
    has_poster: bool
    duration_s: float | None
    url: str = Field(description="Opens this event in the web app")
    match: Literal["words", "picture"] | None = Field(
        description="Only in a search: `words` when a label, name, alert or the description says"
        " so, `picture` when it only looks similar and can be a look-alike"
    )


class EventPage(BaseModel):
    items: list[EventOut]
    next: UUID | None = Field(description="Pass as `cursor` for the next page")


class DetectionOut(Out):
    uuid: UUID
    label: str
    score: float
    x: float
    y: float
    w: float
    h: float
    plate: str | None
    subject_uuid: UUID | None
    subject: str | None
    subject_score: float | None
    teachable: Literal["vehicle", "person"] | None


class FrameOut(Out):
    uuid: UUID
    t_s: float
    available: bool
    detections: list[DetectionOut]


class VisitSpan(BaseModel):
    uuid: UUID
    subject: str
    subject_uuid: UUID
    arrived_at: datetime
    departed_at: datetime | None
    paid: bool


class Mark(BaseModel):
    """A clip on a day's bar."""

    uuid: UUID
    at: datetime
    category: Category
    alert: bool = Field(description="It set off an alert")
    headline: str = Field(description="What to call it")
    subjects: list[str]
    has_poster: bool
    duration_s: float | None


class StageTimeOut(Out):
    key: str
    title: str
    ms: float


class FoundOut(Out):
    label: str
    boxes: int = Field(description="Boxes over all the frames")
    best_score: float = Field(description="The detector's highest confidence, 0 to 1")


class MatchOut(Out):
    subject: str
    kind: Literal["vehicle", "person"]
    score: float = Field(description="The best frame's score")
    threshold: float = Field(description="A frame matches from this score")
    sure: float | None = Field(description="Vehicles: one frame of the clip must reach this")
    by_plate: bool = Field(description="Named by its licence plate")


class ProcessingOut(Out):
    """How this clip was analysed."""

    frames: int
    stages: list[StageTimeOut] = Field(
        description="Milliseconds per stage, in order; empty for clips analysed before they were"
        " timed"
    )
    found: list[FoundOut]
    matches: list[MatchOut]
    people: int = Field(description="Person boxes")
    faces: int = Field(description="Person boxes in which a face was found")
    plates_tried: int | None = Field(description="Vehicle boxes searched for a plate")
    plates: list[str]
    written_by: str | None = Field(description="Where the description was written")
    thresholds_then: bool = Field(
        description="True: the thresholds when the clip was analysed; false: today's"
    )


class EventDetail(EventOut):
    error: str | None
    ring_description: str | None
    described_by: str | None
    describe_status: DescribeStatus
    frames: list[FrameOut]
    visits: list[VisitSpan] = Field(
        description="Visits of those seen in the clip that were going on at its time"
    )
    previous: UUID | None = Field(description="The clip before this one on the same day")
    next: UUID | None
    processing: ProcessingOut


class EventEdit(BaseModel):
    starred: bool


class DescribeOlder(BaseModel):
    days: Annotated[int, Field(ge=1, le=365, description="How far back to look for clips")]


class DescribeQueued(BaseModel):
    queued: int = Field(description="Clips now waiting for a description")


class SummaryOut(Out):
    """A day at the house, told."""

    uuid: UUID
    day: date
    starts_at: datetime = Field(description="Midnight at the house")
    facts: str = Field(description="Counts, visits and alerts, written by code")
    text: str | None = Field(description="A few sentences by the model; null without one")
    written_by: str | None = Field(description="The model")
    status: Literal["pending", "done"] = Field(description="`pending`: the text is still to come")


class SimilarOut(BaseModel):
    detection_uuid: UUID
    similarity: float
    event: EventOut


class UnnamedSighting(BaseModel):
    detection: UUID = Field(description="Its newest crop")
    event: UUID
    at: datetime
    label: str
    times_seen: int = Field(description="Clips of the last 30 days with something that looks alike")


class SubjectOut(Out):
    uuid: UUID
    name: str
    kind: SubjectKind
    description: str
    plate: str
    notify_arrival: bool
    notify_departure: bool
    pay_on_departure: bool
    pay_amount: Decimal | None
    pay_url: str
    examples: int
    counter_examples: int
    here_since: datetime | None
    last_seen_at: datetime | None


class SubjectDetail(SubjectOut):
    visits_this_month: int = Field(description="Visits that began this month at the house")
    visits_this_week: int = Field(description="Visits that began since Monday at the house")
    unpaid_visits: int = Field(description="Ended visits with a payment still due")
    unpaid_total: Decimal = Field(description="What those visits come to")


class WeekCount(BaseModel):
    week_start: date = Field(description="A Monday at the house")
    visits: int


class MonthTotal(BaseModel):
    month: date = Field(description="Its first day")
    visits: int
    paid_total: Decimal
    unpaid_total: Decimal = Field(description="Still to pay for the ended visits of the month")


class SubjectStats(BaseModel):
    per_week: list[WeekCount] = Field(description="Every week asked for, oldest first")
    usual_weekdays: list[int] = Field(
        description="0 is Monday. Empty under 3 visits, or when no day stands out"
    )
    usual_arrival: str | None = Field(description="HH:MM at the house; null under 3 visits")
    median_minutes: int | None = Field(description="Of the visits seen to end; null under 3 visits")
    per_month: list[MonthTotal] = Field(description="The months with visits, whole, oldest first")


class SubjectEdit(BaseModel):
    name: Name
    kind: SubjectKind = "vehicle"
    description: Label = ""
    plate: Annotated[str, StringConstraints(strip_whitespace=True, max_length=12)] = ""
    notify_arrival: bool = True
    notify_departure: bool = True
    pay_on_departure: bool = False
    pay_amount: Annotated[Decimal, Field(ge=0, le=100_000, decimal_places=2)] | None = None
    pay_url: HttpUrl | Literal[""] = ""


class ExampleOut(Out):
    uuid: UUID
    positive: bool
    automatic: bool
    has_crop: bool


class TeachIn(BaseModel):
    detection: UUID
    positive: bool = True


class TeachOut(BaseModel):
    matches: int = Field(description="Recent detections that are now this subject")


class ReviewItem(Out):
    uuid: UUID = Field(description="The crop's detection; teach it to the subject to answer")
    subject_uuid: UUID
    subject: str
    event: UUID
    at: datetime


class ReviewPage(Out):
    items: list[ReviewItem]
    next: UUID | None = Field(description="Ask with this cursor for older questions")


class VisitOut(Out):
    uuid: UUID
    subject: str
    subject_uuid: UUID
    camera: str
    arrived_at: datetime
    last_seen_at: datetime
    departed_at: datetime | None
    departure_reason: DepartureReason | None
    minutes: int
    payment_due: bool
    amount: Decimal | None
    paid_at: datetime | None
    pay_url: str
    pay_per_visit: bool = Field(description="The subject is paid for each visit")
    from_history: bool = Field(
        description="Found afterwards in old clips: never alerted, owed only once marked paid"
    )
    arrival_event: UUID | None
    departure_event: UUID | None
    notes_preview: str = Field(description="The first 80 characters of the notes")
    summary: str | None = Field(description="What happened in the visit, by the model")


class VisitClip(BaseModel):
    uuid: UUID
    occurred_at: datetime
    category: Category
    headline_labels: dict[str, int] = Field(description="What was seen, most at once")
    subjects: list[str]
    has_poster: bool
    duration_s: float | None
    shows_subject: bool = Field(description="The visit's vehicle or person is in it")


class VisitDetail(VisitOut):
    notes: str
    arrival_frame: UUID | None = Field(description="The picture of the arrival, if still stored")
    departure_frame: UUID | None = Field(description="The picture of the departure, if seen")
    clips: list[VisitClip] = Field(
        description="The camera's clips from 5 minutes before to 5 minutes after, oldest first"
    )
    clips_more: bool = Field(description="There are more clips than the 200 listed")
    previous: UUID | None = Field(description="The subject's visit before this one")
    next: UUID | None


class VisitPage(BaseModel):
    items: list[VisitOut]
    next: UUID | None


class VisitEdit(BaseModel):
    paid: bool | None = None
    amount: Annotated[Decimal, Field(ge=0, le=100_000, decimal_places=2)] | None = None
    departed: Literal[True] | None = Field(None, description="End an open visit now")
    notes: Notes | None = None


class StayReportOut(BaseModel):
    """A stay of guests or the owner that is over."""

    uuid: UUID = Field(description="The stay")
    state: Literal["guests", "owner"]
    starts_at: datetime
    ends_at: datetime
    facts: str = Field(
        description="Dates, who came, wildlife and incidents, written by code; empty until written"
    )
    text: str | None = Field(description="Two sentences by the model; null without one")
    written_by: str | None = Field(description="The model")
    status: Literal["pending", "done"] = Field(description="`pending`: the text is still to come")
    turnover: list[VisitOut] = Field(
        description="The first visit after the stay of each one paid per visit"
    )


class StayReportPage(BaseModel):
    items: list[StayReportOut] = Field(description="The last ended first")
    next: UUID | None = Field(description="Ask with this cursor for older stays")


class DayActivity(BaseModel):
    day: date
    starts_at: datetime = Field(description="Midnight at the house")
    ends_at: datetime = Field(description="The next midnight; 23 or 25 hours on when clocks change")
    marks: list[Mark] = Field(description="The day's clips, oldest first")
    marks_more: bool = Field(description="Only the newest 500 are listed")
    visits: list[VisitSpan] = Field(description="Visits going on at some point of the day")
    counts: dict[Category, int]
    previous_day: date | None = Field(description="The last day before this one that has clips")
    next_day: date | None


class DayCount(BaseModel):
    day: date
    counts: dict[Category, int]
    visits: int = Field(description="Visits that began this day")


class WatchOut(Out):
    uuid: UUID
    name: str
    kind: Literal["object", "scene", "incident", "ding"]
    label: str
    prompt: str
    contrast: list[str]
    threshold: float
    priority: Literal["default", "high", "urgent"]
    channels: list[Literal["ntfy", "email"]]
    cooldown_minutes: int
    enabled: bool
    scene_on: bool
    last_fired_at: datetime | None


class WatchEdit(BaseModel):
    name: Name
    kind: Literal["object", "scene", "incident", "ding"]
    label: Label = ""
    prompt: Label = ""
    contrast: Annotated[list[Label], Field(max_length=8)] = []
    threshold: Annotated[float, Field(gt=0, lt=1)] = 0.5
    priority: Literal["default", "high", "urgent"] = "default"
    channels: list[Literal["ntfy", "email"]] = ["ntfy", "email"]
    cooldown_minutes: Annotated[int, Field(ge=0, le=10_080)] = 30
    enabled: bool = True


class WatchTry(BaseModel):
    kind: Literal["object", "scene"]
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=200)]
    contrast: Annotated[list[Label], Field(max_length=8)] = []


class WatchTryHit(BaseModel):
    score: float
    event: EventOut


class ActionOut(BaseModel):
    done: Literal["paid", "snooze"]


class NotificationOut(Out):
    uuid: UUID
    created_at: datetime
    channel: str
    person: str = Field(description="Whose alert; empty for the house channel")
    title: str
    body: str
    status: Literal["pending", "sent", "failed"]
    error: str | None
    sent_at: datetime | None


class CameraPicture(BaseModel):
    at: datetime
    event: UUID | None = Field(description="The event it is from; null: the last live snapshot")


class OverviewCamera(CameraOut):
    picture: CameraPicture | None = Field(description="The newest picture there is of this camera")


# A place in a picture, as fractions of it from its top left.
Fraction = Annotated[float, Field(ge=0, le=1)]
ZoneKind = Literal["ignore", "parking"]
Corners = Annotated[list[tuple[Fraction, Fraction]], Field(min_length=3, max_length=20)]


class ZoneEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ZoneKind = Field(
        description="`ignore`: what stands there is dropped. `parking`: if a camera has any, only"
        " vehicles standing in one count for visits"
    )
    points: Corners = Field(description="The area's corners in order, [x, y] each")


class ZoneOut(Out):
    uuid: UUID
    kind: ZoneKind
    points: list[tuple[float, float]]


class CameraZones(BaseModel):
    zones: list[ZoneOut]
    picture: CameraPicture | None = Field(description="The newest picture, to draw on")


class ZonesEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    zones: Annotated[list[ZoneEdit], Field(max_length=12)] = Field(
        description="All of the camera's areas"
    )


class DrawnBox(BaseModel):
    """A rectangle on a picture, as fractions of it."""

    x: Fraction
    y: Fraction
    w: Annotated[float, Field(gt=0, le=1)]
    h: Annotated[float, Field(gt=0, le=1)]


class BoxTeachIn(BaseModel):
    event: UUID
    t_s: Annotated[float, Field(ge=0)] = Field(description="Seconds in, of a stored picture")
    box: DrawnBox


class KnownLately(BaseModel):
    subject: str
    subject_uuid: UUID
    last_visit: VisitSpan | None
    visits_this_week: int


class Today(BaseModel):
    starts_at: datetime = Field(description="Midnight at the house")
    ends_at: datetime
    counts: dict[Category, int]
    marks: list[Mark] = Field(description="The newest 200 clips of today, oldest first")
    visits: list[VisitSpan] = Field(description="Visits going on at some point of today")


HouseStateName = Literal["empty", "guests", "owner"]


class HouseOut(BaseModel):
    """Who has the house."""

    state: HouseStateName
    source: Literal["manual", "car", "ical", "none"] = Field(
        description="Set by hand, an unknown car parked over an hour, the calendar, or nothing"
    )
    since: datetime | None
    until: datetime | None = Field(description="The booking's check-out")
    calendar: bool = Field(description="A booking calendar is set up (ICAL_URL)")


class HouseEdit(BaseModel):
    state: HouseStateName | Literal["auto"] = Field(
        description="auto: back to the calendar and the parked-car rule"
    )


class Overview(BaseModel):
    """What is going on at the house now."""

    house: HouseOut
    cameras: list[OverviewCamera]
    here_now: list[VisitOut]
    to_pay: list[VisitOut]
    known_lately: list[KnownLately] = Field(description="Latest visitor first, then the rest")
    today: Today
    notable: list[EventOut] = Field(description="Important events of the last 7 days, newest first")
    scenes: list[str] = Field(description="Scene watches that are true now, such as snow")
    last_event_at: datetime | None
    summary: SummaryOut | None = Field(description="The newest finished day, told")


class CheckOut(BaseModel):
    key: str
    title: str
    state: Literal["ok", "todo", "off", "error"]
    detail: str
    help: str


class BacklogOut(BaseModel):
    """Old events read from Ring's history (`ringd history`), from the first that still waits."""

    waiting: int = Field(description="Due within a day")
    parked: int = Field(description="Put off further than a day; `ringd history --resume`")
    done: int
    failed: int
    seconds_left: int | None = Field(
        description="For the waiting ones, at the recent pace of old clips; null when none "
        "waits or the worker has not measured one"
    )


class SystemOut(BaseModel):
    version: str
    ring: Literal["sign_in", "sign_in_again", "connecting", "connected", "offline"]
    checks: list[CheckOut]
    clip_bytes: int
    clip_limit_bytes: int
    disk_free_bytes: int
    waiting: int = Field(description="Clips that wait and are due within a day")
    backlog: BacklogOut | None = Field(description="Null when no old event waits")
    keep_routine_days: int
    keep_important_days: int
    describer: str
    describer_state: Literal["off", "ok", "waiting"] = Field(
        description="`waiting`: the model is not answering, and clips wait for it"
    )
    describe_waiting: int = Field(description="Clips that wait for a description")
    undescribed: int = Field(
        description="Clips of the last 14 days without a description that can still get one"
    )
    timezone: str
    public_url: str


def _digits(code: SecretStr) -> SecretStr:
    digits = code.get_secret_value().strip()
    if not (digits.isascii() and digits.isdigit()):
        raise ValueError("The code has only digits")
    return SecretStr(digits)


class RingSignInIn(BaseModel):
    email: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=254)]
    password: Annotated[SecretStr, Field(min_length=1, max_length=200)]
    code: Annotated[SecretStr, Field(max_length=12), AfterValidator(_digits)] | None = Field(
        None, description="The code Ring sent, when it asked for one"
    )


class RingSignInOut(BaseModel):
    outcome: Literal["signed_in", "code_needed"]


class Problem(BaseModel):
    detail: str


class SessionIn(BaseModel):
    token: Annotated[str, StringConstraints(max_length=500)]


class SessionOut(BaseModel):
    required: bool
    signed_in: bool
    role: Role | None = Field(description="Of whoever is signed in")
    name: str = Field(description="Of a person added on Setup, else empty")


Topic = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[-_A-Za-z0-9]{0,64}$")]
# One plain address, so it can name no second recipient.
Email = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, max_length=254, pattern=r"^$|^[^@\s,;<>]+@[^@\s,;<>]+$"
    ),
]


class UserEdit(BaseModel):
    name: Name
    role: Role = "viewer"
    kinds: Annotated[list[AlertKind], Field(max_length=len(KINDS))] = []
    ntfy_topic: Topic = Field("", description="Their own topic on the ntfy server")
    email: Email = ""


class UserOut(Out):
    uuid: UUID
    name: str
    role: Role
    kinds: list[AlertKind]
    ntfy_topic: str
    email: str


class UserMadeOut(BaseModel):
    user: UserOut
    token: str = Field(description="Their personal token, shown this once")


class Sent(BaseModel):
    sent: list[str]
    errors: dict[str, str]


class SettingOut(Out):
    key: str = Field(description="The setting in .env")
    label: str
    value: str


class ModelOut(Out):
    name: str
    role: str
    file: str | None
    size_bytes: int | None = Field(description="On disk; null when not in the models folder")
    device: str | None = Field(
        description="Where it runs, as the monitor reported; null until then"
    )


class TimingOut(Out):
    median_ms: float
    p90_ms: float
    clips: int


class StageOut(Out):
    key: str
    title: str
    does: str
    on: bool
    models: list[ModelOut]
    settings: list[SettingOut]
    facts: list[str]
    timing: TimingOut | None = Field(description="Over the last clips; null when not timed")


class LimitOut(Out):
    can: bool
    text: str


class PipelineOut(Out):
    """What the monitor does to each clip, from the code, the settings and its reports."""

    stages: list[StageOut]
    limits: list[LimitOut]
    window: int = Field(description="The timings cover at most this many of the last clips")
    timings_at: datetime | None
    devices_at: datetime | None


# --- Describing models ---

ProviderName = Literal["local", "claude", "openai"]


class LlmProviderOut(BaseModel):
    """One describing model. Its key is never sent: only whether .env has one, and which name."""

    model_config = ConfigDict(from_attributes=True)

    name: ProviderName
    label: str
    enabled: bool
    set_up: bool = Field(description="It can be asked: a key in .env, or a local address and model")
    key_set: bool
    key_env: str = Field(description="The .env name the key goes in")
    model: str
    default_model: str = Field(description="The model .env gives")
    url: str | None = Field(description="The local model's address; null for the cloud ones")
    default_url: str | None
    sends: str = Field(description="What leaves the house when it is asked")
    last_ok_at: datetime | None
    last_latency_ms: int | None
    last_error: str | None
    last_error_at: datetime | None


class RecentDescriptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    uuid: UUID = Field(description="The event")
    occurred_at: datetime
    model: str
    provider: ProviderName | None = Field(description="Null when no provider has that model now")


class LlmProvidersOut(BaseModel):
    providers: list[LlmProviderOut] = Field(description="In the order they are asked")
    recent: list[RecentDescriptionOut] = Field(description="The newest descriptions, newest first")


class LlmProviderEdit(BaseModel):
    """Anything else, a key above all, is refused."""

    model_config = ConfigDict(extra="forbid")

    name: ProviderName
    enabled: bool
    model: Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)] = Field(
        "", description="Empty keeps .env's"
    )
    url: HttpUrl | Literal[""] = Field("", description="Local only; empty keeps .env's")


def _each_once(given: list[LlmProviderEdit]) -> list[LlmProviderEdit]:
    if sorted(p.name for p in given) != ["claude", "local", "openai"]:
        raise ValueError("Give local, claude and openai, each once, in the order to ask them")
    return given


class LlmProvidersEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    providers: Annotated[list[LlmProviderEdit], AfterValidator(_each_once)] = Field(
        description="All three, in the order to ask them"
    )


class LlmTestOut(BaseModel):
    ok: bool
    latency_ms: int
    summary: str | None = Field(description="What it said of the test picture")
    error: str | None = Field(description="What went wrong, in plain words")


class WildlifeShot(Out):
    event: UUID
    at: datetime
    score: float
    frame: UUID | None = Field(description="The best frame still stored; else use the poster")
    has_clip: bool
    has_poster: bool


class WildlifeSpecies(Out):
    label: str
    clips: int = Field(description="Clips of this month with this animal")
    best: list[WildlifeShot] = Field(description="The best first; these clips are kept for good")


class WildlifeMonth(Out):
    month: str = Field(description="YYYY-MM at the house")
    species: list[WildlifeSpecies] = Field(description="Bears, then deer, then by clips")


class WildlifePage(BaseModel):
    items: list[WildlifeMonth] = Field(description="Newest first")
    next: str | None = Field(description="Pass as `cursor` for older months")


class SnowPictureOut(Out):
    uuid: UUID
    day: date
    at: datetime
    camera: str


class SnowReport(BaseModel):
    on: bool = Field(description="The snow alert saw snow at its last look")
    line: str = Field(description="One sentence that says so")
    items: list[SnowPictureOut] = Field(description="One picture a morning, newest first")
    next: date | None = Field(description="Pass as `before` for older mornings")
