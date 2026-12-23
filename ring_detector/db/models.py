"""Tables. Integer keys join rows; the `uuid` columns are the only ids that leave the backend."""

from __future__ import annotations

import uuid as uuidlib
from datetime import date, datetime
from decimal import Decimal
from typing import Any, ClassVar

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    MetaData,
    Numeric,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

EMBED_DIM = 512
COLOR_DIM = 48

# The wild animals `vision.clip` names (pets and birds are not wildlife). The wildlife index holds
# the events with one of them; queries use the same text, or the planner cannot match the index.
WILD_LABELS = ("bear", "bobcat", "coyote", "deer", "fox", "raccoon", "skunk", "turkey")
HAS_WILDLIFE = f"events.labels ?| ARRAY[{', '.join(repr(label) for label in WILD_LABELS)}]"


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "pk": "pk_%(table_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
        }
    )
    type_annotation_map: ClassVar = {
        datetime: DateTime(timezone=True),
        str: Text,
        dict[str, Any]: JSONB,
    }


class Row(Base):
    __abstract__ = True

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    uuid: Mapped[uuidlib.UUID] = mapped_column(server_default=func.gen_random_uuid(), unique=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Camera(Row):
    __tablename__ = "cameras"

    ring_id: Mapped[int | None] = mapped_column(BigInteger, unique=True)
    name: Mapped[str]
    model: Mapped[str] = mapped_column(server_default="")
    battery: Mapped[int | None]
    snapshot_path: Mapped[str | None]
    snapshot_at: Mapped[datetime | None]
    snapshot_requested_at: Mapped[datetime | None]
    snapshot_error: Mapped[str | None]


class Event(Row):
    __tablename__ = "events"
    __table_args__ = (
        UniqueConstraint("camera_id", "ring_event_id"),
        Index("ix_events_occurred_at_id", text("occurred_at DESC"), text("id DESC")),
        Index(
            "ix_events_category_occurred_at_id",
            "category",
            text("occurred_at DESC"),
            text("id DESC"),
        ),
        # The worker's claim query.
        Index("ix_events_queue", "occurred_at", "id", postgresql_where=text("status = 'pending'")),
        # Old clips downloaded ahead of their analysis.
        Index(
            "ix_events_fetched",
            "occurred_at",
            "id",
            postgresql_where=text("status = 'pending' AND clip_path IS NOT NULL"),
        ),
        # The backlog: what was stored since it began.
        Index("ix_events_created_at", "created_at"),
        Index(
            "ix_events_describe_queue", "id", postgresql_where=text("describe_status = 'pending'")
        ),
        Index(
            "ix_events_notable",
            text("occurred_at DESC"),
            text("id DESC"),
            postgresql_where=text("important"),
        ),
        Index("ix_events_words", "words", postgresql_using="gin"),
        # The newest picture of each camera, for the overview.
        Index(
            "ix_events_camera_pictured",
            "camera_id",
            text("occurred_at DESC"),
            text("id DESC"),
            postgresql_where=text("poster_frame_id IS NOT NULL"),
        ),
        # Retention reads the oldest footage.
        Index("ix_events_footage", "occurred_at", postgresql_where=text("clip_path IS NOT NULL")),
        # The newest descriptions, and who wrote them.
        Index("ix_events_described", "id", postgresql_where=text("described_by IS NOT NULL")),
        # The wildlife log and the clips it keeps.
        Index(
            "ix_events_wildlife",
            text("occurred_at DESC"),
            text("id DESC"),
            postgresql_where=text(HAS_WILDLIFE),
        ),
    )

    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"))
    ring_event_id: Mapped[int | None] = mapped_column(BigInteger)
    kind: Mapped[str]  # motion | ding
    occurred_at: Mapped[datetime]
    status: Mapped[str] = mapped_column(server_default="pending")  # pending | done | failed
    attempts: Mapped[int] = mapped_column(server_default="0")
    next_try_at: Mapped[datetime] = mapped_column(server_default=func.now())
    error: Mapped[str | None]
    # What Ring's history said: recording status, picture link, kind, when it was read. Null
    # until a history read lists the event.
    ring_row: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    # How the worker processed it: milliseconds per stage, plates tried, the thresholds then.
    processing: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))

    clip_path: Mapped[str | None]
    clip_bytes: Mapped[int] = mapped_column(BigInteger, server_default="0")
    duration_s: Mapped[float | None]
    poster_frame_id: Mapped[int | None] = mapped_column(BigInteger)

    category: Mapped[str] = mapped_column(server_default="quiet")
    labels: Mapped[dict[str, Any]] = mapped_column(server_default="{}")  # {"car": 2}, most at once
    starred: Mapped[bool] = mapped_column(server_default="false")
    important: Mapped[bool] = mapped_column(server_default="false")

    # Names of the alerts it set off, as they were called then.
    alerts: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")

    ring_description: Mapped[str | None]
    describe_status: Mapped[str] = mapped_column(server_default="none")  # none|pending|done|failed
    summary: Mapped[str | None]
    incident: Mapped[str | None]  # none | possible | likely
    described_by: Mapped[str | None]
    # What search reads in the descriptions, kept by the database.
    words: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(summary, '') || ' ' || "
            "coalesce(ring_description, ''))",
            persisted=True,
        ),
        deferred=True,
    )

    camera: Mapped[Camera] = relationship()
    frames: Mapped[list[Frame]] = relationship(order_by="Frame.t_s", viewonly=True)


class Frame(Row):
    __tablename__ = "frames"
    __table_args__ = (
        Index(
            "ix_frames_embedding_vchordrq",
            "embedding",
            postgresql_using="vchordrq",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    t_s: Mapped[float]
    path: Mapped[str | None]  # null once retention removed the picture
    width: Mapped[int]
    height: Mapped[int]
    embedding: Mapped[Any] = mapped_column(Vector(EMBED_DIM))

    detections: Mapped[list[Detection]] = relationship(viewonly=True)


class Subject(Row):
    """A known vehicle or person."""

    __tablename__ = "subjects"

    name: Mapped[str] = mapped_column(unique=True)
    kind: Mapped[str]  # vehicle | person
    description: Mapped[str] = mapped_column(server_default="")
    plate: Mapped[str] = mapped_column(server_default="")
    notify_arrival: Mapped[bool] = mapped_column(server_default="true")
    notify_departure: Mapped[bool] = mapped_column(server_default="true")
    pay_on_departure: Mapped[bool] = mapped_column(server_default="false")
    pay_amount: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))
    pay_url: Mapped[str] = mapped_column(server_default="")


class Detection(Row):
    __tablename__ = "detections"
    __table_args__ = (
        # "Find similar" searches crops.
        Index(
            "ix_detections_embedding_vchordrq",
            "embedding",
            postgresql_using="vchordrq",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_detections_subject_id_event_id", "subject_id", "event_id"),
    )

    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    frame_id: Mapped[int] = mapped_column(ForeignKey("frames.id", ondelete="CASCADE"), index=True)
    label: Mapped[str]
    score: Mapped[float]
    # Fractions of the frame, 0 to 1.
    x: Mapped[float]
    y: Mapped[float]
    w: Mapped[float]
    h: Mapped[float]
    embedding: Mapped[Any | None] = mapped_column(Vector(EMBED_DIM))
    color: Mapped[Any | None] = mapped_column(Vector(COLOR_DIM))
    face: Mapped[Any | None] = mapped_column(Vector(EMBED_DIM))
    plate: Mapped[str | None]
    subject_id: Mapped[int | None] = mapped_column(ForeignKey("subjects.id", ondelete="SET NULL"))
    subject_score: Mapped[float | None]
    # False: a vehicle that stood outside every parking area drawn when the clip was analysed.
    counts_for_visits: Mapped[bool] = mapped_column(server_default="true")

    subject: Mapped[Subject | None] = relationship()


class Zone(Row):
    """An area the owner drew on a camera's picture."""

    __tablename__ = "zones"
    # zones.of_camera: WHERE camera_id = ? ORDER BY id.
    __table_args__ = (
        CheckConstraint("kind IN ('ignore', 'parking')", name="kind"),
        Index("ix_zones_camera_id_id", "camera_id", "id"),
    )

    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str]  # ignore | parking
    # [[x, y], ...], fractions of the picture from its top left.
    points: Mapped[list[list[float]]] = mapped_column(JSONB)


class SubjectExample(Row):
    """A crop that is (positive) or is not (negative) the subject, with its own vectors."""

    __tablename__ = "subject_examples"
    __table_args__ = (UniqueConstraint("subject_id", "detection_uuid"),)

    subject_id: Mapped[int] = mapped_column(ForeignKey("subjects.id", ondelete="CASCADE"))
    detection_uuid: Mapped[uuidlib.UUID | None]
    positive: Mapped[bool]
    automatic: Mapped[bool] = mapped_column(server_default="false")
    embedding: Mapped[Any] = mapped_column(Vector(EMBED_DIM))
    color: Mapped[Any | None] = mapped_column(Vector(COLOR_DIM))
    crop_path: Mapped[str | None]


class Visit(Row):
    __tablename__ = "visits"
    __table_args__ = (
        # One open visit per subject, enforced here and not in code.
        Index(
            "uq_visits_open_subject",
            "subject_id",
            unique=True,
            postgresql_where=text("departed_at IS NULL"),
        ),
        Index("ix_visits_subject_id_departed_at", "subject_id", "departed_at"),
        Index("ix_visits_subject_id_arrived_at", "subject_id", text("arrived_at DESC")),
        Index("ix_visits_arrived_at_id", text("arrived_at DESC"), text("id DESC")),
        Index(
            "ix_visits_unpaid",
            "departed_at",
            postgresql_where=text("payment_due AND paid_at IS NULL"),
        ),
    )

    subject_id: Mapped[int] = mapped_column(ForeignKey("subjects.id", ondelete="CASCADE"))
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"))
    arrived_at: Mapped[datetime]
    last_seen_at: Mapped[datetime]
    departed_at: Mapped[datetime | None]
    departure_reason: Mapped[str | None]  # seen_leaving | gone | timeout | manual
    parked: Mapped[bool] = mapped_column(server_default="false")
    misses: Mapped[int] = mapped_column(server_default="0")
    arrival_event_id: Mapped[int | None] = mapped_column(
        ForeignKey("events.id", ondelete="SET NULL")
    )
    departure_event_id: Mapped[int | None] = mapped_column(
        ForeignKey("events.id", ondelete="SET NULL")
    )
    payment_due: Mapped[bool] = mapped_column(server_default="false")
    amount: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))
    paid_at: Mapped[datetime | None]
    reminded_at: Mapped[datetime | None]
    notes: Mapped[str] = mapped_column(server_default="")
    # Put together afterwards from clips that were old when read: no alert, owed only if marked.
    from_history: Mapped[bool] = mapped_column(server_default="false")

    subject: Mapped[Subject] = relationship()
    camera: Mapped[Camera] = relationship()
    arrival_event: Mapped[Event | None] = relationship(foreign_keys=[arrival_event_id])
    departure_event: Mapped[Event | None] = relationship(foreign_keys=[departure_event_id])
    # Loaded in one more query for all the visits of a list.
    summary: Mapped[Summary | None] = relationship(lazy="selectin", viewonly=True)


class Summary(Row):
    """A day at the house, one visit, or one stay, told in a few sentences."""

    __tablename__ = "summaries"
    __table_args__ = (
        CheckConstraint("num_nonnulls(day, visit_id, stay_id) = 1", name="one_subject"),
        Index("ix_summaries_queue", "ends_at", postgresql_where=text("status = 'pending'")),
        # The stay reports, and those still to be sent.
        Index(
            "ix_summaries_stays",
            text("ends_at DESC"),
            text("id DESC"),
            postgresql_where=text("stay_id IS NOT NULL"),
        ),
        Index(
            "ix_summaries_unsent",
            "ends_at",
            "id",
            postgresql_where=text("stay_id IS NOT NULL AND sent_at IS NULL"),
        ),
    )

    day: Mapped[date | None] = mapped_column(unique=True)  # at the house
    visit_id: Mapped[int | None] = mapped_column(
        ForeignKey("visits.id", ondelete="CASCADE"), unique=True
    )
    stay_id: Mapped[int | None] = mapped_column(
        ForeignKey("stays.id", ondelete="CASCADE"), unique=True
    )
    starts_at: Mapped[datetime]
    ends_at: Mapped[datetime] = mapped_column(index=True)  # not included
    facts: Mapped[str] = mapped_column(server_default="")  # written by code
    text: Mapped[str | None]  # written by the model
    written_by: Mapped[str | None]
    written_at: Mapped[datetime | None]
    status: Mapped[str] = mapped_column(server_default="pending")  # pending | done
    attempts: Mapped[int] = mapped_column(server_default="0")  # bad answers so far
    sent_at: Mapped[datetime | None]  # a stay report: when its alert was queued

    visit: Mapped[Visit | None] = relationship(viewonly=True)
    stay: Mapped[Stay | None] = relationship(viewonly=True)


class Watch(Row):
    """Something to be told about."""

    __tablename__ = "watches"

    name: Mapped[str] = mapped_column(unique=True)
    kind: Mapped[str]  # object | scene | incident | ding
    label: Mapped[str] = mapped_column(server_default="")  # object: "bear"
    prompt: Mapped[str] = mapped_column(server_default="")  # scene: what to look for
    contrast: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")
    threshold: Mapped[float] = mapped_column(server_default="0.5")
    priority: Mapped[str] = mapped_column(server_default="default")  # default | high | urgent
    channels: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{ntfy,email}")
    cooldown_minutes: Mapped[int] = mapped_column(server_default="30")
    enabled: Mapped[bool] = mapped_column(server_default="true")
    scene_on: Mapped[bool] = mapped_column(server_default="false")
    last_fired_at: Mapped[datetime | None]
    snoozed_until: Mapped[datetime | None]  # its alerts are not sent until then


class User(Row):
    """A named person of the house: what they may do and which alerts they get."""

    __tablename__ = "users"
    __table_args__ = (CheckConstraint("role IN ('owner', 'viewer')", name="role"),)

    name: Mapped[str] = mapped_column(unique=True)
    role: Mapped[str] = mapped_column(server_default="viewer")  # owner | viewer
    # scrypt of their token; the token itself is not kept.
    token_salt: Mapped[bytes]
    token_hash: Mapped[bytes]
    kinds: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")
    ntfy_topic: Mapped[str] = mapped_column(server_default="")
    email: Mapped[str] = mapped_column(server_default="")


class Notification(Row):
    """Outbox and history."""

    __tablename__ = "notifications"
    __table_args__ = (
        UniqueConstraint("dedupe_key"),
        Index("ix_notifications_queue", "next_try_at", postgresql_where=text("status = 'pending'")),
        # Removing a person removes their rows.
        Index("ix_notifications_user_id", "user_id", postgresql_where=text("user_id IS NOT NULL")),
    )

    # Whom it is for; null is the house channel of .env.
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))

    channel: Mapped[str]
    title: Mapped[str]
    body: Mapped[str]
    priority: Mapped[str] = mapped_column(server_default="default")
    tags: Mapped[str] = mapped_column(server_default="")
    link: Mapped[str] = mapped_column(server_default="")
    action_label: Mapped[str] = mapped_column(server_default="")
    action_url: Mapped[str] = mapped_column(server_default="")
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id", ondelete="SET NULL"))
    dedupe_key: Mapped[str]
    status: Mapped[str] = mapped_column(server_default="pending")  # pending | sent | failed
    attempts: Mapped[int] = mapped_column(server_default="0")
    next_try_at: Mapped[datetime] = mapped_column(server_default=func.now())
    sent_at: Mapped[datetime | None]
    error: Mapped[str | None]
    replaces: Mapped[uuidlib.UUID | None]  # the notification this one updates
    # What can be done from the alert, "paid:<visit uuid>"; signed only as it is sent.
    buttons: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default="{}")

    user: Mapped[User | None] = relationship()

    @property
    def person(self) -> str:
        """Whose alert it is; empty for the house channel."""
        return self.user.name if self.user else ""


class ActionToken(Row):
    """An alert's button that was used; its `uuid` is the id in the signed token."""

    __tablename__ = "action_tokens"
    __table_args__ = (Index("ix_action_tokens_expires_at", "expires_at"),)

    expires_at: Mapped[datetime]


class Stay(Row):
    """A stretch of time in which the house was empty, or had guests or the owner. One row ends
    where the next begins."""

    __tablename__ = "stays"
    __table_args__ = (
        # One open row, enforced here and not in code.
        Index(
            "uq_stays_open",
            "ends_at",
            unique=True,
            postgresql_where=text("ends_at IS NULL"),
            postgresql_nulls_not_distinct=True,
        ),
        Index("ix_stays_starts_at_id", text("starts_at DESC"), text("id DESC")),
        CheckConstraint("state IN ('empty', 'guests', 'owner')", name="state"),
        CheckConstraint("source IN ('manual', 'car', 'ical', 'none')", name="source"),
    )

    state: Mapped[str]
    source: Mapped[str]
    ref: Mapped[str] = mapped_column(server_default="")  # which booking, or which car
    starts_at: Mapped[datetime]
    ends_at: Mapped[datetime | None]
    expected_end: Mapped[datetime | None]  # a booking's check-out


class SnowPicture(Row):
    """The morning's picture while snow was on the ground. Retention leaves it."""

    __tablename__ = "snow_pictures"

    day: Mapped[date] = mapped_column(unique=True)  # at the house
    taken_at: Mapped[datetime]
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id"))
    path: Mapped[str]

    camera: Mapped[Camera] = relationship()


class WorkerState(Base):
    __tablename__ = "worker_state"

    key: Mapped[str] = mapped_column(primary_key=True)
    value: Mapped[dict[str, Any]]
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())


class LlmProvider(Base):
    """The owner's choices for one describing model over the .env defaults (null keeps the
    default), and how it went the last time it was asked. Its key stays in .env."""

    __tablename__ = "llm_providers"
    __table_args__ = (CheckConstraint("name IN ('local', 'claude', 'openai')", name="name"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    position: Mapped[int | None]
    enabled: Mapped[bool | None]
    model: Mapped[str | None]
    url: Mapped[str | None]
    last_ok_at: Mapped[datetime | None]
    last_latency_ms: Mapped[int | None]
    last_error: Mapped[str | None]
    last_error_at: Mapped[datetime | None]
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())
