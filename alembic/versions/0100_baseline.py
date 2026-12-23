"""baseline

Revision ID: 0100
Revises:
Create Date: 2026-12-22 18:41:11.614218

"""

from __future__ import annotations

import pgvector.sqlalchemy
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision = "0100"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "cameras",
        sa.Column("ring_id", sa.BigInteger(), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), server_default="", nullable=False),
        sa.Column("battery", sa.Integer(), nullable=True),
        sa.Column("snapshot_path", sa.Text(), nullable=True),
        sa.Column("snapshot_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("snapshot_requested_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("snapshot_error", sa.Text(), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_cameras")),
        sa.UniqueConstraint("ring_id", name=op.f("uq_cameras_ring_id")),
        sa.UniqueConstraint("uuid", name=op.f("uq_cameras_uuid")),
    )
    op.create_table(
        "subjects",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), server_default="", nullable=False),
        sa.Column("plate", sa.Text(), server_default="", nullable=False),
        sa.Column("notify_arrival", sa.Boolean(), server_default="true", nullable=False),
        sa.Column("notify_departure", sa.Boolean(), server_default="true", nullable=False),
        sa.Column("pay_on_departure", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("pay_amount", sa.Numeric(precision=10, scale=2), nullable=True),
        sa.Column("pay_url", sa.Text(), server_default="", nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_subjects")),
        sa.UniqueConstraint("name", name=op.f("uq_subjects_name")),
        sa.UniqueConstraint("uuid", name=op.f("uq_subjects_uuid")),
    )
    op.create_table(
        "watches",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("label", sa.Text(), server_default="", nullable=False),
        sa.Column("prompt", sa.Text(), server_default="", nullable=False),
        sa.Column("contrast", sa.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("threshold", sa.Double(), server_default="0.5", nullable=False),
        sa.Column("priority", sa.Text(), server_default="default", nullable=False),
        sa.Column("channels", sa.ARRAY(sa.Text()), server_default="{ntfy,email}", nullable=False),
        sa.Column("cooldown_minutes", sa.Integer(), server_default="30", nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default="true", nullable=False),
        sa.Column("scene_on", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("last_fired_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_watches")),
        sa.UniqueConstraint("name", name=op.f("uq_watches_name")),
        sa.UniqueConstraint("uuid", name=op.f("uq_watches_uuid")),
    )
    op.create_table(
        "worker_state",
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("value", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("key", name=op.f("pk_worker_state")),
    )
    op.create_table(
        "events",
        sa.Column("camera_id", sa.BigInteger(), nullable=False),
        sa.Column("ring_event_id", sa.BigInteger(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column(
            "next_try_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("clip_path", sa.Text(), nullable=True),
        sa.Column("clip_bytes", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column("duration_s", sa.Double(), nullable=True),
        sa.Column("poster_frame_id", sa.BigInteger(), nullable=True),
        sa.Column("category", sa.Text(), server_default="quiet", nullable=False),
        sa.Column(
            "labels", postgresql.JSONB(astext_type=sa.Text()), server_default="{}", nullable=False
        ),
        sa.Column("starred", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("important", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("alerts", sa.ARRAY(sa.Text()), server_default="{}", nullable=False),
        sa.Column("ring_description", sa.Text(), nullable=True),
        sa.Column("describe_status", sa.Text(), server_default="none", nullable=False),
        sa.Column("summary", sa.Text(), nullable=True),
        sa.Column("incident", sa.Text(), nullable=True),
        sa.Column("described_by", sa.Text(), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], name=op.f("fk_events_camera_id")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_events")),
        sa.UniqueConstraint(
            "camera_id", "ring_event_id", name=op.f("uq_events_camera_id_ring_event_id")
        ),
        sa.UniqueConstraint("uuid", name=op.f("uq_events_uuid")),
    )
    op.create_index(
        op.f("ix_events_category_occurred_at_id"),
        "events",
        ["category", sa.literal_column("occurred_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_index(
        op.f("ix_events_describe_queue"),
        "events",
        ["id"],
        unique=False,
        postgresql_where=sa.text("describe_status = 'pending'"),
    )
    op.create_index(
        op.f("ix_events_footage"),
        "events",
        ["occurred_at"],
        unique=False,
        postgresql_where=sa.text("clip_path IS NOT NULL"),
    )
    op.create_index(
        op.f("ix_events_queue"),
        "events",
        ["occurred_at", "id"],
        unique=False,
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_index(
        op.f("ix_events_notable"),
        "events",
        [sa.literal_column("occurred_at DESC"), sa.literal_column("id DESC")],
        unique=False,
        postgresql_where=sa.text("important"),
    )
    op.create_index(
        op.f("ix_events_occurred_at_id"),
        "events",
        [sa.literal_column("occurred_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_table(
        "subject_examples",
        sa.Column("subject_id", sa.BigInteger(), nullable=False),
        sa.Column("detection_uuid", sa.Uuid(), nullable=True),
        sa.Column("positive", sa.Boolean(), nullable=False),
        sa.Column("automatic", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.vector.VECTOR(dim=512), nullable=False),
        sa.Column("color", pgvector.sqlalchemy.vector.VECTOR(dim=48), nullable=True),
        sa.Column("crop_path", sa.Text(), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["subject_id"],
            ["subjects.id"],
            name=op.f("fk_subject_examples_subject_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_subject_examples")),
        sa.UniqueConstraint(
            "subject_id",
            "detection_uuid",
            name=op.f("uq_subject_examples_subject_id_detection_uuid"),
        ),
        sa.UniqueConstraint("uuid", name=op.f("uq_subject_examples_uuid")),
    )
    op.create_table(
        "frames",
        sa.Column("event_id", sa.BigInteger(), nullable=False),
        sa.Column("t_s", sa.Double(), nullable=False),
        sa.Column("path", sa.Text(), nullable=True),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.vector.VECTOR(dim=512), nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["event_id"], ["events.id"], name=op.f("fk_frames_event_id"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_frames")),
        sa.UniqueConstraint("uuid", name=op.f("uq_frames_uuid")),
    )
    op.create_index(
        op.f("ix_frames_embedding"),
        "frames",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(op.f("ix_frames_event_id"), "frames", ["event_id"], unique=False)
    op.create_table(
        "notifications",
        sa.Column("channel", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("priority", sa.Text(), server_default="default", nullable=False),
        sa.Column("tags", sa.Text(), server_default="", nullable=False),
        sa.Column("link", sa.Text(), server_default="", nullable=False),
        sa.Column("action_label", sa.Text(), server_default="", nullable=False),
        sa.Column("action_url", sa.Text(), server_default="", nullable=False),
        sa.Column("event_id", sa.BigInteger(), nullable=True),
        sa.Column("dedupe_key", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column(
            "next_try_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["event_id"], ["events.id"], name=op.f("fk_notifications_event_id"), ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_notifications")),
        sa.UniqueConstraint("dedupe_key", name=op.f("uq_notifications_dedupe_key")),
        sa.UniqueConstraint("uuid", name=op.f("uq_notifications_uuid")),
    )
    op.create_index(
        op.f("ix_notifications_queue"),
        "notifications",
        ["next_try_at"],
        unique=False,
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.create_table(
        "visits",
        sa.Column("subject_id", sa.BigInteger(), nullable=False),
        sa.Column("camera_id", sa.BigInteger(), nullable=False),
        sa.Column("arrived_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("departed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("departure_reason", sa.Text(), nullable=True),
        sa.Column("parked", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("misses", sa.Integer(), server_default="0", nullable=False),
        sa.Column("arrival_event_id", sa.BigInteger(), nullable=True),
        sa.Column("departure_event_id", sa.BigInteger(), nullable=True),
        sa.Column("payment_due", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("amount", sa.Numeric(precision=10, scale=2), nullable=True),
        sa.Column("paid_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reminded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["arrival_event_id"],
            ["events.id"],
            name=op.f("fk_visits_arrival_event_id"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(["camera_id"], ["cameras.id"], name=op.f("fk_visits_camera_id")),
        sa.ForeignKeyConstraint(
            ["departure_event_id"],
            ["events.id"],
            name=op.f("fk_visits_departure_event_id"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["subject_id"], ["subjects.id"], name=op.f("fk_visits_subject_id"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_visits")),
        sa.UniqueConstraint("uuid", name=op.f("uq_visits_uuid")),
    )
    op.create_index(
        op.f("ix_visits_arrived_at_id"),
        "visits",
        [sa.literal_column("arrived_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_index(
        op.f("ix_visits_subject_id_departed_at"),
        "visits",
        ["subject_id", "departed_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_visits_unpaid"),
        "visits",
        ["departed_at"],
        unique=False,
        postgresql_where=sa.text("payment_due AND paid_at IS NULL"),
    )
    op.create_index(
        op.f("uq_visits_open_subject"),
        "visits",
        ["subject_id"],
        unique=True,
        postgresql_where=sa.text("departed_at IS NULL"),
    )
    op.create_table(
        "detections",
        sa.Column("event_id", sa.BigInteger(), nullable=False),
        sa.Column("frame_id", sa.BigInteger(), nullable=False),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("score", sa.Double(), nullable=False),
        sa.Column("x", sa.Double(), nullable=False),
        sa.Column("y", sa.Double(), nullable=False),
        sa.Column("w", sa.Double(), nullable=False),
        sa.Column("h", sa.Double(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.vector.VECTOR(dim=512), nullable=True),
        sa.Column("color", pgvector.sqlalchemy.vector.VECTOR(dim=48), nullable=True),
        sa.Column("face", pgvector.sqlalchemy.vector.VECTOR(dim=512), nullable=True),
        sa.Column("plate", sa.Text(), nullable=True),
        sa.Column("subject_id", sa.BigInteger(), nullable=True),
        sa.Column("subject_score", sa.Double(), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["event_id"], ["events.id"], name=op.f("fk_detections_event_id"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["frame_id"], ["frames.id"], name=op.f("fk_detections_frame_id"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["subject_id"],
            ["subjects.id"],
            name=op.f("fk_detections_subject_id"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_detections")),
        sa.UniqueConstraint("uuid", name=op.f("uq_detections_uuid")),
    )
    op.create_index(
        op.f("ix_detections_embedding"),
        "detections",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(op.f("ix_detections_event_id"), "detections", ["event_id"], unique=False)
    op.create_index(op.f("ix_detections_frame_id"), "detections", ["frame_id"], unique=False)
    op.create_index(
        op.f("ix_detections_subject_id_event_id"),
        "detections",
        ["subject_id", "event_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_detections_subject_id_event_id", table_name="detections")
    op.drop_index(op.f("ix_detections_frame_id"), table_name="detections")
    op.drop_index(op.f("ix_detections_event_id"), table_name="detections")
    op.drop_index(
        "ix_detections_embedding",
        table_name="detections",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.drop_table("detections")
    op.drop_index(
        "uq_visits_open_subject",
        table_name="visits",
        postgresql_where=sa.text("departed_at IS NULL"),
    )
    op.drop_index(
        "ix_visits_unpaid",
        table_name="visits",
        postgresql_where=sa.text("payment_due AND paid_at IS NULL"),
    )
    op.drop_index("ix_visits_subject_id_departed_at", table_name="visits")
    op.drop_index("ix_visits_arrived_at_id", table_name="visits")
    op.drop_table("visits")
    op.drop_index(
        "ix_notifications_queue",
        table_name="notifications",
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.drop_table("notifications")
    op.drop_index(op.f("ix_frames_event_id"), table_name="frames")
    op.drop_index(
        "ix_frames_embedding",
        table_name="frames",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.drop_table("frames")
    op.drop_table("subject_examples")
    op.drop_index("ix_events_occurred_at_id", table_name="events")
    op.drop_index("ix_events_notable", table_name="events", postgresql_where=sa.text("important"))
    op.drop_index(
        "ix_events_queue", table_name="events", postgresql_where=sa.text("status = 'pending'")
    )
    op.drop_index(
        "ix_events_footage", table_name="events", postgresql_where=sa.text("clip_path IS NOT NULL")
    )
    op.drop_index(
        "ix_events_describe_queue",
        table_name="events",
        postgresql_where=sa.text("describe_status = 'pending'"),
    )
    op.drop_index("ix_events_category_occurred_at_id", table_name="events")
    op.drop_table("events")
    op.drop_table("worker_state")
    op.drop_table("watches")
    op.drop_table("subjects")
    op.drop_table("cameras")
