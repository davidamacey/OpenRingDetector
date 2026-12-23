"""summaries of days and visits, full-text search, updated notifications

Revision ID: 0101
Revises: 0100
Create Date: 2026-12-22 23:00:00

"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision = "0101"
down_revision = "0100"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "summaries",
        sa.Column("day", sa.Date(), nullable=True),
        sa.Column("visit_id", sa.BigInteger(), nullable=True),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("facts", sa.Text(), server_default="", nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column("written_by", sa.Text(), nullable=True),
        sa.Column("written_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "num_nonnulls(day, visit_id) = 1", name=op.f("ck_summaries_day_or_visit")
        ),
        sa.ForeignKeyConstraint(
            ["visit_id"], ["visits.id"], name=op.f("fk_summaries_visit_id"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_summaries")),
        sa.UniqueConstraint("day", name=op.f("uq_summaries_day")),
        sa.UniqueConstraint("uuid", name=op.f("uq_summaries_uuid")),
        sa.UniqueConstraint("visit_id", name=op.f("uq_summaries_visit_id")),
    )
    # summaries.reopen: the rows that cover a moment.
    op.create_index(op.f("ix_summaries_ends_at"), "summaries", ["ends_at"])
    # summaries.pending and next_to_write.
    op.create_index(
        op.f("ix_summaries_queue"),
        "summaries",
        ["ends_at"],
        postgresql_where=sa.text("status = 'pending'"),
    )
    op.add_column(
        "events",
        sa.Column(
            "words",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('english', coalesce(summary, '') || ' ' || "
                "coalesce(ring_description, ''))",
                persisted=True,
            ),
            nullable=True,
        ),
    )
    # events.search. Built in the upgrade's transaction: the app is not serving while it runs.
    op.create_index(op.f("ix_events_words"), "events", ["words"], postgresql_using="gin")
    op.add_column("notifications", sa.Column("replaces", sa.Uuid(), nullable=True))


def downgrade() -> None:
    op.drop_column("notifications", "replaces")
    op.drop_index("ix_events_words", table_name="events")
    op.drop_column("events", "words")
    op.drop_table("summaries")
