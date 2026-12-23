"""stays: when the house was empty, or had guests or the owner

Revision ID: 0111
Revises: 0110
Create Date: 2026-12-23 12:00:00

"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0111"
down_revision = "0110"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "stays",
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("ref", sa.Text(), server_default="", nullable=False),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ends_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expected_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("state IN ('empty', 'guests', 'owner')", name=op.f("ck_stays_state")),
        sa.CheckConstraint(
            "source IN ('manual', 'car', 'ical', 'none')", name=op.f("ck_stays_source")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_stays")),
        sa.UniqueConstraint("uuid", name=op.f("uq_stays_uuid")),
    )
    op.create_index(
        op.f("uq_stays_open"),
        "stays",
        ["ends_at"],
        unique=True,
        postgresql_where=sa.text("ends_at IS NULL"),
        postgresql_nulls_not_distinct=True,
    )
    op.create_index(
        op.f("ix_stays_starts_at_id"), "stays", [sa.text("starts_at DESC"), sa.text("id DESC")]
    )


def downgrade() -> None:
    op.drop_table("stays")
