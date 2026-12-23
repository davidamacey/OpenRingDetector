"""the owner's choice of describing models, and the newest descriptions

Revision ID: 0109
Revises: 0108
Create Date: 2026-12-23 06:00:00

"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0109"
down_revision = "0108"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # One row per provider, made when the owner saves or the provider is first asked.
    op.create_table(
        "llm_providers",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("last_ok_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_latency_ms", sa.Integer(), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("last_error_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "name IN ('local', 'claude', 'openai')", name=op.f("ck_llm_providers_name")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_providers")),
        sa.UniqueConstraint("name", name=op.f("uq_llm_providers_name")),
    )
    # llm.recent: the newest described events.
    op.create_index(
        op.f("ix_events_described"),
        "events",
        ["id"],
        postgresql_where=sa.text("described_by IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_events_described"), table_name="events")
    op.drop_table("llm_providers")
