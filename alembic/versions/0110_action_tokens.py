"""used alert buttons, snoozed watches and the buttons an alert carries

Revision ID: 0110
Revises: 0109
Create Date: 2026-12-23 12:00:00

"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision = "0110"
down_revision = "0109"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "action_tokens",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_action_tokens")),
        sa.UniqueConstraint("uuid", name=op.f("uq_action_tokens_uuid")),
    )
    op.create_index(op.f("ix_action_tokens_expires_at"), "action_tokens", ["expires_at"])
    op.add_column("watches", sa.Column("snoozed_until", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "notifications",
        sa.Column("buttons", postgresql.ARRAY(sa.Text()), server_default="{}", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("notifications", "buttons")
    op.drop_column("watches", "snoozed_until")
    op.drop_table("action_tokens")
