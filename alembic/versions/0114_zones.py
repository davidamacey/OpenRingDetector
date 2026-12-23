"""ignore and parking areas on a camera's picture

Revision ID: 0114
Revises: 0113
Create Date: 2026-12-23 12:00:00

"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision = "0114"
down_revision = "0113"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "zones",
        sa.Column("camera_id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("points", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("kind IN ('ignore', 'parking')", name=op.f("ck_zones_kind")),
        sa.ForeignKeyConstraint(
            ["camera_id"],
            ["cameras.id"],
            name=op.f("fk_zones_camera_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_zones")),
        sa.UniqueConstraint("uuid", name=op.f("uq_zones_uuid")),
    )
    # zones.of_camera, read before each clip is analysed.
    # zones.of_camera: WHERE camera_id = ? ORDER BY id.
    op.create_index(op.f("ix_zones_camera_id_id"), "zones", ["camera_id", "id"])
    # A constant default: PostgreSQL adds the column without rewriting the table.
    op.add_column(
        "detections",
        sa.Column("counts_for_visits", sa.Boolean(), server_default="true", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("detections", "counts_for_visits")
    op.drop_table("zones")
