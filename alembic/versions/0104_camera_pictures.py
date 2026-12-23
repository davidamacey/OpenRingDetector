"""index for the newest picture of each camera

Revision ID: 0104
Revises: 0103
Create Date: 2026-12-23 12:00:00

"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0104"
down_revision = "0103"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # events.latest_pictures. Built in the upgrade's transaction: the app is not serving then.
    op.create_index(
        op.f("ix_events_camera_pictured"),
        "events",
        ["camera_id", sa.text("occurred_at DESC"), sa.text("id DESC")],
        postgresql_where=sa.text("poster_frame_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_events_camera_pictured", table_name="events")
