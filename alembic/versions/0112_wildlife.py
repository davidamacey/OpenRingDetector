"""the wildlife log's index and the morning snow pictures

Revision ID: 0112
Revises: 0111
Create Date: 2026-12-23 12:00:00

"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0112"
down_revision = "0111"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "snow_pictures",
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("taken_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("camera_id", sa.BigInteger(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("uuid", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["camera_id"], ["cameras.id"], name=op.f("fk_snow_pictures_camera_id")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_snow_pictures")),
        # snow.pictures, newest first, and one picture a day.
        sa.UniqueConstraint("day", name=op.f("uq_snow_pictures_day")),
        sa.UniqueConstraint("uuid", name=op.f("uq_snow_pictures_uuid")),
    )
    # wildlife.best and wildlife.newest_before: the events with a wild animal, by time.
    op.create_index(
        op.f("ix_events_wildlife"),
        "events",
        [sa.text("occurred_at DESC"), sa.text("id DESC")],
        postgresql_where=sa.text(
            "labels ?| ARRAY['bear', 'bobcat', 'coyote', 'deer', 'fox', 'raccoon', 'skunk',"
            " 'turkey']"
        ),
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_events_wildlife"), table_name="events")
    op.drop_table("snow_pictures")
