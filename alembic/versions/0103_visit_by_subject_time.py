"""a subject's visits by time

Revision ID: 0103
Revises: 0102
Create Date: 2026-12-23 02:20:00

"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0103"
down_revision = "0102"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        op.f("ix_visits_subject_id_arrived_at"),
        "visits",
        ["subject_id", sa.text("arrived_at DESC")],
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_visits_subject_id_arrived_at"), table_name="visits")
