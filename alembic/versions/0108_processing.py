"""how each clip was processed: the time of each stage and the thresholds then

Revision ID: 0108
Revises: 0107
Create Date: 2026-12-23 08:00:00

"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision = "0108"
down_revision = "0107"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # {"stages_ms": {...}, "plates_tried": n, "thresholds": {...}}; read only with its event,
    # so no index. Null for clips analysed before this revision.
    op.add_column("events", sa.Column("processing", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("events", "processing")
