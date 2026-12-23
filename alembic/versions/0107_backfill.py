"""what Ring's history said of each event, and the indexes of the backfill

Revision ID: 0107
Revises: 0106
Create Date: 2026-12-23 04:00:00

"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision = "0107"
down_revision = "0106"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # {"recording": status or null, "picture": link or null, "kind": ..., "read_at": ...};
    # null until a history read lists the event (a push does not say).
    op.add_column("events", sa.Column("ring_row", postgresql.JSONB(), nullable=True))
    # events.claim_next, the old clips that are downloaded, and events.fetched_ahead.
    op.create_index(
        op.f("ix_events_fetched"),
        "events",
        ["occurred_at", "id"],
        postgresql_where=sa.text("status = 'pending' AND clip_path IS NOT NULL"),
    )
    # events.backlog: the events stored since the backlog began.
    op.create_index(op.f("ix_events_created_at"), "events", ["created_at"])


def downgrade() -> None:
    op.drop_index(op.f("ix_events_created_at"), table_name="events")
    op.drop_index(op.f("ix_events_fetched"), table_name="events")
    op.drop_column("events", "ring_row")
