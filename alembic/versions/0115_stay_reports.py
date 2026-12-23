"""the end-of-stay report: a summary of a stay

Revision ID: 0115
Revises: 0114
Create Date: 2026-12-23 14:00:00

"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0115"
down_revision = "0114"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("summaries", sa.Column("stay_id", sa.BigInteger(), nullable=True))
    op.add_column("summaries", sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True))
    op.create_foreign_key(
        op.f("fk_summaries_stay_id"),
        "summaries",
        "stays",
        ["stay_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_unique_constraint(op.f("uq_summaries_stay_id"), "summaries", ["stay_id"])
    op.drop_constraint(op.f("ck_summaries_day_or_visit"), "summaries", type_="check")
    op.create_check_constraint(
        op.f("ck_summaries_one_subject"), "summaries", "num_nonnulls(day, visit_id, stay_id) = 1"
    )
    # summaries.stay_reports and summaries.stay_ends: the reports, the last ended first.
    op.create_index(
        op.f("ix_summaries_stays"),
        "summaries",
        [sa.text("ends_at DESC"), sa.text("id DESC")],
        postgresql_where=sa.text("stay_id IS NOT NULL"),
    )
    # summaries.unsent_stays, read at each upkeep.
    op.create_index(
        op.f("ix_summaries_unsent"),
        "summaries",
        ["ends_at", "id"],
        postgresql_where=sa.text("stay_id IS NOT NULL AND sent_at IS NULL"),
    )


def downgrade() -> None:
    op.execute("DELETE FROM summaries WHERE stay_id IS NOT NULL")
    op.drop_index(op.f("ix_summaries_unsent"), table_name="summaries")
    op.drop_index(op.f("ix_summaries_stays"), table_name="summaries")
    op.drop_constraint(op.f("ck_summaries_one_subject"), "summaries", type_="check")
    op.create_check_constraint(
        op.f("ck_summaries_day_or_visit"), "summaries", "num_nonnulls(day, visit_id) = 1"
    )
    op.drop_constraint(op.f("uq_summaries_stay_id"), "summaries", type_="unique")
    op.drop_constraint(op.f("fk_summaries_stay_id"), "summaries", type_="foreignkey")
    op.drop_column("summaries", "sent_at")
    op.drop_column("summaries", "stay_id")
