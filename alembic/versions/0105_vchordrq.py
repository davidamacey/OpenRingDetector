"""VectorChord: vchordrq indexes on the frame and crop embeddings in place of HNSW

Needs PostgreSQL with the vchord library preloaded (`shared_preload_libraries=vchord`,
docker/postgres).
Default vchordrq options (`lists = []`, one list), the documented choice under 100,000 rows:
https://vchord.pgsty.com/docs/vchord/usage/indexing/

Revision ID: 0105
Revises: 0104
Create Date: 2026-12-22 23:30:00

"""

from __future__ import annotations

from alembic import op

# revision identifiers, used by Alembic.
revision = "0105"
down_revision = "0104"
branch_labels = None
depends_on = None

TABLES = ("frames", "detections")


def upgrade() -> None:
    # A plain (not CONCURRENTLY) build: the `migrate` service runs before the worker and the API
    # start, and a home's few thousand rows index in seconds.
    op.execute("CREATE EXTENSION IF NOT EXISTS vchord CASCADE")
    for table in TABLES:
        op.drop_index(f"ix_{table}_embedding", table_name=table, postgresql_using="hnsw")
        op.create_index(
            op.f(f"ix_{table}_embedding_vchordrq"),
            table,
            ["embedding"],
            postgresql_using="vchordrq",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        )


def downgrade() -> None:
    for table in TABLES:
        op.drop_index(op.f(f"ix_{table}_embedding_vchordrq"), table_name=table)
        op.create_index(
            op.f(f"ix_{table}_embedding"),
            table,
            ["embedding"],
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        )
    op.execute("DROP EXTENSION IF EXISTS vchord")
