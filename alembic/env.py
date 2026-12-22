from __future__ import annotations

from alembic import context
from ring_detector.db.models import Base
from ring_detector.db.session import get_engine

with get_engine().connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()
