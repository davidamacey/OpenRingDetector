---
description: Where files are kept and for how long.
---

# Storage and retention

Files are in `ARCHIVE_DIR` (default `./archive`). The database is in a Docker volume. It is PostgreSQL 18 with pgvector and VectorChord, built from `docker/postgres` on the first start.

| Footage | Kept |
| --- | --- |
| Routine clips | `KEEP_ROUTINE_DAYS`, 14 days |
| Known visitors, wildlife, incidents, clips that set off an alert | `KEEP_IMPORTANT_DAYS`, 365 days |
| Clips you press **Keep** on | for good |
| The 3 best clips of each wild animal in each month | for good |
| The morning snow pictures | for good |

After that, the clip and most of its pictures are deleted. The record and its best picture stay. If clips take more than `ARCHIVE_MAX_GB` (100), the oldest routine clips go first. Important and kept clips are not removed for size.
