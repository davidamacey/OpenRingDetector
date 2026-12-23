#!/bin/bash
# Move a running OpenRingDetector database from PostgreSQL 17 (pgvector/pgvector:0.8.2-pg17) to the
# project's PostgreSQL 18 image with VectorChord (docker/postgres). Logical copy: pg_dump from the old
# server, pg_restore into the new one, `alembic upgrade head`, then every table's row count compared.
#
# Nothing old is deleted. The PostgreSQL 17 files stay in the volume `ring_data` (pgdata/), next to the
# new 18/docker/, and the dump stays in the backup folder. To go back: check out the previous release
# and `docker compose up -d`; the old server starts from pgdata/ as it was.
#
# Live use, from the checkout of the new release with the old stack still running:
#   scripts/upgrade_db_pg18.sh
#     1. stops the worker and the API, so nothing writes during the copy;
#     2. counts rows and dumps the old database (container of the compose service `db`);
#     3. builds the new image and recreates `db` with it (`docker compose up -d --wait db`);
#     4. restores, migrates (`docker compose run --rm migrate`) and compares the counts;
#     5. starts the rest of the stack.
#
# Rehearsal on copies, with both servers already running:
#   scripts/upgrade_db_pg18.sh --old CONTAINER --new CONTAINER --migrate "COMMAND"
#   The switch (steps 1, 3 and 5) is skipped.
#
# Options: --backup-dir DIR (default ./backups), --user NAME and --db NAME (default from .env, else
# postgres and ring). Exit: 0 copied and counts equal, 1 a step or the comparison failed, 2 bad usage.
set -euo pipefail

old=""
new=""
migrate_cmd="docker compose run --rm migrate"
backup_dir="./backups"
user=""
db=""
rehearsal=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --old)
      old="$2"
      rehearsal=1; shift 2
      ;;
    --new)
      new="$2"; shift 2
      ;;
    --migrate)
      migrate_cmd="$2"; shift 2
      ;;
    --backup-dir)
      backup_dir="$2"; shift 2
      ;;
    --user)
      user="$2"; shift 2
      ;;
    --db)
      db="$2"; shift 2
      ;;
    *)
      echo "upgrade_db_pg18: unknown option $1" >&2; exit 2
      ;;
  esac
done
if [[ $rehearsal -eq 1 && -z "$new" ]]; then
  echo "upgrade_db_pg18: --old needs --new" >&2; exit 2
fi

env_value() { # NAME DEFAULT: a plain NAME=value line of .env, else the default
  local found=""
  [[ -f .env ]] && found=$(sed -n "s/^$1=//p" .env | tail -n 1)
  echo "${found:-$2}"
}
user=${user:-$(env_value DB_USER postgres)}
db=${db:-$(env_value DB_NAME ring)}

say() { echo "upgrade_db_pg18: $*" >&2; }
sql() { # CONTAINER SQL: one value per line, no headers
  docker exec "$1" psql -X -v ON_ERROR_STOP=1 -U "$user" -d "$db" -Atq -c "$2"
}
counts() { # CONTAINER: "schema.table count" for every table outside the system schemas, sorted
  docker exec -i "$1" psql -X -v ON_ERROR_STOP=1 -U "$user" -d "$db" -Atq -F ' ' << 'SQL' | sort
SELECT format('SELECT %L, count(*) FROM %I.%I', schemaname || '.' || tablename, schemaname, tablename)
FROM pg_tables
WHERE schemaname NOT IN ('pg_catalog', 'information_schema') AND tablename <> 'alembic_version'
\gexec
SQL
}
major() { sql "$1" "SHOW server_version_num" | cut -c1-2; }

if [[ $rehearsal -eq 0 ]]; then
  old=$(docker compose ps -q db)
  [[ -n "$old" ]] || {
    say "the compose service db is not running"; exit 1
  }
fi
[[ "$(major "$old")" == "17" ]] || {
  say "$old is not PostgreSQL 17; nothing to upgrade"; exit 1
}

mkdir -p "$backup_dir"
stamp=$(date +%Y%m%d-%H%M%S)
dump="$backup_dir/ring-pg17-$stamp.dump"
before="$backup_dir/ring-pg17-$stamp.counts"

if [[ $rehearsal -eq 0 ]]; then
  say "stopping the worker and the API"
  docker compose stop worker api
fi
say "counting rows and dumping $db from $old"
counts "$old" > "$before"
docker exec "$old" pg_dump -U "$user" -d "$db" -Fc > "$dump"
docker exec -i "$old" pg_restore --list > /dev/null < "$dump" # the dump is readable
say "dump: $dump ($(du -h "$dump" | cut -f1)), $(wc -l < "$before") tables"

if [[ $rehearsal -eq 0 ]]; then
  say "starting PostgreSQL 18 on the same volume (the 17 files stay in pgdata/)"
  docker compose build db
  docker compose up -d --wait --wait-timeout 180 db
  new=$(docker compose ps -q db)
fi
[[ "$(major "$new")" == "18" ]] || {
  say "$new is not PostgreSQL 18"; exit 1
}
tables=$(sql "$new" "SELECT count(*) FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema')")
[[ "$tables" == "0" ]] || {
  say "$new already has $tables tables; restore only into an empty database"; exit 1
}

say "restoring into $new"
docker exec -i "$new" pg_restore -U "$user" -d "$db" --no-owner --exit-on-error < "$dump"
say "migrating: $migrate_cmd"
bash -c "$migrate_cmd"

after="$backup_dir/ring-pg18-$stamp.counts"
counts "$new" > "$after"
# Tables a later revision adds are new; every table of the old database must have the same count.
if [[ -n "$(comm -23 "$before" "$after")" ]]; then
  say "row counts differ (old $before, new $after):"
  comm -23 "$before" "$after" >&2
  exit 1
fi
say "row counts equal in all $(wc -l < "$before") tables"

index=$(sql "$new" "SELECT string_agg(indexname, ',' ORDER BY indexname) FROM pg_indexes
  WHERE indexdef LIKE '%USING vchordrq%'")
say "vchordrq indexes: ${index:-none}"
[[ -n "$index" ]] || {
  say "no vchordrq index after the migration"; exit 1
}
sql "$new" "SELECT count(*) FROM (SELECT id FROM frames ORDER BY embedding <=>
  (SELECT embedding FROM frames LIMIT 1) LIMIT 5) nearest" > /dev/null
say "a nearest-picture query runs"

if [[ $rehearsal -eq 0 ]]; then
  say "starting the stack"
  docker compose up -d
fi
say "done. Kept: $dump and the PostgreSQL 17 files in the volume ring_data (pgdata/)"
