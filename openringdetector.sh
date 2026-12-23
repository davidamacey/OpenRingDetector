#!/usr/bin/env bash
# Everyday commands for OpenRingDetector. Run from anywhere: ./openringdetector.sh help
set -euo pipefail
start_dir="$PWD"
cd "$(dirname "$(readlink -f "$0")")"

setting() { # the value in .env without its quotes, or the default given
  local line
  line=$(grep -E "^$1=" .env 2> /dev/null | tail -1 || true)
  echo "${line#*=}" | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/" | grep . || echo "$2"
}

need_env() {
  [ -f .env ] || {
    echo "No .env yet. Run: ./openringdetector.sh setup" >&2
    exit 1
  }
}

confirm() { # WARNING: go on only when the answer is yes
  local answer=""
  echo "$1"
  read -r -p "Type yes to go on: " answer || true
  [ "$answer" = yes ] || {
    echo "Nothing changed." >&2
    exit 1
  }
}

# in_db COMMAND: run it in the database container. \$POSTGRES_USER and \$POSTGRES_DB are the container's.
in_db() { docker compose exec -T db sh -c "$1"; }

backup() {
  local file
  file="backups/openringdetector-$(date +%Y%m%d-%H%M%S).dump"
  umask 077 # the dump holds names, visits and, with face recognition, face vectors
  mkdir -p backups
  docker compose up -d --wait db
  in_db "pg_dump -Fc -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\"" > "$file.part" || {
    rm -f "$file.part"
    echo "Backup failed." >&2
    exit 1
  }
  mv "$file.part" "$file"
  echo "Database saved to $file."
  echo "Keep a copy of it together with .env and $(setting ARCHIVE_DIR ./archive)."
}

restore() {
  local file="${1:-}"
  [[ -z "$file" || "$file" == /* ]] || file="$start_dir/$file"
  [ -f "$file" ] || {
    echo "Usage: ./openringdetector.sh restore <backup.dump>" >&2
    exit 1
  }
  confirm "This replaces the database with $file."
  docker compose stop worker api
  docker compose up -d --wait db
  in_db 'pg_restore --list' < "$file" > /dev/null || {
    echo "$file cannot be read as a backup. The database was not changed." >&2
    exit 1
  }
  in_db "dropdb --force -U \"\$POSTGRES_USER\" \"\$POSTGRES_DB\" && createdb -U \"\$POSTGRES_USER\" \"\$POSTGRES_DB\""
  in_db "pg_restore --no-owner --exit-on-error -U \"\$POSTGRES_USER\" -d \"\$POSTGRES_DB\"" < "$file" || {
    echo "Restore failed. The worker and the API stay stopped." >&2
    exit 1
  }
  docker compose up -d
}

case "${1:-help}" in
  setup)
    [ -f .env ] || {
      cp .env.example .env && echo "Made .env from .env.example: fill it in, then run ./openringdetector.sh setup again."
      exit 0
    }
    mkdir -p "$(setting ARCHIVE_DIR ./archive)" "$(setting TOKENS_DIR ./tokens)" "$(setting MODELS_DIR ./models)"
    # As compose reads it: the shell's value, else the one in .env.
    MODELS_DIR="${MODELS_DIR:-$(setting MODELS_DIR ./models)}" bash scripts/download_models.sh
    docker compose build
    echo "Next: ./openringdetector.sh start, then sign in to Ring on the Setup page."
    ;;
  login)
    need_env
    mkdir -p "$(setting TOKENS_DIR ./tokens)"
    docker compose run --rm --no-deps worker auth
    ;;
  start)
    need_env
    docker compose up -d
    echo "Open http://localhost:$(setting WEB_PORT 9554)"
    ;;
  stop) docker compose stop ;;
  restart) need_env && docker compose up -d --force-recreate ;;
  update)
    need_env
    docker compose build && docker compose up -d
    ;;
  status) docker compose ps ;;
  logs)
    shift
    docker compose logs -f --tail 100 "${@:-worker}"
    ;;
  backup) need_env && backup ;;
  restore) need_env && restore "${2:-}" ;;
  uninstall)
    need_env
    confirm "This removes the containers, the images and the database. .env, the clips, the models and backups/ stay."
    docker compose down -v --rmi all
    ;;
  help | *)
    cat << 'EOT'
Usage: ./openringdetector.sh <command>

  setup           make .env, folders and models, build the images
  start           start everything and print the address
  login           sign in to Ring from the terminal (email, password, the code Ring sends)
  stop            stop everything
  restart         restart, to pick up changes to .env
  update          rebuild after new code, then restart
  status          show what runs
  logs            follow the worker's log (or: ./openringdetector.sh logs api)
  backup          save the database to backups/
  restore <file>  replace the database with a backup
  uninstall       remove the containers, images and database (asks first)
EOT
    ;;
esac
