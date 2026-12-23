#!/usr/bin/env bash
# Everyday commands for OpenRingDetector. Run from anywhere: ./openringdetector.sh help
set -euo pipefail
start_dir="$PWD"
cd "$(dirname "$(readlink -f "$0")")"
# shellcheck source=scripts/common.sh
source scripts/common.sh

setting() { # NAME DEFAULT: the value in .env, or the default given
  local value
  value="$(get_env_value "$1")"
  echo "${value:-$2}"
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
  local dir
  dir="$(setting BACKUP_DIR ./backups)"
  file="$dir/openringdetector-$(date +%Y%m%d-%H%M%S).dump"
  umask 077 # the dump holds names, visits and, with face recognition, face vectors
  mkdir -p "$dir"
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
      new_env "$(cat VERSION 2> /dev/null || true)"
      echo "Made .env with a random database password, sign-in token and ntfy topic."
      echo "Check it, then run ./openringdetector.sh setup again."
      exit 0
    }
    [[ "${2:-}" == "" || "${2:-}" == --no-models ]] || die "unknown option for setup: $2"
    fill_secrets
    mkdir -p "$(setting ARCHIVE_DIR ./archive)" "$(setting TOKENS_DIR ./tokens)" "$(setting MODELS_DIR ./models)"
    [[ -z "$(setting DB_DATA_DIR '')" ]] || mkdir -p "$(setting DB_DATA_DIR '')"
    # As compose reads it: the shell's value, else the one in .env.
    [[ "${2:-}" == --no-models ]] \
      || MODELS_DIR="${MODELS_DIR:-$(setting MODELS_DIR ./models)}" bash scripts/download_models.sh
    if uses_published_images; then
      pull_missing_images
    else
      docker compose build
    fi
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
    if uses_published_images; then
      # IMAGE_TAG names one release, the one of these compose files: this fetches its images again.
      log_info "Images of release ${IMAGE_TAG:-$(get_env_value IMAGE_TAG)} (IMAGE_TAG in .env)."
      log_info "To move to a newer release, run the installer of the newer release first (README.md, Update)."
      docker compose pull
    else
      # Built from this checkout: pulling the published images would replace the build.
      docker compose build --pull
    fi
    docker compose up -d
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

  setup           make .env, folders and models, pull the images (or build them)
  start           start everything and print the address
  login           sign in to Ring from the terminal (email, password, the code Ring sends)
  stop            stop everything
  restart         restart, to pick up changes to .env
  update          pull the images of IMAGE_TAG (a --build install is rebuilt), then restart
  status          show what runs
  logs            follow the worker's log (or: ./openringdetector.sh logs api)
  backup          save the database to backups/
  restore <file>  replace the database with a backup
  uninstall       remove the containers, images and database (asks first)
EOT
    ;;
esac
