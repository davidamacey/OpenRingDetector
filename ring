#!/usr/bin/env bash
# Everyday commands for OpenRingDetector. Run from anywhere: ./ring help
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

setting() { # the value in .env without its quotes, or the default given
  local line
  line=$(grep -E "^$1=" .env 2> /dev/null | tail -1 || true)
  echo "${line#*=}" | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/" | grep . || echo "$2"
}

need_env() {
  [ -f .env ] || {
    echo "No .env yet. Run: ./ring setup" >&2; exit 1
  }
}

case "${1:-help}" in
  setup)
    [ -f .env ] || {
      cp .env.example .env && echo "Made .env from .env.example: fill it in, then run ./ring setup again."; exit 0
    }
    mkdir -p "$(setting ARCHIVE_DIR ./archive)" "$(setting TOKENS_DIR ./tokens)" "$(setting MODELS_DIR ./models)"
    # As compose reads it: the shell's value, else the one in .env.
    MODELS_DIR="${MODELS_DIR:-$(setting MODELS_DIR ./models)}" bash scripts/download_models.sh
    docker compose build
    echo "Next: ./ring login, then ./ring start"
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
  help | *)
    cat << 'EOF'
Usage: ./ring <command>

  setup     make .env, folders and models, build the images
  login     sign in to Ring (email, password, the code Ring sends)
  start     start everything and print the address
  stop      stop everything
  restart   restart, to pick up changes to .env
  update    rebuild after new code, then restart
  status    show what runs
  logs      follow the worker's log (or: ./ring logs api)
EOF
    ;;
esac
