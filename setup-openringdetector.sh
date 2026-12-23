#!/usr/bin/env bash
# Installs OpenRingDetector and starts it. The images are built on this machine from the source.
#
#   curl -fsSL https://raw.githubusercontent.com/davidamacey/OpenRingDetector/main/setup-openringdetector.sh | bash
#
# or, in a clone: ./setup-openringdetector.sh
# Safe to run again: an .env that is there is left as it is.
#
# OPENRINGDETECTOR_DIR  where to clone to (default: ./openringdetector)
# OPENRINGDETECTOR_REF  the branch or tag to clone (default: main)
set -euo pipefail

SCRIPT="${BASH_SOURCE[0]:-}" # empty when bash reads this from a pipe

say() { echo "setup: $*"; }
fail() {
  echo "setup: $*" >&2
  exit 1
}
secret() { head -c "$1" /dev/urandom | od -An -tx1 | tr -d ' \n'; }

put() { # NAME VALUE: set it in .env
  if grep -q "^$1=" .env; then
    sed -i "s|^$1=.*|$1=$2|" .env
  else
    printf '%s=%s\n' "$1" "$2" >> .env
  fi
}

new_env() {
  local zone
  (umask 077 && cp .env.example .env)
  put DB_PASSWORD "$(secret 24)"
  put API_TOKEN "$(secret 24)"
  put NTFY_TOPIC "$(secret 16)"
  zone=$(timedatectl show --property=Timezone --value 2> /dev/null || true)
  [[ -z "$zone" ]] || put TIMEZONE "$zone"
  if [[ "$(id -u)" != 1000 ]]; then
    put APP_UID "$(id -u)"
    put APP_GID "$(id -g)"
  fi
  say "made .env with a random database password, sign-in token and ntfy topic"
}

# The whole script is one function call at the end, so a download cut short runs nothing.
main() {
  local tool dir
  for tool in docker curl sha256sum; do
    command -v "$tool" > /dev/null || fail "$tool is not installed"
  done
  docker compose version > /dev/null || fail "Docker Compose v2 is not installed"
  docker info > /dev/null || fail "Docker cannot be reached: is it running, and may this user use it?"

  if [[ -f "$SCRIPT" && -f "$(dirname "$SCRIPT")/openringdetector.sh" ]]; then
    cd "$(dirname "$SCRIPT")"
  else
    dir="${OPENRINGDETECTOR_DIR:-openringdetector}"
    if [[ ! -f "$dir/openringdetector.sh" ]]; then
      command -v git > /dev/null || fail "git is not installed"
      git clone --branch "${OPENRINGDETECTOR_REF:-main}" \
        https://github.com/davidamacey/OpenRingDetector.git "$dir"
    fi
    cd "$dir"
  fi

  [[ -f .env ]] || new_env
  ./openringdetector.sh setup
  docker compose up -d --wait --wait-timeout 180 api web \
    || fail "the app did not become healthy: see ./openringdetector.sh logs api"
  ./openringdetector.sh start
  say "sign in with the API_TOKEN line of $PWD/.env, then connect Ring on the Setup page"
  say "to reach it from a phone, see the remote access guide in the docs"
}

main < /dev/null
