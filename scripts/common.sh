# shellcheck shell=bash
# Shared functions of the OpenRingDetector shell scripts. Source it; it only defines things.
#
# .env is never sourced: it is data, read and written one KEY=VALUE line at a time.

# Colours only when the terminal shows them.
if [[ -t 2 ]]; then
  C_RED=$'\033[0;31m' C_GREEN=$'\033[0;32m' C_BOLD=$'\033[1m' C_OFF=$'\033[0m'
else
  C_RED="" C_GREEN="" C_BOLD="" C_OFF=""
fi

# Messages go to stderr, so a function's stdout is only its result.
log_success() { printf '%s[OK]%s %s\n' "$C_GREEN" "$C_OFF" "$1" >&2; }
log_error() { printf '%s[ERROR]%s %s\n' "$C_RED" "$C_OFF" "$1" >&2; }
log_header() { printf '\n%s=== %s ===%s\n\n' "$C_BOLD" "$1" "$C_OFF" >&2; }

die() {
  log_error "$1"
  exit 1
}

require_docker() {
  command -v docker > /dev/null 2>&1 || die "docker is not installed: https://docs.docker.com/get-docker/"
  docker info > /dev/null 2>&1 || die "the Docker daemon is not reachable; start it and try again"
  docker compose version > /dev/null 2>&1 || die "the 'docker compose' plugin is not installed"
}
