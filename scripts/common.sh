# shellcheck shell=bash
# Shared functions of the OpenRingDetector shell scripts. Source it; it only defines things.
#
# .env is never sourced: it is data, read and written one KEY=VALUE line at a time.

# Colours only when the terminal shows them.
if [[ -t 2 ]]; then
  C_RED=$'\033[0;31m' C_GREEN=$'\033[0;32m' C_BLUE=$'\033[0;34m' C_BOLD=$'\033[1m' C_OFF=$'\033[0m'
else
  C_RED="" C_GREEN="" C_BLUE="" C_BOLD="" C_OFF=""
fi

# Messages go to stderr, so a function's stdout is only its result.
log_info() { printf '%s[INFO]%s %s\n' "$C_BLUE" "$C_OFF" "$1" >&2; }
log_success() { printf '%s[OK]%s %s\n' "$C_GREEN" "$C_OFF" "$1" >&2; }
log_error() { printf '%s[ERROR]%s %s\n' "$C_RED" "$C_OFF" "$1" >&2; }
log_header() { printf '\n%s=== %s ===%s\n\n' "$C_BOLD" "$1" "$C_OFF" >&2; }

die() {
  log_error "$1"
  exit 1
}

# generate_password [BYTES]: hex, so it is safe in .env, URLs and shell words.
generate_password() {
  head -c "${1:-24}" /dev/urandom | od -An -tx1 | tr -d ' \n'
  printf '\n'
}

# get_env_value KEY [FILE]: the value of the last KEY line, read the way Compose reads .env
# (https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/#env-file-syntax):
# `=` or `:`, spaces around the value dropped; single quotes literal with \' escaped; double quotes with
# \n \r \t and \\ escapes; a comment after the closing quote, or after a space on an unquoted value, dropped.
# Not done: ${VAR} interpolation and values over several lines.
get_env_value() {
  local key="$1" file="${2:-.env}"
  [[ -f "$file" ]] || return 0
  # The single quote comes in as `sq`: not every awk reads \x27.
  KEY="$key" awk -v sq="'" '
    function quoted(s, q,    out, i, c, n) {
      out = ""
      for (i = 2; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (c == q) return out
        if (c == "\\" && i < length(s)) {
          n = substr(s, i + 1, 1)
          if (q == sq) {
            if (n == q) { out = out q; i++; continue }
          } else if (n == "n") { out = out "\n"; i++; continue }
          else if (n == "r") { out = out "\r"; i++; continue }
          else if (n == "t") { out = out "\t"; i++; continue }
          else if (n != "$") { out = out n; i++; continue }
        }
        out = out c
      }
      return out
    }
    {
      line = $0
      sub(/^[ \t]+/, "", line)
      k = ENVIRON["KEY"]
      if (substr(line, 1, length(k)) != k) next
      rest = substr(line, length(k) + 1)
      if (rest !~ /^[ \t]*[=:]/) next
      sub(/^[ \t]*[=:]/, "", rest)
      first = rest
      sub(/^[ \t]+/, "", first)
      first = substr(first, 1, 1)
      if (first == "\"" || first == sq) {
        sub(/^[ \t]+/, "", rest)
        value = quoted(rest, first)
      } else {
        if (match(rest, /[ \t]#/)) rest = substr(rest, 1, RSTART - 1)
        gsub(/^[ \t]+|[ \t]+$/, "", rest)
        value = rest
      }
    }
    END { print value }
  ' "$file"
}

# set_env_value KEY VALUE [FILE]: replace the KEY= line or append one. The value is written literally.
set_env_value() {
  local key="$1" value="$2" file="${3:-.env}" tmp
  [[ "$value" != *$'\n'* ]] || die "$key: a value cannot span lines"
  touch "$file"
  tmp="$(mktemp "${file}.XXXXXX")"
  # ENVIRON, not -v: awk -v would interpret backslashes in the value.
  KEY="$key" VALUE="$value" awk -F= '
    $1 == ENVIRON["KEY"] { if (!done) print ENVIRON["KEY"] "=" ENVIRON["VALUE"]; done = 1; next }
    { print }
    END { if (!done) print ENVIRON["KEY"] "=" ENVIRON["VALUE"] }
  ' "$file" > "$tmp"
  chmod 600 "$tmp"
  mv "$tmp" "$file"
}

# No password or token has a default: each empty one gets a random value, one that is there is kept.
fill_secrets() {
  local key
  for key in DB_PASSWORD API_TOKEN; do
    [[ -z "$(get_env_value "$key")" ]] || continue
    set_env_value "$key" "$(generate_password 24)"
    log_success "Generated $key (in $PWD/.env)"
  done
}

# new_env [VERSION]: .env from .env.example with this machine's values and a release of the images.
new_env() {
  local zone
  (umask 077 && cp .env.example .env)
  fill_secrets
  set_env_value NTFY_TOPIC "$(generate_password 16)"
  zone=$(timedatectl show --property=Timezone --value 2> /dev/null || true)
  [[ -z "$zone" ]] || set_env_value TIMEZONE "$zone"
  if [[ "$(id -u)" != 1000 ]]; then
    set_env_value APP_UID "$(id -u)"
    set_env_value APP_GID "$(id -g)"
  fi
  [[ -z "${1:-}" ]] || set_env_value IMAGE_TAG "$1"
}

require_docker() {
  command -v docker > /dev/null 2>&1 || die "docker is not installed: https://docs.docker.com/get-docker/"
  docker info > /dev/null 2>&1 || die "the Docker daemon is not reachable; start it and try again"
  docker compose version > /dev/null 2>&1 || die "the 'docker compose' plugin is not installed"
}

# COMPOSE_FILE names the overlay of published images; otherwise the images are built from the checkout.
uses_published_images() {
  [[ "${COMPOSE_FILE:-$(get_env_value COMPOSE_FILE)}" == *docker-compose.prod.yml* ]]
}

# Pull only what is not there. `docker compose pull`, also with `--policy missing`, refreshes a `latest` tag
# that is present (Compose pkg/compose/pull.go, shouldPullImage), which would replace a local image.
pull_missing_images() {
  local images image failed=()
  images="$(docker compose config --images)"
  while read -r image; do
    docker image inspect "$image" > /dev/null 2>&1 || docker pull "$image" || failed+=("$image")
  done < <(sort -u <<< "$images")
  ((${#failed[@]} > 0)) || return 0
  log_error "Could not pull: ${failed[*]}"
  log_info "Build the images from source instead, in a clone of the repository:"
  log_info "  ./setup-openringdetector.sh --build"
  exit 1
}
