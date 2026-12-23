#!/usr/bin/env bash
# OpenRingDetector setup: writes .env, gets the models and the images, and starts it. Run it from a clone, or
# as the one-line installer in README.md, which fetches the compose files and scripts (the images come from
# Docker Hub). Options and environment variables: ./setup-openringdetector.sh --help
set -euo pipefail

# The release these files belong to; tests/unit/test_version.py keeps it equal to VERSION. The one-line
# installer fetches the files of this tag, and .env gets the images of the same release.
OPENRINGDETECTOR_VERSION="3.0.0"
SCRIPT_PATH="${BASH_SOURCE[0]:-}" # empty when bash reads this from a pipe
RAW_BASE="${OPENRINGDETECTOR_RAW_BASE:-https://raw.githubusercontent.com/davidamacey/OpenRingDetector/v$OPENRINGDETECTOR_VERSION}"
STANDALONE_FILES=(
  docker-compose.yml
  docker-compose.prod.yml
  docker-compose.gpu.yml
  docker-compose.openwebui.yml
  docker-compose.ntfy-shared.yml
  .env.example
  openringdetector.sh
  setup-openringdetector.sh
  scripts/common.sh
  scripts/download_models.sh
)

ENV_ONLY=false
NO_MODELS=false
BUILD=false

usage() {
  cat << 'EOT'
Usage: ./setup-openringdetector.sh [options]
The one-line installer (README.md) takes the same options after `bash -s --`.

A new .env uses the published images, and an existing .env keeps its mode.
  --build          images built from this checkout (needs a clone)

  --env-only       write .env and the folders, then stop
  --no-models      do not download models (for a models folder that is already filled)

Any setting of .env.example that is set in the environment is written to .env, for example:
  MODELS_DIR=/srv/models WEB_PORT=8088 ./setup-openringdetector.sh

The one-line installer also reads OPENRINGDETECTOR_DIR (the install folder, default $HOME/openringdetector)
and OPENRINGDETECTOR_RAW_BASE (where the files are fetched from; default the release tag of this installer).
IMAGE_TAG in .env is set to the release of the compose files on every run, unless given in the environment.

.env is created once, with a random database password, sign-in token and ntfy topic. Running setup again
keeps it and only fills DB_PASSWORD and API_TOKEN while they are empty.
EOT
}

parse_args() {
  local arg
  for arg in "$@"; do
    case "$arg" in
      --build) BUILD=true ;;
      --env-only) ENV_ONLY=true ;;
      --no-models) NO_MODELS=true ;;
      --help | -h)
        usage
        exit 0
        ;;
      *)
        echo "unknown option: $arg" >&2
        exit 1
        ;;
    esac
  done
}

# The sources the images are built from: a clone has them, a one-line install does not.
has_source() {
  [[ -f Dockerfile && -f frontend/Dockerfile && -f docker/postgres/Dockerfile ]]
}

need_source() {
  echo "--build builds from source. Clone https://github.com/davidamacey/OpenRingDetector and run it there." >&2
  exit 1
}

# fetch RELATIVE_PATH DEST: download through a .part file, so a broken transfer leaves nothing behind.
fetch() {
  local path="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  if ! curl --fail --silent --show-error --location --retry 3 --connect-timeout 10 --max-time 120 \
    --output "$dest.part" "$RAW_BASE/$path"; then
    rm -f "$dest.part"
    echo "could not download $RAW_BASE/$path" >&2
    exit 1
  fi
  mv "$dest.part" "$dest"
}

# Set the project folder, fetching the files first when there is no clone.
locate_project() {
  local here=""
  [[ -z "$SCRIPT_PATH" ]] || here="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
  if [[ -n "$here" && -f "$here/docker-compose.yml" && -f "$here/scripts/common.sh" ]]; then
    cd "$here"
    # shellcheck source=scripts/common.sh
    source scripts/common.sh
    [[ "$BUILD" != true ]] || has_source || need_source
    return
  fi

  [[ "$BUILD" != true ]] || need_source
  local lib target path
  lib="$(mktemp)"
  fetch scripts/common.sh "$lib"
  # shellcheck source=scripts/common.sh
  source "$lib"
  rm -f "$lib"
  target="${OPENRINGDETECTOR_DIR:-$HOME/openringdetector}"
  mkdir -p "$target"
  cd "$target"
  log_header "Downloading OpenRingDetector $OPENRINGDETECTOR_VERSION into $target"
  for path in "${STANDALONE_FILES[@]}"; do
    fetch "$path" "$path"
  done
  chmod +x openringdetector.sh setup-openringdetector.sh scripts/download_models.sh
}

# Settings of .env.example, also the commented-out ones, given in the environment win over the file.
apply_environment() {
  local key
  while read -r key; do
    [[ -z "${!key:-}" ]] || set_env_value "$key" "${!key}"
  done < <(sed -n 's/^\(# \)\{0,1\}\([A-Z][A-Z0-9_]*\)=.*/\2/p' .env.example | sort -u)
}

# --build leaves the published overlay out of COMPOSE_FILE; other overlays stay.
apply_mode() {
  [[ "$BUILD" == true ]] || return 0
  local files
  files=":$(get_env_value COMPOSE_FILE):"
  files="${files//:docker-compose.prod.yml:/:}"
  files="${files#:}"
  files="${files%:}"
  set_env_value COMPOSE_FILE "${files:-docker-compose.yml}"
}

setup_env() {
  log_header "Settings"
  if [[ ! -f .env ]]; then
    new_env
    log_success "Created .env"
  else
    log_info "Keeping the existing .env"
    fill_secrets
  fi
  # The images of the release these compose files belong to.
  set_env_value IMAGE_TAG "$OPENRINGDETECTOR_VERSION"
  apply_environment
  apply_mode
}

# The whole script is one function call at the end, so a download cut short runs nothing.
main() {
  local tool setup=(./openringdetector.sh setup)
  parse_args "$@"
  for tool in curl sha256sum; do
    command -v "$tool" > /dev/null || {
      echo "$tool is not installed" >&2
      exit 1
    }
  done
  locate_project
  [[ "$ENV_ONLY" == true ]] || require_docker
  setup_env
  if [[ "$ENV_ONLY" == true ]]; then
    mkdir -p archive tokens models
    return
  fi
  [[ "$NO_MODELS" != true ]] || setup+=(--no-models)
  "${setup[@]}"
  docker compose up -d --wait --wait-timeout 180 api web \
    || die "the app did not become healthy: see ./openringdetector.sh logs api"
  ./openringdetector.sh start
  log_info "Sign in with the API_TOKEN line of $PWD/.env, then connect Ring on the Setup page."
  log_info "To reach it from a phone, see the remote access guide in the docs."
}

main "$@" < /dev/null
