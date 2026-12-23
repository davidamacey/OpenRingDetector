#!/bin/bash
# A new install as docs-site/docs/getting-started/install.md describes it, from a clean clone of HEAD, beside any running instance:
# its own compose project, ports and image names, all purged at the end. With --stack it brings up the
# images the round already built, without models: database, migrations, API, web app and ntfy.
#
# usage: scripts/test/fresh_install.sh [--stack TAG]
#   MODEL_STORE_DIR=/path  use these model files, mounted read-only, instead of downloading them
#   SAMPLE_CLIP=/clip.mp4  import this clip of cars instead of downloading the public sample
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# A public clip of cars: intel-iot-devkit/sample-videos, CC BY 4.0, pinned by commit and checksum.
SAMPLE_URL="https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/57978890822836f2b4743852f04f62fc511757e4/car-detection.mp4"
SAMPLE_SHA256=d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34

mode=fresh images=ringfresh tag=test ports=965
if [[ "${1:-}" == "--stack" ]]; then
  mode=stack images=ringround tag="${2:?--stack needs the tag of the built images}" ports=966
fi
project="ring$mode"
root="$REPO/.claude/tmp/$project"
dir="$root/OpenRingDetector"
web="http://127.0.0.1:${ports}4" api="http://127.0.0.1:${ports}3" ntfy="http://127.0.0.1:${ports}2"

step() { printf '\n== %s\n' "$*"; }
fail() {
  echo "FAIL: $*" >&2
  exit 1
}
json() { python3 -I -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
# A service that is still starting is asked again, for two minutes at most.
get() {
  curl --fail --silent --show-error --max-time 30 --retry 60 --retry-delay 2 --retry-all-errors \
    --retry-max-time 120 "$@"
}
left_over() {
  docker ps --all --quiet --filter "label=com.docker.compose.project=$project"
  docker volume ls --quiet --filter "label=com.docker.compose.project=$project"
}

started=""
purge() {
  [[ -n "$started" ]] || return 0
  started=""
  if [[ -f "$dir/.env" ]]; then
    (cd "$dir" && docker compose down --volumes --remove-orphans --timeout 30) || return 1
  fi
  if [[ "$mode" == fresh ]]; then
    docker image rm "$images-app:$tag" "$images-web:$tag" "$images-postgres:$tag" > /dev/null 2>&1 || true
  fi
  rm -rf "$root"
}
trap 'purge || echo "purge failed: see docker compose -p $project ps" >&2' EXIT

# Compose prefers the shell to .env: nothing of the caller's may reach this instance.
while read -r name; do
  unset "$name"
done < <(sed -nE 's/^#? ?([A-Z][A-Z0-9_]*)=.*/\1/p' "$REPO/.env.example")

# Only what this run makes is ever purged.
[[ -z "$(left_over)" ]] || fail "compose project $project already exists; remove it first"
[[ ! -e "$root" ]] || fail "$root exists; remove it first"
if [[ -n "${MODEL_STORE_DIR:-}" ]]; then
  [[ -d "$MODEL_STORE_DIR" ]] || fail "no model store at $MODEL_STORE_DIR"
fi
started=1
# An image left by a run that was killed would be started instead of this code.
if [[ "$mode" == fresh ]]; then
  docker image rm "$images-app:$tag" "$images-web:$tag" "$images-postgres:$tag" > /dev/null 2>&1 || true
fi

step "get the code and make the folders"
mkdir -p "$root"
git clone --quiet "$REPO" "$dir"
git -C "$dir" checkout --quiet --detach "$(git -C "$REPO" rev-parse HEAD)"
cat > "$root/override.yml" << YAML
services:
  db: { image: "$images-postgres:$tag" }
  migrate: { image: "$images-app:$tag" }
  worker: { image: "$images-app:$tag" }
  api: { image: "$images-app:$tag" }
  web: { image: "$images-web:$tag" }
YAML
export COMPOSE_PROJECT_NAME="$project" COMPOSE_FILE="docker-compose.yml:$root/override.yml"
cd "$dir"
mkdir -p archive tokens models

step "fill in .env"
cp .env.example .env
# set_env NAME VALUE: what a user does in an editor.
set_env() {
  if grep -q "^$1=" .env; then
    sed -i "s|^$1=.*|$1=$2|" .env
  else
    printf '%s=%s\n' "$1" "$2" >> .env
  fi
}
token="$(openssl rand -hex 24)"
set_env DB_PASSWORD "$(openssl rand -hex 24)"
set_env TIMEZONE America/New_York
set_env API_TOKEN "$token"
set_env PUBLIC_URL "http://localhost:${ports}4"
set_env NTFY_BASE_URL "http://localhost:${ports}2"
set_env NTFY_TOPIC "$(openssl rand -hex 16)"
set_env NTFY_UPSTREAM_BASE_URL "" # a test wakes no phone through ntfy.sh
set_env WEB_PORT "${ports}4"
set_env API_PORT "${ports}3"
set_env NTFY_PORT "${ports}2"
set_env DB_HOST_PORT "${ports}0"
if [[ "$(id -u)" != 1000 ]]; then
  set_env APP_UID "$(id -u)"
  set_env APP_GID "$(id -g)"
fi

check_web_and_api() {
  [[ "$(get "$web/healthz")" == ok ]] || fail "the web app's /healthz is not ok"
  [[ "$(get "$web/")" == *_app/immutable* ]] || fail "the web page does not load"
  [[ "$(get "$api/api/health" | json 'd["status"]')" == ok ]] || fail "the API is not healthy"
  [[ "$(get "$web/api/health" | json 'd["status"]')" == ok ]] || fail "the web app does not reach the API"
  [[ "$(curl --silent --max-time 30 --output /dev/null --write-out '%{http_code}' "$web/api/events")" == 401 ]] \
    || fail "the API answers without the token"
  [[ "$(get "$ntfy/v1/health" | json 'd["healthy"]')" == True ]] || fail "ntfy is not healthy"
}

if [[ "$mode" == stack ]]; then
  step "start the built images"
  docker compose up -d --no-build web ntfy
  check_web_and_api
else
  if [[ -n "${MODEL_STORE_DIR:-}" ]]; then
    step "use the model files in $MODEL_STORE_DIR"
    set_env MODELS_DIR "$MODEL_STORE_DIR"
    touch "$root/started"
  else
    step "download the models"
    bash scripts/download_models.sh
  fi

  step "start"
  docker compose up -d
  check_web_and_api
  for _ in $(seq 60); do
    docker compose exec -T worker python -m ring_detector.cli healthcheck && break
    sleep 2
  done
  docker compose exec -T worker python -m ring_detector.cli healthcheck || fail "the worker is not running"

  step "add a video file"
  mkdir clips
  if [[ -n "${SAMPLE_CLIP:-}" ]]; then
    cp "$SAMPLE_CLIP" clips/clip.mp4
  else
    get --output clips/clip.mp4 "$SAMPLE_URL"
    echo "$SAMPLE_SHA256  clips/clip.mp4" | sha256sum --check --status || fail "the sample clip changed"
  fi
  chmod 644 clips/clip.mp4
  docker compose run --rm -T -v "$PWD/clips:/in:ro" worker import /in/clip.mp4 --camera Porch

  step "wait for the analysis"
  auth=(--header "Authorization: Bearer $token")
  status=""
  for _ in $(seq 150); do
    events="$(get "${auth[@]}" "$api/api/events")" # only analysed events are listed
    status="$(json 'd["items"][0]["status"] if d["items"] else ""' <<< "$events")"
    [[ -z "$status" ]] || break
    sleep 2
  done
  [[ "$status" == "done" ]] || fail "the imported clip was not analysed (status: ${status:-still waiting})"
  [[ "$(json 'bool({"car", "truck", "bus"} & set(d["items"][0]["labels"]))' <<< "$events")" == True ]] \
    || fail "no vehicle was found in a clip of cars"
  uuid="$(json 'd["items"][0]["uuid"]' <<< "$events")"
  get "${auth[@]}" --output clips/served.mp4 "$api/api/events/$uuid/clip"
  cmp --silent clips/clip.mp4 clips/served.mp4 || fail "the clip served is not the one added"
  get "${auth[@]}" --output clips/poster.jpg "$api/api/events/$uuid/poster"
  [[ -s clips/poster.jpg ]] || fail "the event has no picture"

  if [[ -n "${MODEL_STORE_DIR:-}" ]]; then
    [[ -z "$(find "$MODEL_STORE_DIR" -newer "$root/started" -print -quit)" ]] \
      || fail "something wrote to $MODEL_STORE_DIR"
  fi
fi

step "purge"
cd "$REPO"
purge || fail "the purge failed"
[[ -z "$(left_over)" ]] || fail "containers or volumes of $project remain"
echo "$mode install: PASS"
