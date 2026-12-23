#!/bin/bash
# Release round: the test tiers, the images with their gates and a fresh install, on one pinned commit
# (the release-round skill; test tiers in scripts/guards/tiers.toml). It never tags or pushes, and never
# touches a running instance: its database and stacks are its own and are removed afterwards.
#
# usage: scripts/test/round.sh [--preflight] [--only t1,t2] [--expect-head SHA] [--out DIR]
#   --preflight        check tools, disk and the tree, run no tier
#   --only LIST        run only these tiers (a fix round reruns only the tiers the fixes touched)
#   --expect-head SHA  pin the commit: fail unless HEAD is SHA and the tree is clean
#   --out DIR          results: status.tsv (one row per tier) and verdict.txt (names the commit)
#
# A red tier is never retried into green. A tier whose images did not build is NOT-RUN, which is red.
# The models tier is strict: a skipped test fails it. Exit 0 only when every tier asked for passed.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 2

ORDER=(precommit unit frontend images db models stack fresh)
REQUIRED_TOOLS=(git bash docker trivy npm curl python3 openssl)
MIN_FREE_GB="${MIN_FREE_GB:-30}"
TIER_TIMEOUT="${TIER_TIMEOUT:-5400}"

tier_precommit() {
  # The hooks skipped here are whole tiers below.
  export SKIP=unit-tests,svelte-check,frontend-lint,frontend-unused,vitest,api-types-current
  .venv/bin/pre-commit run --all-files
  .venv/bin/pre-commit run --all-files --hook-stage pre-push
}
tier_unit() { .venv/bin/python -m pytest -q -p no:cacheprovider tests/unit; }
tier_frontend() {
  cd frontend || return
  [[ -L node_modules ]] || npm ci # a worktree's link to shared modules is left alone
  npm run check
  npm run lint
  npm run unused
  npm run gen:api
  git diff --exit-code -- src/lib/api/types.ts
  npm test
  npm run build
}
tier_images() {
  docker build --tag "ringround-app:$TAG" .
  docker build --tag "ringround-web:$TAG" frontend
  docker build --tag "ringround-postgres:$TAG" docker/postgres
  touch "$OUT/images.built"
  local red=0 name
  for name in app web postgres; do
    scripts/release/trivy_gate.sh --ignore-unfixed image "ringround-$name:$TAG" || red=1
  done
  scripts/release/trivy_gate.sh fs . || red=1
  scripts/release/trivy_gate.sh config . || red=1
  scripts/release/check_image_contents.sh "ringround-app:$TAG" || red=1
  return "$red"
}
tier_db() {
  local name="ringround-db" image="ringround-postgres:$TAG"
  docker image inspect "$image" > /dev/null 2>&1 || docker build --tag "$image" docker/postgres
  docker run --detach --name "$name" --publish 127.0.0.1:9640:5432 --shm-size 256m \
    --env POSTGRES_PASSWORD=round-only "$image" postgres -c shared_preload_libraries=vchord
  trap 'docker rm --force --volumes ringround-db > /dev/null' EXIT
  timeout 120 bash -c "until docker exec $name pg_isready -q -h 127.0.0.1 -U postgres; do sleep 1; done"
  env -u DB_NAME -u DB_USER CI=1 DB_HOST=127.0.0.1 DB_PORT=9640 DB_PASSWORD=round-only \
    TEST_DB_NAME=ring_round_pytest .venv/bin/python -m pytest -q -p no:cacheprovider -m db tests/db
}
tier_models() {
  MODELS_DIR=models bash scripts/download_models.sh --faces
  local report="$OUT/models.pytest"
  .venv/bin/python -m pytest -p no:cacheprovider -rs -m models | tee "$report"
  if grep -qE '[0-9]+ skipped' "$report"; then
    echo "a skipped models test fails a round" >&2
    return 1
  fi
}
tier_stack() { scripts/test/fresh_install.sh --stack "$TAG"; }
tier_fresh() { scripts/test/fresh_install.sh; }

only="" expect="" out="" preflight=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --preflight)
      preflight=1
      shift
      ;;
    --only)
      only="$2"
      shift 2
      ;;
    --expect-head)
      expect="$2"
      shift 2
      ;;
    --out)
      out="$2"
      shift 2
      ;;
    *)
      echo "unknown option: $1" >&2
      exit 2
      ;;
  esac
done

head="$(git rev-parse HEAD)" || exit 2
tree=clean
[[ -z "$(git status --porcelain)" ]] || tree="uncommitted changes"

check_preflight() {
  local bad=0 tool free
  for tool in "${REQUIRED_TOOLS[@]}"; do
    command -v "$tool" > /dev/null || {
      echo "preflight: missing tool $tool" >&2
      bad=1
    }
  done
  [[ -x .venv/bin/python ]] || {
    echo "preflight: no .venv (see README, Development and checks)" >&2
    bad=1
  }
  free="$(df -BG --output=avail . | tail -1 | tr -dc '0-9')"
  [[ "$free" -ge "$MIN_FREE_GB" ]] || {
    echo "preflight: only ${free} GB free (need $MIN_FREE_GB)" >&2
    bad=1
  }
  if [[ -n "$expect" ]]; then
    [[ "$head" == "$expect"* ]] || {
      echo "preflight: HEAD is $head, expected $expect" >&2
      bad=1
    }
    [[ "$tree" == clean ]] || {
      echo "preflight: the tree is not clean" >&2
      bad=1
    }
  fi
  return "$bad"
}

check_preflight || exit 2
if [[ "$preflight" -eq 1 ]]; then
  echo "preflight ok at $head"
  exit 0
fi

wanted=("${ORDER[@]}")
[[ -z "$only" ]] || IFS=',' read -r -a wanted <<< "$only"
for tier in "${wanted[@]}"; do
  [[ " ${ORDER[*]} " == *" $tier "* ]] || {
    echo "unknown tier: $tier (one of ${ORDER[*]})" >&2
    exit 2
  }
done

out="${out:-.claude/tmp/round-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$out"
rm -f "$out/images.built"
printf 'tier\tstatus\tseconds\tlog\n' > "$out/status.tsv"

export TAG="${head:0:12}" OUT="$out"
export -f tier_precommit tier_unit tier_frontend tier_images tier_db tier_models tier_stack tier_fresh

# The stack needs the images; after a failed build in this round, so does the fresh install.
blocked() {
  [[ "$1" == stack || "$1" == fresh ]] || return 1
  if [[ " ${ran[*]} " == *" images "* ]]; then
    [[ ! -e "$out/images.built" ]]
  elif [[ "$1" == stack ]]; then
    ! docker image inspect "ringround-app:$TAG" "ringround-web:$TAG" "ringround-postgres:$TAG" > /dev/null 2>&1
  else
    return 1
  fi
}

ran=() skipped=() red=()
for tier in "${ORDER[@]}"; do
  if [[ " ${wanted[*]} " != *" $tier "* ]]; then
    skipped+=("$tier")
    continue
  fi
  if blocked "$tier"; then
    printf '%s\tNOT-RUN\t0\tits images did not build\n' "$tier" >> "$out/status.tsv"
    red+=("$tier not run")
    continue
  fi
  start=$SECONDS
  status=pass
  timeout "$TIER_TIMEOUT" bash -c "set -euo pipefail; tier_$tier" > "$out/$tier.log" 2>&1 || {
    status=FAIL
    red+=("$tier")
  }
  printf '%s\t%s\t%d\t%s\n' "$tier" "$status" "$((SECONDS - start))" "$out/$tier.log" >> "$out/status.tsv"
  ran+=("$tier")
done

{
  echo "commit: $head"
  echo "tree: $tree"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "tiers run: ${ran[*]:-none}"
  echo "tiers not asked for: ${skipped[*]:-none}"
  if [[ ${#red[@]} -gt 0 ]]; then
    printf -v list '%s, ' "${red[@]}"
    echo "verdict: FAIL (${list%, })"
  elif [[ ${#skipped[@]} -gt 0 ]]; then
    echo "verdict: PASS (partial)"
  else
    echo "verdict: PASS"
  fi
} > "$out/verdict.txt"
cat "$out/verdict.txt"
[[ ${#red[@]} -eq 0 ]]
