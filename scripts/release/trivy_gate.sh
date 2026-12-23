#!/bin/bash
# Vulnerability gate: fail on HIGH and CRITICAL findings, except those in a reasoned allowlist.
#
# usage: trivy_gate.sh [--allowlist FILE] [--severity LIST] [--ignore-unfixed] [image|fs|config] TARGET
#   image  scan a built image (default)         fs  scan a directory (lockfiles)
#   config scan Dockerfiles and compose files
#   --ignore-unfixed  gate only on what a rebuild or a pin can fix (image and fs)
#
# Allowlist (default scripts/release/trivy-allowlist.txt): one entry per line, `CVE-2025-0001 # reason`.
# A line with no reason is rejected (exit 2). Blank lines and lines that start with # are comments.
# Exit: 0 clean, 1 findings, 2 unusable input or a scan that did not run (never reported as clean).
set -euo pipefail

allowlist="scripts/release/trivy-allowlist.txt"
severity="${SCAN_SEVERITY:-HIGH,CRITICAL}"
extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allowlist)
      allowlist="$2"; shift 2
      ;;
    --severity)
      severity="$2"; shift 2
      ;;
    --ignore-unfixed)
      extra+=(--ignore-unfixed); shift
      ;;
    *) break ;;
  esac
done
mode="image"
if [[ "${1:-}" =~ ^(image|fs|config)$ ]]; then
  mode="$1"
  shift
fi
target="${1:-}"
[[ -n "$target" ]] || {
  echo "usage: trivy_gate.sh [options] [image|fs|config] TARGET" >&2; exit 2
}
command -v trivy > /dev/null || {
  echo "trivy_gate: trivy is not installed" >&2; exit 2
}
# `trivy config` has no --ignore-unfixed and would print its usage instead of scanning (0.76).
[[ "$mode" != "config" || ${#extra[@]} -eq 0 ]] || {
  echo "trivy_gate: --ignore-unfixed applies to image and fs scans, not to config" >&2; exit 2
}

ignorefile="$(mktemp)"
trap 'rm -f "$ignorefile"' EXIT
if [[ -f "$allowlist" ]]; then
  lineno=0
  while IFS= read -r line || [[ -n "$line" ]]; do
    lineno=$((lineno + 1))
    [[ -z "${line//[[:space:]]/}" || "$line" =~ ^[[:space:]]*# ]] && continue
    if [[ ! "$line" =~ ^[[:space:]]*([A-Za-z0-9_.:/-]+)[[:space:]]+#[[:space:]]*([^[:space:]].*)$ ]]; then
      echo "trivy_gate: $allowlist:$lineno: expected 'ID # reason' with a reason: $line" >&2
      exit 2
    fi
    echo "${BASH_REMATCH[1]}" >> "$ignorefile"
  done < "$allowlist"
fi

# Other checkouts (.claude/worktrees) and installed dependencies are not this tree.
skip=(--skip-dirs .claude --skip-dirs .venv --skip-dirs frontend/node_modules)
# Nor is anything git ignores (old virtual environments, local data): only the repo is gated.
if [[ "$mode" != image ]] && git -C "$target" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  while IFS= read -r dir; do
    skip+=(--skip-dirs "$target/${dir%/}")
  done < <(git -C "$target" ls-files --others --ignored --exclude-standard --directory | grep '/$' || true)
fi
# `trivy config` rejects --no-progress and --scanners (0.76) and would print its usage instead of scanning.
args=(--severity "$severity")
case "$mode" in
  image) args+=(--no-progress --scanners vuln) ;;
  # The pip scanner does not know the lock names; without the pattern it reads neither Python lock.
  fs) args+=(--no-progress --scanners vuln --file-patterns 'pip:requirements.*\.lock' "${skip[@]}") ;;
  config) args+=("${skip[@]}") ;;
esac

# Trivy exits 1 for its own errors too, so findings get a code of their own.
# Trivy's cache allows one scan at a time on this machine; other projects' gates share it. A scan that
# finds it locked waits for it (TRIVY_LOCK_WAIT seconds, default 45 min) instead of failing the gate.
errlog="$(mktemp)"
trap 'rm -f "$ignorefile" "$errlog"' EXIT
deadline=$((SECONDS + ${TRIVY_LOCK_WAIT:-2700}))
while :; do
  status=0
  trivy "$mode" "${args[@]}" --ignorefile "$ignorefile" --exit-code 10 "${extra[@]}" "$target" \
    2> >(tee "$errlog" >&2) || status=$?
  wait
  if [[ "$status" -ne 1 ]] || ! grep -q 'cache may be in use' "$errlog" || ((SECONDS >= deadline)); then
    break
  fi
  echo "trivy_gate: the trivy cache is in use by another scan; trying again in 30 s" >&2
  sleep 30
done
case "$status" in
  0) exit 0 ;;
  10) exit 1 ;;
  *)
    echo "trivy_gate: trivy did not finish the scan (exit $status)" >&2
    exit 2
    ;;
esac
