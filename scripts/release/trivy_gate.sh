#!/bin/bash
# Vulnerability gate: fail on HIGH and CRITICAL findings, except those in a reasoned allowlist.
#
# usage: trivy_gate.sh [--allowlist FILE] [--severity LIST] [--ignore-unfixed] [image|fs|config] TARGET
#   image  scan a built image (default)         fs  scan a directory (lockfiles)
#   config scan Dockerfiles and compose files
#
# Allowlist (default scripts/release/trivy-allowlist.txt): one entry per line, `CVE-2025-0001 # reason`.
# A line with no reason is rejected (exit 2). Blank lines and lines that start with # are comments.
# Exit: 0 clean, 1 findings, 2 unusable input (a gate that cannot run must not look green).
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

args=(--severity "$severity" --exit-code 1 --ignorefile "$ignorefile" --no-progress)
[[ "$mode" == "config" ]] || args+=(--scanners vuln)
exec trivy "$mode" "${args[@]}" "${extra[@]}" "$target"
