#!/bin/bash
# Regenerate requirements.lock (the image) and requirements-dev.lock (the tools) from pyproject.toml.
# It resolves only and installs nothing. Versions already in a lock are kept unless --upgrade is given,
# and releases newer than CUTOFF are ignored (move it forward when upgrading).
# usage: scripts/lock-requirements.sh [--upgrade]
# Docs: https://docs.astral.sh/uv/pip/compile/
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CUTOFF=2026-12-22

upgrade=()
case "${1:-}" in
  "") ;;
  --upgrade) upgrade=(--upgrade) ;;
  *)
    echo "usage: scripts/lock-requirements.sh [--upgrade]" >&2
    exit 2
    ;;
esac
command -v uv > /dev/null || {
  echo "lock-requirements: uv is not installed (https://docs.astral.sh/uv/)" >&2
  exit 2
}

common=(
  --python-version 3.13 # the runtime image's Python
  --python-platform x86_64-manylinux_2_39
  --exclude-newer "$CUTOFF"
  --custom-compile-command scripts/lock-requirements.sh
  --no-annotate
  --quiet
  "${upgrade[@]}"
)

uv pip compile pyproject.toml "${common[@]}" --output-file requirements.lock
# The tools are the `dev` extra alone, held to the runtime's versions where the two share a package.
python3 -I -c 'import tomllib
print(*tomllib.load(open("pyproject.toml", "rb"))["project"]["optional-dependencies"]["dev"], sep="\n")' \
  | uv pip compile - "${common[@]}" --constraints requirements.lock --output-file requirements-dev.lock
