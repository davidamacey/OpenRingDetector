#!/bin/bash
# Release check of the BUILT app image (standards/08, "Runtime image contents"): it holds only what runs.
# Reading the Dockerfile is not enough: a broad COPY or a requirements file can ship tests and dev tools.
#
# usage: check_image_contents.sh IMAGE
# Fails on a tests/ folder under /app and on pytest, ruff, mypy or pre-commit among the installed packages.
# Exit: 0 clean, 1 forbidden content, 2 the image cannot be inspected (never reported as clean).
set -euo pipefail

image="${1:-}"
[[ -n "$image" ]] || {
  echo "usage: check_image_contents.sh IMAGE" >&2
  exit 2
}

# Runs inside the image: the files under /app, then "pkg NAME" per installed package. The runtime image
# has no pip, so Python lists the packages itself.
listing="$(
  cat << 'SH'
set -eu
cd /app
find . -mindepth 1
python -c 'import importlib.metadata as m
for d in m.distributions():
    print("pkg", d.metadata["Name"])'
SH
)"

# --pull never: a missing image must not be fetched from a registry and checked in its place.
found="$(docker run --rm --pull never --entrypoint sh "$image" -c "$listing")" || {
  echo "check_image_contents: cannot inspect $image" >&2
  exit 2
}

status=0
files=0
packages=0
while IFS= read -r line; do
  case "$line" in
    "pkg "*)
      packages=$((packages + 1))
      name="${line#pkg }"
      name="${name,,}"
      name="${name//_/-}"
      case "$name" in
        pytest | ruff | mypy | pre-commit) ;;
        *) continue ;;
      esac
      problem="package $name"
      ;;
    ./*)
      files=$((files + 1))
      case "$line/" in
        */tests/) problem="/app/${line#./}" ;;
        *) continue ;;
      esac
      ;;
    *) continue ;;
  esac
  echo "check_image_contents: $image holds $problem" >&2
  status=1
done <<< "$found"

if [[ $files -eq 0 || $packages -eq 0 ]]; then
  echo "check_image_contents: cannot inspect $image: $files files under /app, $packages packages" >&2
  exit 2
fi
[[ $status -ne 0 ]] || echo "check_image_contents: $image is clean ($files files under /app, $packages packages)"
exit "$status"
