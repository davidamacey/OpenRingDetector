#!/bin/bash
# Build the four OpenRingDetector images one at a time, scan each with Trivy and push them to Docker Hub.
# Nothing is pushed unless every image passes scripts/release/trivy_gate.sh.
#
# Usage: ./scripts/build-push.sh [options]
#   --only NAME        app, gpu, web or postgres (repeatable)
#   --version=X.Y.Z    version tag, besides :latest (default: the VERSION file)
#   --no-push          build and scan only
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=scripts/common.sh
source scripts/common.sh

REPOSITORY="${OPENRINGDETECTOR_REPOSITORY:-davidamacey}"
ALL_IMAGES=(app gpu web postgres)

build_args() {
  case "$1" in
    app) echo "." ;;
    gpu) echo "--build-arg ORT=onnxruntime-gpu[cuda,cudnn] ." ;; # as docker-compose.gpu.yml
    web) echo "frontend" ;;
    postgres) echo "docker/postgres" ;;
    *) die "unknown image: $1 (one of ${ALL_IMAGES[*]})" ;;
  esac
}

main() {
  local push=true version images=() name args
  version="$(< VERSION)"
  while (($# > 0)); do
    case "$1" in
      --only)
        [[ $# -ge 2 ]] || die "--only needs an image name"
        images+=("$2")
        shift
        ;;
      --version=*) version="${1#*=}" ;;
      --no-push) push=false ;;
      --help | -h)
        sed -n '2,8p' scripts/build-push.sh
        return 0
        ;;
      *) die "unknown option: $1" ;;
    esac
    shift
  done
  ((${#images[@]} > 0)) || images=("${ALL_IMAGES[@]}")
  for name in "${images[@]}"; do
    build_args "$name" > /dev/null
  done

  require_docker
  command -v trivy > /dev/null 2>&1 || die "trivy is required: https://trivy.dev/latest/getting-started/installation/"

  local tags=()
  for name in "${images[@]}"; do
    local image="$REPOSITORY/openringdetector-$name"
    log_header "$image:$version"
    read -ra args <<< "$(build_args "$name")"
    docker build --tag "$image:$version" --tag "$image:latest" "${args[@]}"
    # As CI and the release round gate: on what a rebuild or a pin can fix.
    scripts/release/trivy_gate.sh --ignore-unfixed image "$image:$version"
    [[ "$name" != app && "$name" != gpu ]] || scripts/release/check_image_contents.sh "$image:$version"
    tags+=("$image:$version" "$image:latest")
  done

  if [[ "$push" != true ]]; then
    log_success "Built and scanned: ${tags[*]}"
    return 0
  fi
  local tag
  for tag in "${tags[@]}"; do
    docker push "$tag"
  done
  log_success "Pushed: ${tags[*]}"
}

main "$@"
