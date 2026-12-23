#!/usr/bin/env bash
# Fetches the vision models into models/ (about 200 MB). --faces adds the two face models.
set -euo pipefail
cd "$(dirname "$0")/.."

models="${MODELS_DIR:-models}"
mkdir -p "$models"
models="$(cd "$models" && pwd)"

# fetch NAME SHA256 URL
fetch() {
  local target="$models/$1"
  if [[ -f "$target" ]] && echo "$2  $target" | sha256sum --check --status; then
    echo "have  $1"
    return
  fi
  echo "fetch $1"
  curl --fail --location --silent --show-error --retry 3 --max-time 900 --output "$target.part" "$3"
  echo "$2  $target.part" | sha256sum --check --status || {
    rm -f "$target.part"
    echo "error: $1 does not have the expected checksum" >&2
    exit 1
  }
  mv "$target.part" "$target"
}

# CLIP ViT-B/32 (OpenAI, MIT), int8 ONNX by Xenova.
clip="https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523"
fetch clip_vision_int8.onnx 583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299 "$clip/onnx/vision_model_quantized.onnx"
fetch clip_text_int8.onnx 73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a "$clip/onnx/text_model_quantized.onnx"
fetch clip_tokenizer.json f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd "$clip/tokenizer.json"

# YOLO26s (Ultralytics, AGPL-3.0). Published as PyTorch weights, so convert it once, in a container.
if [[ -f "$models/yolo26s.onnx" ]]; then
  echo "have  yolo26s.onnx"
else
  echo "make  yolo26s.onnx"
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' EXIT
  # Root inside the container, because the exporter installs its own ONNX packages there.
  docker run --rm --volume "$work:/work" --workdir /work ultralytics/ultralytics:8.4.254-cpu \
    bash -c "yolo export model=yolo26s.pt format=onnx dynamic=True simplify=True end2end=True \
      && chown $(id -u):$(id -g) /work/*"
  mv "$work/yolo26s.onnx" "$models/yolo26s.onnx"
fi

if [[ "${1:-}" == "--faces" ]]; then
  # SCRFD-10G and ArcFace w600k_r50 from InsightFace. Their weights are for non-commercial research.
  hf="https://huggingface.co"
  fetch scrfd_10g_bnkps.onnx 5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91 \
    "$hf/LPDoctor/insightface/resolve/main/scrfd_10g_bnkps.onnx"
  fetch arcface_w600k_r50.onnx 4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43 \
    "$hf/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx"
fi
echo "Models are in $models"
