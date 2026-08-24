#!/usr/bin/env bash
# Extract frames from GoPro video for SfM/MVS.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
[[ -f "$ROOT/configs/default.env" ]] && source "$ROOT/configs/default.env"

VIDEO="${1:-$ROOT/dataset/raw/${VIDEO_NAME:-GH018267.MP4}}"
OUT="${2:-$ROOT/dataset/frames}"
FPS="${FPS:-2}"
MAX_IMAGE_SIZE="${MAX_IMAGE_SIZE:-1600}"

mkdir -p "$OUT"
find "$OUT" -maxdepth 1 -type f \( -name '*.jpg' -o -name '*.png' \) -delete 2>/dev/null || true

if [[ ! -f "$VIDEO" ]]; then
  echo "ERROR: video not found: $VIDEO"
  echo "Place capture at dataset/raw/${VIDEO_NAME:-GH018267.MP4}"
  exit 1
fi

echo "[1/5] Extracting frames at ${FPS} fps (long side ${MAX_IMAGE_SIZE}) from $VIDEO"
ffmpeg -y -i "$VIDEO" \
  -vf "fps=${FPS},scale='if(gt(iw,ih),${MAX_IMAGE_SIZE},-2)':'if(gt(iw,ih),-2,${MAX_IMAGE_SIZE})'" \
  -q:v 2 "$OUT/frame_%05d.jpg"

N=$(find "$OUT" -maxdepth 1 -name '*.jpg' | wc -l)
echo "Extracted $N frames → $OUT"
ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$VIDEO" || true
