#!/usr/bin/env bash
# End-to-end: video → frames → COLMAP SfM+MVS → Poisson mesh → renders
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source "$ROOT/scripts/_env.sh"
[[ -f "$ROOT/configs/default.env" ]] && source "$ROOT/configs/default.env"
[[ -f "$ROOT/configs/secrets.env" ]] && source "$ROOT/configs/secrets.env"

VIDEO="$ROOT/dataset/raw/${VIDEO_NAME:-GH018267.MP4}"

if [[ ! -f "$VIDEO" ]]; then
  echo "Missing video at $VIDEO"
  echo "Place your orbit capture there, e.g.:"
  echo "  scp ~/Downloads/GH018267.MP4 <user>@<host>:/path/to/real2sim/dataset/raw/GH018267.MP4"
  exit 1
fi

bash "$ROOT/scripts/01_extract_frames.sh" "$VIDEO" "$ROOT/dataset/frames"
bash "$ROOT/scripts/02_colmap_sfm_mvs.sh" "$ROOT/dataset/frames" "$ROOT/outputs/colmap"
python "$ROOT/scripts/03_poisson_mesh.py" \
  --cloud "$ROOT/outputs/colmap/dense/fused.ply" \
  --out_dir "$ROOT/outputs/mesh" \
  --depth "${POISSON_DEPTH:-10}" \
  --trim_quantile "${TRIM_QUANTILE:-0.01}"
python "$ROOT/scripts/04_render_views.py" \
  --mesh "$ROOT/outputs/mesh/object_mesh.ply" \
  --out_dir "$ROOT/outputs/renders"

echo "=== DONE ==="
ls -lh "$ROOT/outputs/mesh" "$ROOT/outputs/renders"
