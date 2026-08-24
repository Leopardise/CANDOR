#!/usr/bin/env bash
# Run COLMAP SfM on prepared eth3d_* image folders.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DATA_ROOT="${1:-$ROOT/outputs/baselines_compare/datasets}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vggt-slam

for scene_dir in "$DATA_ROOT"/eth3d_*; do
  [[ -d "$scene_dir/images" ]] || continue
  name="$(basename "$scene_dir")"
  echo "=== COLMAP $name ==="
  db="$scene_dir/database.db"
  sparse="$scene_dir/sparse"
  rm -f "$db"
  rm -rf "$sparse"
  mkdir -p "$sparse"

  colmap feature_extractor \
    --database_path "$db" \
    --image_path "$scene_dir/images" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --FeatureExtraction.use_gpu 1

  colmap exhaustive_matcher \
    --database_path "$db" \
    --FeatureMatching.use_gpu 1

  # Continue paper-split prep even if one scene fails SfM.
  if ! colmap mapper \
    --database_path "$db" \
    --image_path "$scene_dir/images" \
    --output_path "$sparse" \
    --Mapper.ba_use_gpu 0 \
    --Mapper.init_min_num_inliers 50 \
    --Mapper.abs_pose_min_num_inliers 15 \
    --Mapper.filter_min_tri_angle 0.5
  then
    echo "[fail] mapper exited non-zero for $name"
  fi

  # Pick largest model -> sparse/0
  best=""
  best_n=0
  for m in "$sparse"/*; do
    [[ -d "$m" ]] || continue
    [[ -f "$m/images.bin" || -f "$m/images.txt" ]] || continue
    n=$(python - <<PY
import pycolmap
r=pycolmap.Reconstruction("$m")
print(len(r.images))
PY
)
    if [[ "$n" -gt "$best_n" ]]; then best_n=$n; best=$m; fi
  done
  if [[ -z "$best" || "$best_n" -lt 8 ]]; then
    echo "[fail] no usable model for $name (best_n=$best_n)"
    continue
  fi
  mkdir -p "$sparse/0"
  if [[ "$(realpath "$best")" != "$(realpath "$sparse/0")" ]]; then
    cp -a "$best"/* "$sparse/0/"
  fi
  echo "[ok] $name registered=$best_n -> $sparse/0"
done
