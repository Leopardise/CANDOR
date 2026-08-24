#!/usr/bin/env bash
# Prepare expanded ETH3D sequences for publishable-scale E0 (images → COLMAP → undistort → GT).
# Safe to re-run; skips existing sparse/GT. Prefer running when GPU is free (COLMAP uses GPU).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vggt-slam
export PATH="${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin:$PATH"
PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python
DATA="$ROOT/outputs/baselines_compare/datasets"
LOG="$ROOT/outputs/baselines_compare/parallel_logs"
mkdir -p "$LOG"

# Expansion beyond core paper split (exclude weak SfM table_2/desk_2/cables_4)
EXPAND_SEQS=(buddha table_5 table_6 cables_5 drone large_loop_2 large_loop_3 scale_change foreground_occlusion reflective_2)

echo "[expand] image prep"
"$PY" scripts/baselines/00_prepare_datasets.py \
  --out_root "$DATA" \
  --eth3d "${EXPAND_SEQS[@]}" \
  --max_eth3d_frames 60 \
  2>&1 | tee "$LOG/prepare_eth3d_expand_images.log"

for s in "${EXPAND_SEQS[@]}"; do
  scene="$DATA/eth3d_$s"
  if [[ -d "$scene/sparse/0" ]]; then
    echo "[skip] COLMAP ok eth3d_$s"
    continue
  fi
  echo "=== COLMAP eth3d_$s ==="
  db="$scene/database.db"
  sparse="$scene/sparse"
  rm -f "$db"
  rm -rf "$sparse"
  mkdir -p "$sparse"
  colmap feature_extractor \
    --database_path "$db" \
    --image_path "$scene/images" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model SIMPLE_RADIAL \
    --FeatureExtraction.use_gpu 1 \
    --SiftExtraction.max_image_size 3200 \
    --SiftExtraction.max_num_features 8192 || true
  colmap exhaustive_matcher \
    --database_path "$db" \
    --FeatureMatching.use_gpu 1 || true
  colmap mapper \
    --database_path "$db" \
    --image_path "$scene/images" \
    --output_path "$sparse" \
    --Mapper.ba_use_gpu 0 \
    --Mapper.init_min_num_inliers 50 \
    --Mapper.abs_pose_min_num_inliers 15 || echo "[fail] mapper eth3d_$s"
  best=""; best_n=0
  for m in "$sparse"/*; do
    [[ -d "$m" && ( -f "$m/images.bin" || -f "$m/images.txt" ) ]] || continue
    n=$("$PY" - <<PY
import pycolmap
print(len(pycolmap.Reconstruction("$m").images))
PY
)
    if [[ "$n" -gt "$best_n" ]]; then best_n=$n; best=$m; fi
  done
  if [[ -n "$best" && "$best_n" -ge 12 ]]; then
    mkdir -p "$sparse/0"
    if [[ "$(realpath "$best")" != "$(realpath "$sparse/0")" ]]; then
      cp -a "$best"/* "$sparse/0/"
    fi
    echo "[ok] eth3d_$s registered=$best_n"
  else
    echo "[fail] eth3d_$s best_n=$best_n (<12) — exclude from E0"
  fi
done

echo "[expand] undistort + GT"
for s in "${EXPAND_SEQS[@]}"; do
  scene="$DATA/eth3d_$s"
  [[ -d "$scene/sparse/0" ]] || continue
  if [[ ! -d "$scene/undistorted/sparse/0" ]]; then
    mkdir -p "$scene/undistorted"
    colmap image_undistorter \
      --image_path "$scene/images" \
      --input_path "$scene/sparse/0" \
      --output_path "$scene/undistorted" \
      --output_type COLMAP \
      2>&1 | tee -a "$LOG/undistort_$s.log" || echo "[warn] undistort $s"
    if [[ -d "$scene/undistorted/sparse" && ! -d "$scene/undistorted/sparse/0" ]]; then
      mkdir -p "$scene/undistorted/sparse/0"
      if [[ -f "$scene/undistorted/sparse/images.bin" ]]; then
        cp -a "$scene/undistorted/sparse/"*.bin "$scene/undistorted/sparse/0/" 2>/dev/null || true
      fi
      for m in "$scene/undistorted/sparse"/*; do
        [[ -d "$m" && "$(basename "$m")" != "0" ]] || continue
        cp -a "$m"/* "$scene/undistorted/sparse/0/" 2>/dev/null || true
      done
    fi
  fi
  if [[ ! -f "$scene/gt/gt_mesh.ply" ]]; then
    "$PY" scripts/baselines/00c_eth3d_gt_mesh.py \
      --scene_dir "$scene" --seq "$s" --max_frames 60 \
      2>&1 | tee "$LOG/gt_eth3d_$s.log" || echo "[warn] GT $s"
  fi
done

echo "[expand] summary"
for s in "${EXPAND_SEQS[@]}"; do
  scene="$DATA/eth3d_$s"
  sparse=N; und=N; gt=N; n=0
  [[ -d "$scene/sparse/0" ]] && sparse=Y && n=$("$PY" - <<PY
import pycolmap
print(len(pycolmap.Reconstruction("$scene/sparse/0").images))
PY
)
  [[ -d "$scene/undistorted/sparse/0" ]] && und=Y
  [[ -f "$scene/gt/gt_mesh.ply" ]] && gt=Y
  echo "  eth3d_$s sparse=$sparse n=$n und=$und gt=$gt"
done
