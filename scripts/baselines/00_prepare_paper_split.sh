#!/usr/bin/env bash
# Prepare reviewer-facing multi-scene ETH3D (+ existing ScanNet) split.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vggt-slam
PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python
DATA="$ROOT/outputs/baselines_compare/datasets"
LOG="$ROOT/outputs/baselines_compare/parallel_logs"
mkdir -p "$LOG"

# ETH3D paper sequences (real RGB + depth GT fusion)
ETH3D_SEQS=(boxes dino table_1 table_2 desk_1 desk_2 helmet lamp cables_4 planar_1)

echo "[paper_split] preparing ETH3D images (skip scenes with existing sparse)"
PREP_SEQS=()
for s in "${ETH3D_SEQS[@]}"; do
  if [[ -d "$DATA/eth3d_$s/sparse/0" ]]; then
    echo "[skip] images+COLMAP already ok: eth3d_$s"
  else
    PREP_SEQS+=("$s")
  fi
done
if ((${#PREP_SEQS[@]})); then
  "$PY" scripts/baselines/00_prepare_datasets.py \
    --out_root "$DATA" \
    --eth3d "${PREP_SEQS[@]}" \
    --max_eth3d_frames 60 \
    2>&1 | tee "$LOG/prepare_paper_eth3d.log"
else
  echo "[paper_split] no new ETH3D image prep needed"
fi

echo "[paper_split] COLMAP SfM on eth3d_* missing sparse"
# Only re-COLMAP scenes without sparse/0 (preserve pilot boxes/dino)
NEED_COLMAP=()
for s in "${ETH3D_SEQS[@]}"; do
  scene="$DATA/eth3d_$s"
  if [[ ! -d "$scene/sparse/0" ]]; then
    NEED_COLMAP+=("$scene")
  else
    echo "[skip] COLMAP already ok: eth3d_$s"
  fi
done
if ((${#NEED_COLMAP[@]})); then
  # Temporarily expose only missing scenes to 00b by running per-scene
  for scene in "${NEED_COLMAP[@]}"; do
    bash -c '
      set -uo pipefail
      scene_dir="$1"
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
        --FeatureExtraction.use_gpu 1 \
        --SiftExtraction.max_image_size 3200 \
        --SiftExtraction.max_num_features 8192 || true
      colmap exhaustive_matcher \
        --database_path "$db" \
        --FeatureMatching.use_gpu 1 || true
      colmap mapper \
        --database_path "$db" \
        --image_path "$scene_dir/images" \
        --output_path "$sparse" \
        --Mapper.ba_use_gpu 0 \
        --Mapper.init_min_num_inliers 50 \
        --Mapper.abs_pose_min_num_inliers 15 || echo "[fail] mapper $name"
      best=""; best_n=0
      for m in "$sparse"/*; do
        [[ -d "$m" && ( -f "$m/images.bin" || -f "$m/images.txt" ) ]] || continue
        n=$(python - <<PY
import pycolmap
print(len(pycolmap.Reconstruction("$m").images))
PY
)
        if [[ "$n" -gt "$best_n" ]]; then best_n=$n; best=$m; fi
      done
      if [[ -n "$best" && "$best_n" -ge 8 ]]; then
        mkdir -p "$sparse/0"
        if [[ "$(realpath "$best")" != "$(realpath "$sparse/0")" ]]; then
          cp -a "$best"/* "$sparse/0/"
        fi
        echo "[ok] $name registered=$best_n"
      else
        echo "[fail] no usable model for $name (best_n=$best_n)"
      fi
    ' _ "$scene" 2>&1 | tee -a "$LOG/colmap_paper_eth3d.log"
  done
else
  echo "[paper_split] all ETH3D scenes already have sparse/0"
fi

echo "[paper_split] image undistortion for 2DGS/SuGaR"
for s in "${ETH3D_SEQS[@]}"; do
  scene="$DATA/eth3d_$s"
  if [[ -d "$scene/sparse/0" && ! -d "$scene/undistorted/sparse/0" ]]; then
    mkdir -p "$scene/undistorted"
    colmap image_undistorter \
      --image_path "$scene/images" \
      --input_path "$scene/sparse/0" \
      --output_path "$scene/undistorted" \
      --output_type COLMAP \
      2>&1 | tee -a "$LOG/undistort_$s.log" || echo "[warn] undistort failed $s"
    # COLMAP writes sparse/ under undistorted; ensure sparse/0
    if [[ -d "$scene/undistorted/sparse" && ! -d "$scene/undistorted/sparse/0" ]]; then
      mkdir -p "$scene/undistorted/sparse/0"
      # if files directly in sparse/
      if [[ -f "$scene/undistorted/sparse/images.bin" ]]; then
        cp -a "$scene/undistorted/sparse/"*.bin "$scene/undistorted/sparse/0/" 2>/dev/null || true
      fi
      # or numbered models
      for m in "$scene/undistorted/sparse"/*; do
        [[ -d "$m" && "$(basename "$m")" != "0" ]] || continue
        cp -a "$m"/* "$scene/undistorted/sparse/0/" 2>/dev/null || true
      done
    fi
  fi
done

echo "[paper_split] ETH3D GT meshes (depth fused)"
for s in "${ETH3D_SEQS[@]}"; do
  scene="$DATA/eth3d_$s"
  if [[ -d "$scene/sparse/0" || -d "$scene/undistorted/sparse/0" ]]; then
    if [[ -f "$scene/gt/gt_mesh.ply" ]]; then
      echo "[skip] GT exists eth3d_$s"
      continue
    fi
    "$PY" scripts/baselines/00c_eth3d_gt_mesh.py \
      --scene_dir "$scene" --seq "$s" --max_frames 60 \
      2>&1 | tee "$LOG/gt_eth3d_$s.log"
  else
    echo "[warn] no COLMAP sparse for eth3d_$s — skip GT"
  fi
done

# ScanNet: keep existing scene0000_00; prepare if missing
if [[ ! -f "$DATA/scannet_scene0000_00/gt/gt_mesh.ply" ]]; then
  "$PY" scripts/baselines/00_prepare_datasets.py --out_root "$DATA" --scannet --n_scannet_cams 24
fi

echo "[paper_split] scenes ready:"
ls -d "$DATA"/eth3d_* "$DATA"/scannet_* 2>/dev/null
for s in "$DATA"/eth3d_* "$DATA"/scannet_*; do
  name=$(basename "$s")
  sparse=N; und=N; gt=N
  [[ -d "$s/sparse/0" ]] && sparse=Y
  [[ -d "$s/undistorted/sparse/0" ]] && und=Y
  [[ -f "$s/gt/gt_mesh.ply" ]] && gt=Y
  echo "  $name sparse=$sparse und=$und gt=$gt"
done