#!/usr/bin/env bash
# COLMAP SfM + PatchMatch MVS — robust settings for forward-motion GoPro video.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
[[ -f "$ROOT/configs/default.env" ]] && source "$ROOT/configs/default.env"

IMAGES_SRC="${1:-$ROOT/dataset/frames}"
WORK="${2:-$ROOT/outputs/colmap}"
DB="$WORK/database.db"
SPARSE="$WORK/sparse"
DENSE="$WORK/dense"
MAX_IMAGE_SIZE="${MAX_IMAGE_SIZE:-1600}"
PM_MAX_SIZE="${PM_MAX_SIZE:-1200}"
# Use every Nth frame for larger baseline (forward motion needs parallax)
STRIDE="${STRIDE:-2}"
CAMERA_MODEL="${CAMERA_MODEL:-SIMPLE_RADIAL}"

# shellcheck disable=SC1091
source "$ROOT/scripts/_env.sh"

IMAGES="$WORK/images_stride"
rm -rf "$IMAGES" "$SPARSE" "$DENSE" "$WORK/sparse_best"
mkdir -p "$IMAGES" "$SPARSE" "$DENSE"

echo "[2/5] Building stride-${STRIDE} image set from $IMAGES_SRC …"
python - <<PY
from pathlib import Path
import shutil
src = Path(r"$IMAGES_SRC")
dst = Path(r"$IMAGES")
files = sorted(src.glob("frame_*.jpg"))
keep = files[::int("$STRIDE")]
for f in keep:
    shutil.copy2(f, dst / f.name)
print(f"kept {len(keep)} / {len(files)} frames")
PY

rm -f "$DB"

echo "[2/5] Feature extraction (SIFT, GPU, camera=$CAMERA_MODEL)…"
colmap feature_extractor \
  --database_path "$DB" \
  --image_path "$IMAGES" \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_model "$CAMERA_MODEL" \
  --FeatureExtraction.use_gpu 1 \
  --SiftExtraction.max_image_size "$MAX_IMAGE_SIZE" \
  --SiftExtraction.max_num_features 8192

echo "[2/5] Sequential matching…"
colmap sequential_matcher \
  --database_path "$DB" \
  --FeatureMatching.use_gpu 1 \
  --SequentialMatching.overlap 20 \
  --SequentialMatching.quadratic_overlap 1 \
  --SequentialMatching.loop_detection 0

echo "[2/5] Incremental SfM mapper (permissive for forward motion)…"
colmap mapper \
  --database_path "$DB" \
  --image_path "$IMAGES" \
  --output_path "$SPARSE" \
  --Mapper.ba_use_gpu 1 \
  --Mapper.init_min_num_inliers 30 \
  --Mapper.init_min_tri_angle 2 \
  --Mapper.abs_pose_min_num_inliers 15 \
  --Mapper.abs_pose_min_inlier_ratio 0.15 \
  --Mapper.filter_min_tri_angle 0.5 \
  --Mapper.tri_min_angle 0.5 \
  --Mapper.min_num_matches 15

MODEL=$(
  python - <<PY
import os, glob
root = r"$SPARSE"
best, nbest = None, -1
for c in sorted(glob.glob(os.path.join(root, "*"))):
    p = os.path.join(c, "images.bin")
    if os.path.isfile(p) and os.path.getsize(p) > nbest:
        best, nbest = c, os.path.getsize(p)
print(best or "")
PY
)
if [[ -z "$MODEL" || ! -d "$MODEL" ]]; then
  echo "ERROR: no sparse model produced"
  ls -la "$SPARSE" || true
  exit 1
fi

python - <<PY
import pycolmap
r = pycolmap.Reconstruction(r"$MODEL")
print(f"Using sparse model: $MODEL")
print(f"  registered={r.num_reg_images()} points3D={r.num_points3D()}")
if r.num_reg_images() < 20:
    raise SystemExit("SfM too weak (<20 cameras) — abort before MVS")
PY

rm -rf "$WORK/sparse_best"
cp -a "$MODEL" "$WORK/sparse_best"

echo "[3/5] Image undistortion for MVS…"
colmap image_undistorter \
  --image_path "$IMAGES" \
  --input_path "$WORK/sparse_best" \
  --output_path "$DENSE" \
  --output_type COLMAP \
  --max_image_size "$MAX_IMAGE_SIZE"

echo "[3/5] Patch-match stereo (CUDA)…"
colmap patch_match_stereo \
  --workspace_path "$DENSE" \
  --workspace_format COLMAP \
  --PatchMatchStereo.geom_consistency true \
  --PatchMatchStereo.max_image_size "$PM_MAX_SIZE" \
  --PatchMatchStereo.window_radius 5 \
  --PatchMatchStereo.num_samples 15 \
  --PatchMatchStereo.num_iterations 5

echo "[3/5] Stereo fusion → dense point cloud…"
colmap stereo_fusion \
  --workspace_path "$DENSE" \
  --workspace_format COLMAP \
  --input_type geometric \
  --output_path "$DENSE/fused.ply" \
  --StereoFusion.min_num_pixels 3 \
  --StereoFusion.max_reproj_error 3 \
  --StereoFusion.max_depth_error 0.02 \
  --StereoFusion.max_normal_error 15

echo "Dense cloud: $DENSE/fused.ply"
ls -lh "$DENSE/fused.ply"
python - <<PY
import open3d as o3d
p = o3d.io.read_point_cloud(r"$DENSE/fused.ply")
print(f"fused points: {len(p.points)}")
if len(p.points) < 5000:
    raise SystemExit("Dense cloud too small")
PY
