#!/usr/bin/env bash
# 2D Gaussian Splatting (https://github.com/hbb1/2d-gaussian-splatting), official train + TSDF mesh extraction.
# Env: CANDOR_2DGS_ROOT, CANDOR_2DGS_PYTHON, CANDOR_2DGS_ITERS (default 30000, the official default),
#      CANDOR_2DGS_DEPTH_RATIO (set by the pipeline: 1 for tabletop scenes, 0 for rooms, as 2DGS documents).
source "$(dirname "$0")/_common.sh"
ROOT="${CANDOR_2DGS_ROOT:-$REPO_ROOT/baselines/repos/2d-gaussian-splatting}"
PY="${CANDOR_2DGS_PYTHON:-python}"
ITERS="${CANDOR_2DGS_ITERS:-30000}"
RATIO="${CANDOR_2DGS_DEPTH_RATIO:-0}"
log "2dgs root=$ROOT iters=$ITERS depth_ratio=$RATIO"
cd "$ROOT"
"$PY" train.py -s "$DATA" -m "$OUT/model" --iterations "$ITERS" --save_iterations "$ITERS" \
  --test_iterations "$ITERS" --depth_ratio "$RATIO" --port "$((6009 + RANDOM % 1000))"
"$PY" render.py -s "$DATA" -m "$OUT/model" --iteration "$ITERS" --skip_train --skip_test --depth_ratio "$RATIO"
MESH_DIR="$OUT/model/train/ours_$ITERS"
if [[ -f "$MESH_DIR/fuse_post.ply" ]]; then
  cp "$MESH_DIR/fuse_post.ply" "$OUT/raw_mesh.ply"
elif [[ -f "$MESH_DIR/fuse.ply" ]]; then
  cp "$MESH_DIR/fuse.ply" "$OUT/raw_mesh.ply"
else
  echo "no fused mesh in $MESH_DIR" >&2
  exit 1
fi
log "2dgs done: $OUT/raw_mesh.ply"
