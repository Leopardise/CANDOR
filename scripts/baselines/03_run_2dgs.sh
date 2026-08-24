#!/usr/bin/env bash
# Train official 2DGS + extract mesh. Paths must be absolute (script cds into repo).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCENE_DIR="$(realpath "${1:?scene_dir}")"
OUT_DIR="$(realpath -m "${2:?out_dir}")"
ITERS="${3:-7000}"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nerf_hyperlapse
# Parent runners may prepend vggt-slam; force nerf_hyperlapse for bare `python` children
export PATH="${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/nerf_hyperlapse/bin:$PATH"
# Prefer conda libstdc++ (fixes CXXABI / mediapy / sqlite3 issues)
export LD_LIBRARY_PATH="${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/nerf_hyperlapse/lib:${LD_LIBRARY_PATH:-}"
PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/nerf_hyperlapse/bin/python

# If scene has undistorted/ (PINHOLE), use it — required for ETH3D SIMPLE_RADIAL
if [[ -d "$SCENE_DIR/undistorted/images" && -d "$SCENE_DIR/undistorted/sparse/0" ]]; then
  SCENE_DIR="$SCENE_DIR/undistorted"
  echo "[2dgs] using undistorted PINHOLE scene: $SCENE_DIR"
fi

BL="$ROOT/baselines/2d-gaussian-splatting"
mkdir -p "$OUT_DIR"
cd "$BL"

echo "[2dgs] scene=$SCENE_DIR out=$OUT_DIR iters=$ITERS"
# Unique GUI port per job so parallel runs don't collide
PORT="${PORT:-$((6009 + RANDOM % 1000))}"
# Disable TB depth colormap path issues; still save at end via patched train.py
"$PY" train.py -s "$SCENE_DIR" -m "$OUT_DIR/model" --iterations "$ITERS" --port "$PORT" \
  --test_iterations "$ITERS" --save_iterations "$ITERS"
if [[ -d "$OUT_DIR/model/point_cloud" ]]; then
  "$PY" render.py -m "$OUT_DIR/model" -s "$SCENE_DIR" --skip_test --skip_train --mesh_res 512 --depth_ratio 0 \
    || echo "[2dgs] render/mesh extract warning (will try find)"
else
  echo "[2dgs] ERROR: no point_cloud checkpoint under $OUT_DIR/model"
fi

FUSE=$(find "$OUT_DIR" -name 'fuse*.ply' | head -1 || true)
MESH_OK=0
if [[ -n "${FUSE:-}" ]]; then
  cp -f "$FUSE" "$OUT_DIR/mesh.ply"
  MESH_OK=1
else
  # Prefer largest triangle mesh; ignore point-only PLYs
  while IFS= read -r cand; do
    [[ -z "$cand" ]] && continue
    ok=$("$PY" - <<PY
import open3d as o3d
m=o3d.io.read_triangle_mesh("""$cand""")
print(1 if len(m.triangles)>0 else 0)
PY
)
    if [[ "$ok" == "1" ]]; then
      cp -f "$cand" "$OUT_DIR/mesh.ply"
      MESH_OK=1
      break
    fi
  done < <(find "$OUT_DIR" -name '*.ply' -printf '%s %p\n' | sort -nr | awk '{print substr($0, index($0,$2))}')
fi
if [[ "$MESH_OK" != "1" ]]; then
  echo "[2dgs] WARNING: no triangle mesh found"
  rm -f "$OUT_DIR/mesh.ply"
fi
"$PY" - <<PY
import json
from pathlib import Path
import open3d as o3d
out=Path("$OUT_DIR")
mesh=out/"mesh.ply"
n_tris=0
if mesh.is_file():
    m=o3d.io.read_triangle_mesh(str(mesh))
    n_tris=len(m.triangles)
    if n_tris==0:
        mesh.unlink(missing_ok=True)
(out/"summary.json").write_text(json.dumps({
  "method":"2dgs_official",
  "repo":"https://github.com/hbb1/2d-gaussian-splatting",
  "scene": Path("$SCENE_DIR").name,
  "iterations": int("$ITERS"),
  "mesh": str(mesh) if mesh.is_file() else None,
  "n_triangles": n_tris,
}, indent=2))
print("2DGS done", out, "mesh", mesh.is_file(), "tris", n_tris)
PY
