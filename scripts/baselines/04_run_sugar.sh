#!/usr/bin/env bash
# Official SuGaR full pipeline (Anttwo/sugar). Absolute paths required.
# SuGaR has no --output_dir; it writes under baselines/sugar/output/<stage>/<scene_name>.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCENE_DIR="$(realpath "${1:?scene_dir}")"
OUT_DIR="$(realpath -m "${2:?out_dir}")"
SCENE_NAME="$(basename "$SCENE_DIR")"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nerf_hyperlapse
# Parent runners (run_paper_split) may prepend vggt-slam to PATH; force this env
# so SuGaR subprocesses that call bare `python` get pytorch3d / 3DGS ops.
export PATH="${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/nerf_hyperlapse/bin:$PATH"
export LD_LIBRARY_PATH="${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/nerf_hyperlapse/lib:${LD_LIBRARY_PATH:-}"
PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/nerf_hyperlapse/bin/python
"$PY" -c "import pytorch3d; from diff_gaussian_rasterization import GaussianRasterizer" \
  || { echo "[sugar] ERROR: nerf_hyperlapse missing pytorch3d/diff_gaussian_rasterization"; exit 1; }

ACTUAL="$SCENE_DIR"
if [[ -d "$SCENE_DIR/undistorted/images" && -d "$SCENE_DIR/undistorted/sparse/0" ]]; then
  ACTUAL="$SCENE_DIR/undistorted"
  echo "[sugar] using undistorted PINHOLE scene: $ACTUAL"
fi

# Unique scene path so SuGaR output folders are named eth3d_boxes / etc., not "undistorted"
mkdir -p "$OUT_DIR"
SCENE_LINK="$OUT_DIR/scene_$SCENE_NAME"
rm -rf "$SCENE_LINK"
mkdir -p "$SCENE_LINK"
ln -sfn "$ACTUAL/images" "$SCENE_LINK/images"
if [[ -d "$ACTUAL/sparse/0" ]]; then
  mkdir -p "$SCENE_LINK/sparse"
  ln -sfn "$ACTUAL/sparse/0" "$SCENE_LINK/sparse/0"
elif [[ -d "$ACTUAL/sparse" ]]; then
  ln -sfn "$ACTUAL/sparse" "$SCENE_LINK/sparse"
fi

BL="$ROOT/baselines/sugar"
cd "$BL"
# Use SuGaR's vendored gaussian_splatting (compatible train.py). Do NOT replace
# it with a newer graphdeco clone — rasterizer return arity differs.
export PYTHONPATH="$BL/gaussian_splatting:${PYTHONPATH:-}"

echo "[sugar] scene=$SCENE_LINK out=$OUT_DIR"
GS_EXTRA=()
VANILLA_CKPT="$BL/output/vanilla_gs/scene_$SCENE_NAME"
if [[ -d "$VANILLA_CKPT/point_cloud" ]]; then
  echo "[sugar] reusing vanilla GS checkpoint: $VANILLA_CKPT"
  GS_EXTRA=(--gs_output_dir "$VANILLA_CKPT")
fi
"$PY" train_full_pipeline.py \
  -s "$SCENE_LINK" \
  -r density \
  --low_poly True \
  --export_obj True \
  --refinement_time short \
  "${GS_EXTRA[@]}" \
  2>&1 | tee "$OUT_DIR/sugar_train.log"

# Official layout only for THIS scene — never fall back to other scenes' meshes.
CAND=""
for d in \
  "$BL/output/refined_mesh/scene_$SCENE_NAME" \
  "$BL/output/coarse_mesh/scene_$SCENE_NAME" \
  "$BL/output/refined_mesh/$SCENE_NAME" \
  "$BL/output/coarse_mesh/$SCENE_NAME"
do
  if [[ -d "$d" ]]; then
    CAND=$(find "$d" -type f \( -name 'sugarfine*.obj' -o -name 'sugarmesh*.ply' -o -name '*.obj' -o -name '*.ply' \) 2>/dev/null | head -5 || true)
    [[ -n "${CAND:-}" ]] && break
  fi
done
echo "[sugar] scene-specific candidates:" $CAND
FIRST=$(echo "$CAND" | head -1)
rm -f "$OUT_DIR/mesh.ply"
if [[ -n "${FIRST:-}" ]]; then
  "$PY" - <<PY
import open3d as o3d
from pathlib import Path
src=Path("""$FIRST""")
mesh=o3d.io.read_triangle_mesh(str(src))
if len(mesh.triangles) == 0:
    raise SystemExit(f"[sugar] empty mesh from {src}")
dst=Path("$OUT_DIR")/"mesh.ply"
o3d.io.write_triangle_mesh(str(dst), mesh)
print("wrote", dst, "tris", len(mesh.triangles), "from", src)
PY
else
  echo "[sugar] ERROR: no mesh for scene_$SCENE_NAME (refusing cross-scene fallback)"
fi
"$PY" - <<PY
import json
from pathlib import Path
out=Path("$OUT_DIR")
mesh=out/"mesh.ply"
(out/"summary.json").write_text(json.dumps({
  "method":"sugar_official",
  "repo":"https://github.com/Anttwo/sugar",
  "scene": "$SCENE_NAME",
  "mesh": str(mesh) if mesh.is_file() else None,
  "ok": mesh.is_file(),
}, indent=2))
PY
[[ -f "$OUT_DIR/mesh.ply" ]] || exit 1
