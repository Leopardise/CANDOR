#!/usr/bin/env bash
# Re-run baselines with absolute paths; official repos only.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"
chmod +x scripts/baselines/*.sh

DATA="$ROOT/outputs/baselines_compare/datasets"
METH="$ROOT/outputs/baselines_compare/methods"
VGGT_PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python

echo "===== Redo ScanNet ours (visible-only, no GT dump) ====="
conda activate vggt-slam
"$VGGT_PY" scripts/baselines/02b_run_ours_scannet_visible.py

# Prefer eth3d_boxes (full 36-view COLMAP) then scannet then dino
SCENES=(eth3d_boxes scannet_scene0000_00 eth3d_dino)
for scene in "${SCENES[@]}"; do
  S="$DATA/$scene"
  [[ -d "$S/sparse/0" ]] || continue
  echo "########## BASELINES $scene ##########"

  if [[ "$scene" != scannet_scene0000_00 ]]; then
    echo "--- ours (COLMAP MVS) ---"
    conda activate vggt-slam
    rm -rf "$METH/ours_contact_cert/$scene/dense"
    "$VGGT_PY" scripts/baselines/02_run_ours.py --scene_dir "$S" --out_dir "$METH/ours_contact_cert/$scene" \
      || echo "fail_ours_$scene"
  fi

  echo "--- 2DGS official ---"
  bash scripts/baselines/03_run_2dgs.sh "$S" "$METH/2dgs/$scene" 5000 || echo "fail_2dgs_$scene"

  echo "--- TripoSR official ---"
  bash scripts/baselines/05_run_triposr.sh "$S" "$METH/triposr_generative/$scene" || echo "fail_tripo_$scene"

  echo "--- SuGaR official ---"
  bash scripts/baselines/04_run_sugar.sh "$S" "$METH/sugar/$scene" || echo "fail_sugar_$scene"
done

conda activate vggt-slam
"$VGGT_PY" scripts/baselines/06_collect_compare.py --root "$ROOT/outputs/baselines_compare"
echo ALL_DONE_FIXED
ls -la "$ROOT/outputs/baselines_compare/compare" || true
