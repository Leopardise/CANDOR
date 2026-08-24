#!/usr/bin/env bash
# Run ours / 2DGS / TripoSR / SuGaR on the quality-gated paper split.
# Skips scenes with failed COLMAP (<12 registered) and skips methods that
# already have mesh.ply.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
DATA="$ROOT/outputs/baselines_compare/datasets"
METH="$ROOT/outputs/baselines_compare/methods"
LOG="$ROOT/outputs/baselines_compare/parallel_logs"
mkdir -p "$LOG" "$METH"/{ours_contact_cert,2dgs,sugar,triposr_generative}
chmod +x scripts/baselines/*.sh

VGGT_PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python
# Ensure COLMAP / related CLIs from the env are on PATH (python absolute path alone is not enough)
export PATH="${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin:$PATH"
MIN_REG=12

# Fixed reviewer-facing list (see experiments/paper/PAPER_SPLIT.md)
# Core (COLMAP≥12 proven) + expansion candidates (skipped until sparse/0 + gate).
CANDIDATES=(
  eth3d_boxes eth3d_dino eth3d_table_1 eth3d_desk_1
  eth3d_helmet eth3d_lamp eth3d_planar_1
  eth3d_buddha eth3d_table_5 eth3d_table_6 eth3d_cables_5
  eth3d_drone eth3d_large_loop_2 eth3d_large_loop_3
  eth3d_scale_change eth3d_foreground_occlusion eth3d_reflective_2
  scannet_scene0000_00
)

SCENES=()
for s in "${CANDIDATES[@]}"; do
  S="$DATA/$s"
  [[ -d "$S" ]] || { echo "[skip] missing dataset $s"; continue; }
  if [[ "$s" == eth3d_* ]]; then
    sparse="$S/sparse/0"
    [[ -d "$sparse" ]] || { echo "[skip] $s no sparse/0"; continue; }
    n=$("$VGGT_PY" - <<PY
import pycolmap
print(len(pycolmap.Reconstruction("$sparse").images))
PY
)
    if [[ "$n" -lt "$MIN_REG" ]]; then
      echo "[skip] $s registered=$n < $MIN_REG"
      continue
    fi
    echo "[keep] $s registered=$n"
  else
    echo "[keep] $s (scannet)"
  fi
  SCENES+=("$s")
done

echo "[paper_run] scenes: ${SCENES[*]}"

has_mesh() { [[ -f "$1/mesh.ply" ]] && [[ "$(stat -c%s "$1/mesh.ply" 2>/dev/null || echo 0)" -gt 1000 ]]; }

for s in "${SCENES[@]}"; do
  S="$DATA/$s"

  if has_mesh "$METH/ours_contact_cert/$s"; then
    echo "===== OURS $s SKIP (mesh exists) ====="
  else
    echo "===== OURS $s ====="
    if [[ "$s" == scannet_* ]]; then
      "$VGGT_PY" scripts/baselines/02b_run_ours_scannet_visible.py 2>&1 | tee "$LOG/ours_$s.log" || \
        "$VGGT_PY" scripts/baselines/02_run_ours.py --scene_dir "$S" --out_dir "$METH/ours_contact_cert/$s" \
          2>&1 | tee "$LOG/ours_$s.log" || echo "[warn] ours failed $s"
    else
      "$VGGT_PY" scripts/baselines/02_run_ours.py --scene_dir "$S" --out_dir "$METH/ours_contact_cert/$s" \
        2>&1 | tee "$LOG/ours_$s.log" || echo "[warn] ours failed $s"
    fi
  fi

  if has_mesh "$METH/2dgs/$s"; then
    echo "===== 2DGS $s SKIP ====="
  else
    echo "===== 2DGS $s ====="
    bash scripts/baselines/03_run_2dgs.sh "$S" "$METH/2dgs/$s" 7000 2>&1 | tee "$LOG/2dgs_$s.log" || echo "[warn] 2dgs failed $s"
  fi

  if has_mesh "$METH/triposr_generative/$s"; then
    echo "===== TripoSR $s SKIP ====="
  else
    echo "===== TripoSR $s ====="
    bash scripts/baselines/05_run_triposr.sh "$S" "$METH/triposr_generative/$s" 2>&1 | tee "$LOG/triposr_$s.log" || echo "[warn] triposr failed $s"
  fi

  if has_mesh "$METH/sugar/$s"; then
    echo "===== SuGaR $s SKIP ====="
  else
    echo "===== SuGaR $s ====="
    bash scripts/baselines/04_run_sugar.sh "$S" "$METH/sugar/$s" 2>&1 | tee "$LOG/sugar_$s.log" || echo "[warn] sugar failed $s"
  fi
done

"$VGGT_PY" scripts/baselines/06_collect_compare.py --root "$ROOT/outputs/baselines_compare"
echo "[paper_run] done — see outputs/baselines_compare/compare/TABLE.md"
