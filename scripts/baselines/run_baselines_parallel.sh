#!/usr/bin/env bash
# Parallel bake: max GPU utilization with independent official baselines.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"

DATA="$ROOT/outputs/baselines_compare/datasets"
METH="$ROOT/outputs/baselines_compare/methods"
LOG="$ROOT/outputs/baselines_compare/parallel_logs"
mkdir -p "$LOG" "$METH"/{2dgs,sugar,triposr_generative,ours_contact_cert}
chmod +x scripts/baselines/*.sh

VGGT_PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python
export CUDA_VISIBLE_DEVICES=0

SCENES=(eth3d_boxes scannet_scene0000_00 eth3d_dino)
PIDS=()

launch() {
  local name="$1"; shift
  echo "[launch] $name -> $LOG/${name}.log"
  nohup bash -c "$*" > "$LOG/${name}.log" 2>&1 &
  PIDS+=($!)
  echo "  pid $!"
}

echo "===== PARALLEL WAVE 1: TripoSR (all) + 2DGS (all) + ours remaining ====="

# TripoSR — fast, all scenes
for s in "${SCENES[@]}"; do
  [[ -d "$DATA/$s/images" ]] || continue
  if [[ -f "$METH/triposr_generative/$s/mesh.ply" ]]; then
    echo "skip triposr $s (exists)"
    continue
  fi
  launch "triposr_$s" "bash scripts/baselines/05_run_triposr.sh '$DATA/$s' '$METH/triposr_generative/$s'"
done

# 2DGS — all scenes in parallel (official, 5k iters)
for s in "${SCENES[@]}"; do
  [[ -d "$DATA/$s/sparse/0" ]] || continue
  if [[ -f "$METH/2dgs/$s/mesh.ply" ]]; then
    echo "skip 2dgs $s (exists)"
    continue
  fi
  launch "2dgs_$s" "bash scripts/baselines/03_run_2dgs.sh '$DATA/$s' '$METH/2dgs/$s' 5000"
done

# ours eth3d_dino if missing (boxes+scannet already have mesh)
if [[ ! -f "$METH/ours_contact_cert/eth3d_dino/mesh.ply" ]]; then
  launch "ours_eth3d_dino" "source $(conda info --base)/etc/profile.d/conda.sh && conda activate vggt-slam && rm -rf '$METH/ours_contact_cert/eth3d_dino/dense' && $VGGT_PY scripts/baselines/02_run_ours.py --scene_dir '$DATA/eth3d_dino' --out_dir '$METH/ours_contact_cert/eth3d_dino'"
fi

echo "Wave-1 PIDs: ${PIDS[*]}"
echo "Waiting for wave-1 (2DGS + TripoSR + ours_dino)..."
fail=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    echo "[warn] pid $pid failed"
    fail=1
  fi
done

echo "===== PARALLEL WAVE 2: SuGaR (sequential-ish, 2 at a time) ====="
PIDS=()
running=0
for s in "${SCENES[@]}"; do
  [[ -d "$DATA/$s/sparse/0" ]] || continue
  if [[ -f "$METH/sugar/$s/mesh.ply" ]]; then
    echo "skip sugar $s (exists)"
    continue
  fi
  launch "sugar_$s" "bash scripts/baselines/04_run_sugar.sh '$DATA/$s' '$METH/sugar/$s'"
  running=$((running+1))
  # keep at most 2 SuGaR jobs (VRAM hungry)
  if [[ $running -ge 2 ]]; then
    wait -n 2>/dev/null || wait
    running=$((running-1))
  fi
done
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

echo "===== Collect compare/ ====="
conda activate vggt-slam
$VGGT_PY scripts/baselines/06_collect_compare.py --root "$ROOT/outputs/baselines_compare"
echo PARALLEL_ALL_DONE
nvidia-smi
ls -la "$ROOT/outputs/baselines_compare/compare"/*/ 2>/dev/null | head -80
