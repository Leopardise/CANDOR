#!/usr/bin/env bash
# Portable full E0 runner: ETH3D (gated) + ScanNet×30 + Replica×11.
# - Resumable / skip-if-mesh-exists
# - Single-GPU saturated (one heavy method at a time; 4090 24GB)
# - Transferable: ROOT-relative, SCENE_QUEUE + DONE state under outputs/
#
# Usage (nohup):
#   nohup bash scripts/baselines/run_full_e0_portable.sh \
#     > outputs/baselines_compare/parallel_logs/full_e0_portable.log 2>&1 &
#
# Move to another server:
#   rsync -aP outputs/baselines_compare/ scripts/baselines/ contact_cert/ baselines/ \
#     newhost:/path/real2sim/
#   then re-run this script (skips finished meshes).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} 2>/dev/null || true

DATA="$ROOT/outputs/baselines_compare/datasets"
METH="$ROOT/outputs/baselines_compare/methods"
LOG="$ROOT/outputs/baselines_compare/parallel_logs"
STATE="$ROOT/outputs/baselines_compare/FULL_E0_STATE"
QUEUE="$STATE/SCENE_QUEUE.txt"
DONE="$STATE/DONE.txt"
mkdir -p "$LOG" "$STATE" \
  "$METH"/{ours_contact_cert,2dgs,sugar,triposr_generative}

VGGT_PY="${VGGT_PY:-${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python}"
NERF_BIN="${NERF_BIN:-${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/nerf_hyperlapse/bin}"
export PATH="$NERF_BIN:${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# Prefer full GPU for pytorch training
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MIN_REG=12
ITERS_2DGS="${ITERS_2DGS:-7000}"

has_mesh() {
  local f="$1/mesh.ply"
  [[ -f "$f" ]] && [[ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -gt 1000 ]]
}

mark_done() {
  echo "$1" >> "$DONE"
}

is_done_line() {
  [[ -f "$DONE" ]] && grep -qxF "$1" "$DONE"
}

# Build / refresh queue (idempotent)
build_queue() {
  local tmp
  tmp="$(mktemp)"
  # ETH3D with usable COLMAP
  for S in "$DATA"/eth3d_*; do
    [[ -d "$S" ]] || continue
    local s sparse n
    s="$(basename "$S")"
    sparse="$S/sparse/0"
    [[ -d "$sparse" ]] || continue
    n=$("$VGGT_PY" - <<PY
import pycolmap
print(len(pycolmap.Reconstruction(r"$sparse").images))
PY
) || n=0
    if [[ "${n:-0}" -ge "$MIN_REG" ]]; then
      echo "$s" >> "$tmp"
    else
      echo "[queue-skip] $s registered=$n <$MIN_REG" | tee -a "$LOG/full_e0_portable.log"
    fi
  done
  # ScanNet prepared renders
  for S in "$DATA"/scannet_*; do
    [[ -d "$S/gt" ]] || continue
    [[ -f "$S/gt/gt_mesh.ply" ]] || continue
    echo "$(basename "$S")" >> "$tmp"
  done
  # Replica prepared renders
  for S in "$DATA"/replica_*; do
    [[ -d "$S/gt" ]] || continue
    [[ -f "$S/gt/gt_mesh.ply" ]] || continue
    echo "$(basename "$S")" >> "$tmp"
  done
  sort -u "$tmp" > "$QUEUE"
  rm -f "$tmp"
  echo "[queue] $(wc -l < "$QUEUE") scenes -> $QUEUE"
}

# If GH200 handles ours+TripoSR for scannet/replica (SSHFS to mojito), skip those here.
GH200_OFFLOAD_GT="${GH200_OFFLOAD_GT:-1}"

run_ours() {
  local s="$1" S="$DATA/$s" O="$METH/ours_contact_cert/$s"
  if [[ "$GH200_OFFLOAD_GT" == "1" && ( "$s" == scannet_* || "$s" == replica_* ) ]]; then
    echo "===== OURS $s DEFER→GH200 ====="; return 0
  fi
  has_mesh "$O" && { echo "===== OURS $s SKIP ====="; return 0; }
  echo "===== OURS $s $(date -Is) ====="
  if [[ "$s" == scannet_* || "$s" == replica_* ]]; then
    "$VGGT_PY" scripts/baselines/02_run_ours_gt_visible.py \
      --scene_dir "$S" --out_dir "$O" \
      2>&1 | tee "$LOG/ours_$s.log" || return 1
  else
    "$VGGT_PY" scripts/baselines/02_run_ours.py \
      --scene_dir "$S" --out_dir "$O" \
      2>&1 | tee "$LOG/ours_$s.log" || return 1
  fi
}

run_2dgs() {
  local s="$1" S="$DATA/$s" O="$METH/2dgs/$s"
  has_mesh "$O" && { echo "===== 2DGS $s SKIP ====="; return 0; }
  echo "===== 2DGS $s $(date -Is) ====="
  bash scripts/baselines/03_run_2dgs.sh "$S" "$O" "$ITERS_2DGS" \
    2>&1 | tee "$LOG/2dgs_$s.log" || return 1
}

run_triposr() {
  local s="$1" S="$DATA/$s" O="$METH/triposr_generative/$s"
  if [[ "$GH200_OFFLOAD_GT" == "1" && ( "$s" == scannet_* || "$s" == replica_* ) ]]; then
    echo "===== TripoSR $s DEFER→GH200 ====="; return 0
  fi
  has_mesh "$O" && { echo "===== TripoSR $s SKIP ====="; return 0; }
  echo "===== TripoSR $s $(date -Is) ====="
  bash scripts/baselines/05_run_triposr.sh "$S" "$O" \
    2>&1 | tee "$LOG/triposr_$s.log" || return 1
}

run_sugar() {
  local s="$1" S="$DATA/$s" O="$METH/sugar/$s"
  has_mesh "$O" && { echo "===== SuGaR $s SKIP ====="; return 0; }
  echo "===== SuGaR $s $(date -Is) ====="
  bash scripts/baselines/04_run_sugar.sh "$S" "$O" \
    2>&1 | tee "$LOG/sugar_$s.log" || return 1
}

run_scene() {
  local s="$1"
  local key="ALL:$s"
  local need_ours=1 need_tri=1
  if [[ "$GH200_OFFLOAD_GT" == "1" && ( "$s" == scannet_* || "$s" == replica_* ) ]]; then
    need_ours=0; need_tri=0
  fi
  if is_done_line "$key" && has_mesh "$METH/2dgs/$s" && has_mesh "$METH/sugar/$s"; then
    if [[ "$need_ours" == "0" || -f "$METH/ours_contact_cert/$s/mesh.ply" ]] \
       && [[ "$need_tri" == "0" || -f "$METH/triposr_generative/$s/mesh.ply" ]]; then
      echo "===== SCENE $s FULLY DONE SKIP ====="
      return 0
    fi
  fi
  echo "########## SCENE $s $(date -Is) ##########"
  run_ours "$s" || echo "[warn] ours $s"
  run_2dgs "$s" || echo "[warn] 2dgs $s"
  run_triposr "$s" || echo "[warn] triposr $s"
  run_sugar "$s" || echo "[warn] sugar $s"
  if has_mesh "$METH/2dgs/$s" && has_mesh "$METH/sugar/$s"; then
    if { [[ "$need_ours" == "0" ]] || has_mesh "$METH/ours_contact_cert/$s"; } \
       && { [[ "$need_tri" == "0" ]] || has_mesh "$METH/triposr_generative/$s"; }; then
      mark_done "$key"
    fi
  fi
}

echo "[full_e0] ROOT=$ROOT GPU=$CUDA_VISIBLE_DEVICES $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv,noheader || true

# Wait if another heavy job holds the GPU (optional)
if [[ "${WAIT_FOR_GPU:-1}" == "1" ]]; then
  while pgrep -f 'run_fillin_missing|train_full_pipeline|04_run_sugar|03_run_2dgs.sh' >/dev/null 2>&1; do
    # allow ourselves
    if pgrep -f 'run_full_e0_portable' >/dev/null; then
      :
    fi
    # If fillin is the only blocker, wait
    if pgrep -f 'run_fillin_missing|train_full_pipeline' >/dev/null 2>&1; then
      echo "[full_e0] waiting for fillin/sugar GPU job... $(date -Is)"
      sleep 120
    else
      break
    fi
  done
fi

build_queue
mapfile -t SCENES < "$QUEUE"
echo "[full_e0] running ${#SCENES[@]} scenes"

for s in "${SCENES[@]}"; do
  run_scene "$s"
done

echo "[full_e0] collect $(date -Is)"
"$VGGT_PY" scripts/baselines/06_collect_compare.py --root "$ROOT/outputs/baselines_compare" \
  2>&1 | tee "$LOG/collect_full_e0.log" || true
echo "[full_e0] DONE $(date -Is) — TABLE: outputs/baselines_compare/compare/TABLE.md"
