#!/usr/bin/env bash
# GH200 worker: ours + TripoSR on mounted mojito tree (results write directly to mojito).
# Parallelize to fill GH200 VRAM. Skip scenes that already have mesh.ply on mojito.
#
# Env:
#   MNT=~/mnt/mojito_real2sim
#   PY= path to aarch64 python with torch+open3d
#   MAX_PARALLEL_OURS=4
#   MAX_PARALLEL_TRIPOSR=2
set -uo pipefail
MNT="${MNT:-$HOME/mnt/mojito_real2sim}"
ROOT="$MNT"
DATA="$ROOT/outputs/baselines_compare/datasets"
METH="$ROOT/outputs/baselines_compare/methods"
LOG="$ROOT/outputs/baselines_compare/parallel_logs/gh200"
STATE="$ROOT/outputs/baselines_compare/FULL_E0_STATE"
mkdir -p "$LOG" "$METH"/{ours_contact_cert,triposr_generative} "$STATE"

PY="${PY:-$HOME/rs3/envs/real2sim_gh311/bin/python}"
# CUDA libs for torch installed with --no-deps (nvidia-* from sam3 symlink)
_SITE="$(cd "$(dirname "$PY")/.." && pwd)/lib/python3.11/site-packages"
if [[ -d "$_SITE/nvidia" ]]; then
  for _d in "$_SITE"/nvidia/*/lib; do
    [[ -d "$_d" ]] && LD_LIBRARY_PATH="$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  done
  export LD_LIBRARY_PATH
fi
unset _SITE _d
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PATH="$(dirname "$PY"):$PATH"

MAX_PARALLEL_OURS="${MAX_PARALLEL_OURS:-6}"
MAX_PARALLEL_TRIPOSR="${MAX_PARALLEL_TRIPOSR:-3}"

has_mesh() {
  local f="$1/mesh.ply"
  [[ -f "$f" ]] && [[ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -gt 1000 ]]
}

echo "[gh200] $(date -Is) MNT=$MNT PY=$PY"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true
[[ -d "$DATA" ]] || { echo "ERROR: mount missing $DATA"; exit 1; }

# Scene list: scannet_* + replica_* (+ optional eth3d if GH200_ETH3D=1)
mapfile -t SCENES < <(
  {
    ls -d "$DATA"/scannet_* "$DATA"/replica_* 2>/dev/null
    if [[ "${GH200_ETH3D:-0}" == "1" ]]; then ls -d "$DATA"/eth3d_* 2>/dev/null; fi
  } | xargs -n1 basename | sort -u
)
echo "[gh200] scenes=${#SCENES[@]}"

run_ours() {
  local s="$1"
  local O="$METH/ours_contact_cert/$s"
  has_mesh "$O" && { echo "SKIP ours $s"; return 0; }
  echo "===== OURS $s $(date -Is) ====="
  if [[ "$s" == scannet_* || "$s" == replica_* ]]; then
    "$PY" "$ROOT/scripts/baselines/02_run_ours_gt_visible.py" \
      --scene_dir "$DATA/$s" --out_dir "$O" \
      >"$LOG/ours_$s.log" 2>&1 || echo "[warn] ours $s"
  else
    # ETH3D classical path (needs colmap/open3d deps)
    "$PY" "$ROOT/scripts/baselines/02_run_ours.py" \
      --scene_dir "$DATA/$s" --out_dir "$O" \
      >"$LOG/ours_$s.log" 2>&1 || echo "[warn] ours $s"
  fi
}

run_triposr() {
  local s="$1"
  local O="$METH/triposr_generative/$s"
  has_mesh "$O" && { echo "SKIP triposr $s"; return 0; }
  echo "===== TripoSR $s $(date -Is) ====="
  # Prefer local wrapper if present; else python entry
  if [[ -x "$ROOT/scripts/baselines/05_run_triposr.sh" ]]; then
    # force python from our aarch64 env
    PATH="$(dirname "$PY"):$PATH" \
      PY="$PY" REAL2SIM_PY="$PY" \
      bash "$ROOT/scripts/baselines/05_run_triposr.sh" "$DATA/$s" "$O" \
      >"$LOG/triposr_$s.log" 2>&1 || echo "[warn] triposr $s"
  else
    echo "[warn] missing 05_run_triposr.sh"
  fi
}

# --- Phase A: ours in parallel ---
echo "[gh200] phase A ours parallel=$MAX_PARALLEL_OURS"
pids=()
for s in "${SCENES[@]}"; do
  while (( ${#pids[@]} >= MAX_PARALLEL_OURS )); do
    new=()
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then new+=("$pid"); fi
    done
    pids=("${new[@]}")
    (( ${#pids[@]} >= MAX_PARALLEL_OURS )) && sleep 5
  done
  run_ours "$s" &
  pids+=($!)
done
wait

# --- Phase B: TripoSR in parallel ---
echo "[gh200] phase B triposr parallel=$MAX_PARALLEL_TRIPOSR"
pids=()
for s in "${SCENES[@]}"; do
  while (( ${#pids[@]} >= MAX_PARALLEL_TRIPOSR )); do
    new=()
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then new+=("$pid"); fi
    done
    pids=("${new[@]}")
    (( ${#pids[@]} >= MAX_PARALLEL_TRIPOSR )) && sleep 5
  done
  run_triposr "$s" &
  pids+=($!)
done
wait

echo "[gh200] DONE $(date -Is) — results already on mojito via SSHFS"
echo gh200_done "$(date -Is)" >> "$STATE/GH200_DONE.txt"
