#!/usr/bin/env bash
# Master: prepare data → ours → 2DGS → SuGaR → TripoSR → collect PLYs.
set -uo pipefail
# note: do not use -e; continue across method failures
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vggt-slam

OUT="$ROOT/outputs/baselines_compare"
DATA="$OUT/datasets"
METH="$OUT/methods"
mkdir -p "$DATA" "$METH"
chmod +x scripts/baselines/*.sh

echo "########## [0] Install baselines ##########"
bash scripts/baselines/01_install_baselines.sh || echo "[warn] install had errors"

echo "########## [1] Prepare datasets ##########"
python scripts/baselines/00_prepare_datasets.py --scannet --eth3d dino boxes --max_eth3d_frames 36 --n_scannet_cams 20
bash scripts/baselines/00b_colmap_eth3d.sh "$DATA" || echo "[warn] eth3d colmap issues"

SCENES=()
for d in "$DATA"/*; do
  [[ -d "$d" ]] || continue
  if [[ ! -d "$d/sparse/0" ]]; then
    first=$(find "$d/sparse" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -1 || true)
    if [[ -n "${first:-}" ]]; then
      mkdir -p "$d/sparse/0"
      cp -a "$first"/* "$d/sparse/0/" || true
    fi
  fi
  if [[ -f "$d/sparse/0/images.bin" || -f "$d/sparse/0/images.txt" ]]; then
    SCENES+=("$(basename "$d")")
  fi
done
echo "Scenes: ${SCENES[*]}"

for scene in "${SCENES[@]}"; do
  echo "########## Scene $scene ##########"
  SDIR="$DATA/$scene"

  echo "--- ours ---"
  python scripts/baselines/02_run_ours.py \
    --scene_dir "$SDIR" \
    --out_dir "$METH/ours_contact_cert/$scene" || echo "[warn] ours failed $scene"

  echo "--- 2DGS ---"
  bash scripts/baselines/03_run_2dgs.sh "$SDIR" "$METH/2dgs/$scene" 7000 \
    || echo "[warn] 2dgs failed $scene"

  echo "--- SuGaR ---"
  bash scripts/baselines/04_run_sugar.sh "$SDIR" "$METH/sugar/$scene" \
    || echo "[warn] sugar failed $scene"

  echo "--- TripoSR ---"
  bash scripts/baselines/05_run_triposr.sh "$SDIR" "$METH/triposr_generative/$scene" \
    || echo "[warn] triposr failed $scene"
done

echo "########## Collect compare/ ##########"
python scripts/baselines/06_collect_compare.py --root "$OUT"

echo "DONE. Open PLYs in: $OUT/compare/"
ls -la "$OUT/compare" || true
