#!/usr/bin/env bash
# SuGaR (https://github.com/Anttwo/SuGaR), official full pipeline.
# SuGaR writes under <repo>/output/<stage>/<scene_dir_name>/, so the dataset is linked under a
# name unique to this run to keep scenes from overwriting each other.
# Env: CANDOR_SUGAR_ROOT, CANDOR_SUGAR_PYTHON, CANDOR_SUGAR_REG (density | dn_consistency | sdf),
#      CANDOR_SUGAR_REFINEMENT (short | medium | long; default long, the official default).
source "$(dirname "$0")/_common.sh"
ROOT="${CANDOR_SUGAR_ROOT:-$REPO_ROOT/baselines/repos/SuGaR}"
PY="$(command -v "${CANDOR_SUGAR_PYTHON:-python}")"
export PATH="$(dirname "$PY"):$PATH"  # train_full_pipeline.py starts its steps with plain `python`
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1  # reloads its own checkpoint, which is more than plain weights (PyTorch >= 2.6)
REG="${CANDOR_SUGAR_REG:-density}"
REFINE="${CANDOR_SUGAR_REFINEMENT:-long}"
KEY="candor_$("$PY" -c 'import hashlib, sys; print(hashlib.md5(sys.argv[1].encode()).hexdigest()[:12])' "$OUT")"
LINK="$OUT/$KEY"
rm -rf "$ROOT"/output/*/"$KEY"  # a failed rerun must not pick up the mesh of an earlier run
rm -rf "$LINK"
mkdir -p "$LINK"
ln -s "$DATA/images" "$LINK/images"
ln -s "$DATA/sparse" "$LINK/sparse"
log "sugar root=$ROOT reg=$REG refinement=$REFINE key=$KEY"
cd "$ROOT"
export PYTHONPATH="$ROOT/gaussian_splatting:${PYTHONPATH:-}"
"$PY" train_full_pipeline.py -s "$LINK" -r "$REG" --refinement_time "$REFINE" --export_obj True \
  --eval False  # upstream default True would hold out every 8th image; all methods get all images
MESH="$(find "$ROOT/output/refined_mesh/$KEY" -name '*.obj' 2>/dev/null | head -n 1 || true)"
if [[ -z "$MESH" ]]; then
  echo "no refined SuGaR mesh under $ROOT/output/refined_mesh/$KEY" >&2
  exit 1
fi
cp "$MESH" "$OUT/raw_mesh.obj"
log "sugar done: $OUT/raw_mesh.obj (from $MESH)"
