#!/usr/bin/env bash
# TripoSR (https://github.com/VAST-AI-Research/TripoSR), single-image generative reconstruction.
# Negative control: the wrapper (candor/methods/external.py) places the mesh against the
# shared SfM points (scale from the RMS spreads, then rigid ICP); it never sees ground truth.
# Env: CANDOR_TRIPOSR_ROOT, CANDOR_TRIPOSR_PYTHON, CANDOR_TRIPOSR_MODEL (HF id or local dir).
source "$(dirname "$0")/_common.sh"
ROOT="${CANDOR_TRIPOSR_ROOT:-$REPO_ROOT/baselines/repos/TripoSR}"
PY="${CANDOR_TRIPOSR_PYTHON:-python}"
MODEL="${CANDOR_TRIPOSR_MODEL:-stabilityai/TripoSR}"
log "triposr root=$ROOT model=$MODEL"
cd "$ROOT"
"$PY" run.py "$DATA/input.png" --output-dir "$OUT/triposr" --model-save-format obj \
  --mc-resolution 256 --pretrained-model-name-or-path "$MODEL"
cp "$OUT/triposr/0/mesh.obj" "$OUT/raw_mesh.obj"
log "triposr done: $OUT/raw_mesh.obj"
