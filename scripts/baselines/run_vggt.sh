#!/usr/bin/env bash
# VGGT (https://github.com/facebookresearch/vggt): per-pixel depth confidence of every shared image.
# Writes OUT_DIR/conf/<image name>.npy.
# Env: CANDOR_VGGT_ROOT, CANDOR_VGGT_PYTHON, CANDOR_VGGT_MODEL (HF id or local dir), CANDOR_VGGT_CHUNK (images per pass).
source "$(dirname "$0")/_common.sh"
ROOT="${CANDOR_VGGT_ROOT:-$REPO_ROOT/baselines/repos/vggt}"
PY="${CANDOR_VGGT_PYTHON:-python}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
"$PY" "$REPO_ROOT/scripts/baselines/vggt_confidence.py" --images "$DATA/images" --out "$OUT/conf" \
  --model "${CANDOR_VGGT_MODEL:-facebook/VGGT-1B}" --chunk "${CANDOR_VGGT_CHUNK:-48}"
