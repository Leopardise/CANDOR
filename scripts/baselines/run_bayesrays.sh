#!/usr/bin/env bash
# Bayes' Rays (https://github.com/BayesRays/BayesRays) on a nerfacto model of the shared images and poses.
# In:  OUT_DIR/ns/transforms.json and OUT_DIR/query_<method>.npy (normalised face centres).
# Out: OUT_DIR/log_unc_<method>.npy. The NeRF is trained once per scene; later calls only query it.
# Env: CANDOR_BAYESRAYS_ROOT, CANDOR_BAYESRAYS_PYTHON (env with nerfstudio 0.3.3 and bayesrays),
#      CANDOR_BAYESRAYS_ITERS (default 30000, the official setting).
source "$(dirname "$0")/_common.sh"
ROOT="${CANDOR_BAYESRAYS_ROOT:-$REPO_ROOT/baselines/repos/BayesRays}"
PY="$(command -v "${CANDOR_BAYESRAYS_PYTHON:-python}")"
BIN="$(dirname "$PY")"
export PATH="$BIN:$PATH" PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1  # reloads its own checkpoint, which is more than plain weights (PyTorch >= 2.6)
CONFIG="$OUT/model/candor/nerfacto/main/config.yml"
cd "$OUT"
if [[ ! -f "$OUT/unc.npy" ]]; then
  # A finished training of the same length is reused, so that a crash in the next step does not repeat it.
  if [[ ! -f "$(dirname "$CONFIG")/nerfstudio_models/$(printf 'step-%09d.ckpt' $((${CANDOR_BAYESRAYS_ITERS:-30000} - 1)))" ]]; then
    # Poses are given and already normalised: no pose optimisation, re-orientation or re-scaling.
    "$BIN/ns-train" nerfacto --data "$OUT/ns" --output-dir "$OUT/model" --experiment-name candor --timestamp main \
      --vis tensorboard --max-num-iterations "${CANDOR_BAYESRAYS_ITERS:-30000}" \
      --pipeline.datamanager.camera-optimizer.mode off \
      nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False \
      --downscale-factor 1 --eval-mode all
  fi
  # Outside CUDA MPS, so that a GPU fault here cannot stop other running jobs.
  env -u CUDA_MPS_PIPE_DIRECTORY -u CUDA_MPS_LOG_DIRECTORY "$PY" -m bayesrays.scripts.uncertainty --load-config "$CONFIG" --output-path "$OUT/unc.npy" --lod 8
fi
"$PY" "$REPO_ROOT/scripts/baselines/bayesrays_query.py" --config "$CONFIG" --hessian "$OUT/unc.npy" --out "$OUT"
