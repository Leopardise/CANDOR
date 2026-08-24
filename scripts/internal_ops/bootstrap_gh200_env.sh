#!/usr/bin/env bash
# Bootstrap aarch64 env on GH200 for ours + TripoSR (no 2DGS/SuGaR CUDA exts).
set -euo pipefail
export http_proxy="${http_proxy:-http://proxy22.iitd.ac.in:3128}"
export https_proxy="${https_proxy:-http://proxy22.iitd.ac.in:3128}"
CONDA="${CONDA:-$HOME/miniconda/bin/conda}"
ENV="$HOME/rs3/envs/real2sim_gh"
if [[ ! -x "$ENV/bin/python" ]]; then
  "$CONDA" create -y -p "$ENV" python=3.11
fi
PIP="$ENV/bin/pip"
$PIP install -q --upgrade pip
# torch already pattern from sam3; install matching
$PIP install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128 || \
  $PIP install -q torch torchvision
$PIP install -q "numpy<2" open3d pillow tqdm pyyaml omegaconf einops imageio opencv-python-headless \
  trimesh scipy matplotlib rembg || true
# TripoSR extras often needed
$PIP install -q huggingface_hub safetensors || true
"$ENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
import open3d, trimesh
print("open3d/trimesh OK")
PY
echo "ENV_READY $ENV"
