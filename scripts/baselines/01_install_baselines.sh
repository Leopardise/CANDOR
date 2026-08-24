#!/usr/bin/env bash
# Install baseline dependencies into dedicated conda envs (or vggt-slam when possible).
set -euo pipefail
source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} || true
source "$(conda info --base)/etc/profile.d/conda.sh"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BL="$ROOT/baselines"

echo "=== 2DGS: install CUDA ops into vggt-slam ==="
conda activate vggt-slam
cd "$BL/2d-gaussian-splatting"
pip install -q --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn 2>&1 | tail -20
python -c "from diff_surfel_rasterization import GaussianRasterizer; print('2DGS rasterizer OK')"

echo "=== TripoSR deps ==="
cd "$BL/TripoSR"
pip install -q -r requirements.txt 2>&1 | tail -30 || true
# torchmcubes often fails; rembg etc.
python -c "import rembg, trimesh; print('TripoSR soft deps OK')" 2>&1 || echo "TripoSR deps partial"

echo "=== SuGaR: try install_env / pip into sugar env ==="
cd "$BL/sugar"
if [[ -f install.sh ]]; then
  # Non-interactive: create env if missing
  if ! conda env list | grep -q '^sugar '; then
    echo "Creating sugar env via conda env create if environment.yml exists"
    if [[ -f environment.yml ]]; then
      conda env create -f environment.yml -y || true
    fi
  fi
fi
# Fallback: install sugar python deps into vggt-slam for coarse mesh path if full env fails
conda activate vggt-slam
# SuGaR needs gaussian-splatting submodule
if [[ ! -d "$BL/sugar/gaussian_splatting" ]] && [[ -d "$BL/gaussian-splatting" ]]; then
  ln -sfn "$BL/gaussian-splatting" "$BL/sugar/gaussian_splatting" || true
fi
pip install -q plyfile tqdm open3d trimesh 2>&1 | tail -5

echo "Install phase done."
