# Baseline setup

CANDOR is compared against three neural/generative baselines: 2D Gaussian
Splatting, SuGaR, and TripoSR. Their upstream source is not vendored in
this repo (to respect upstream licensing and keep this repo small); instead,
clone each at the exact commit we evaluated against and apply our small
compatibility patch.

| Baseline | Upstream | Pinned commit | Patch |
|---|---|---|---|
| 2D Gaussian Splatting | hbb1/2d-gaussian-splatting | 335ad61 | PATCHES/2d_gaussian_splatting.patch |
| SuGaR | Anttwo/sugar | 7c10c4a | PATCHES/sugar.patch |
| TripoSR | VAST-AI-Research/TripoSR | 107cefd | PATCHES/triposr.patch |
| Gaussian Splatting (SuGaR dependency) | graphdeco-inria/gaussian-splatting | 54c035f | none |

## Clone + patch

    cd baselines/
    git clone https://github.com/hbb1/2d-gaussian-splatting.git
    (cd 2d-gaussian-splatting && git checkout 335ad61 && git apply ../PATCHES/2d_gaussian_splatting.patch)
    git clone https://github.com/Anttwo/sugar.git
    (cd sugar && git checkout 7c10c4a && git apply ../PATCHES/sugar.patch)
    git clone https://github.com/VAST-AI-Research/TripoSR.git
    (cd TripoSR && git checkout 107cefd && git apply ../PATCHES/triposr.patch)
    git clone https://github.com/graphdeco-inria/gaussian-splatting.git
    (cd gaussian-splatting && git checkout 54c035f)
    ln -sfn ../gaussian-splatting sugar/gaussian_splatting

Then install each baseline's own submodules/CUDA ops per their own README,
or run scripts/baselines/01_install_baselines.sh.

## Why these patches exist

The benchmark protocol hands every method (ours and baselines) an identical,
externally-prepared COLMAP sparse model and posed image set
(scripts/baselines/00_prepare_*), so the patches are small compatibility
shims, not changes to the methods' core algorithms. See each .patch file.
