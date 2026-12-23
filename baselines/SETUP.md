# Baselines

The baselines are run from their official code. They are not vendored:
`scripts/baselines/install_baselines.sh` clones them into `baselines/repos/`
(git-ignored), applies the small compatibility patches in `baselines/patches/`,
checks out a fixed commit of each, and records it in `baselines/repos/VERSIONS.txt`. Report
those commits in the paper.

```bash
bash scripts/baselines/install_baselines.sh
candor doctor          # reports which baseline repositories are found
```

Each baseline needs its own Python environment with its CUDA extensions;
follow the upstream README. Point CANDOR at the environments with these
variables (defaults in brackets):

| Method | Variables |
|---|---|
| 2DGS | `CANDOR_2DGS_ROOT` [baselines/repos/2d-gaussian-splatting], `CANDOR_2DGS_PYTHON` [python], `CANDOR_2DGS_ITERS` [30000] |
| SuGaR | `CANDOR_SUGAR_ROOT` [baselines/repos/SuGaR], `CANDOR_SUGAR_PYTHON` [python], `CANDOR_SUGAR_REG` [density], `CANDOR_SUGAR_REFINEMENT` [long] |
| TripoSR | `CANDOR_TRIPOSR_ROOT` [baselines/repos/TripoSR], `CANDOR_TRIPOSR_PYTHON` [python], `CANDOR_TRIPOSR_MODEL` [stabilityai/TripoSR] |
| Bayes' Rays | `CANDOR_BAYESRAYS_ROOT` [baselines/repos/BayesRays], `CANDOR_BAYESRAYS_PYTHON` [python; environment with nerfstudio 0.3.3], `CANDOR_BAYESRAYS_ITERS` [30000] |
| VGGT | `CANDOR_VGGT_ROOT` [baselines/repos/vggt], `CANDOR_VGGT_PYTHON` [python], `CANDOR_VGGT_MODEL` [facebook/VGGT-1B; non-commercial weights], `CANDOR_VGGT_CHUNK` [48 images per pass] |

Versions that matter on recent GPUs (tested on an NVIDIA B300, CUDA 13, PyTorch 2.14):

- 2DGS needs `open3d==0.18.0` and `trimesh==4.3.2`, the versions it pins. With Open3D
  0.20.0 its TSDF fusion returns an empty mesh, and its unbounded extraction fails with
  trimesh 5.
- Several scenes can share a GPU under NVIDIA MPS. Never kill a single process then:
  a client that dies takes the others down. Rerun afterwards; finished stages are kept.
- PyTorch 2.6 and later refuse to load full checkpoints by default. `run_sugar.sh` and
  `run_bayesrays.sh` allow it, because both only reload checkpoints they wrote themselves.
- The rasterizers and PyTorch3D may need C++20 (`-std=c++20`) to match PyTorch's headers.

GPU selection: the pipeline passes the first id of `colmap.gpu_index` as
`CANDOR_GPU`, which the runners export as `CUDA_VISIBLE_DEVICES`.

## What each baseline receives

The pipeline (`candor/methods/external.py`) gives every baseline
`OUT/data/images` and `OUT/data/sparse/0`. These are the undistorted images
and the PINHOLE COLMAP model (SfM points included) that CANDOR's own MVS
starts from. No baseline sees `gt/`, and none is initialised from GT points.

| Method | Runner | Output used |
|---|---|---|
| 2DGS | `run_2dgs.sh`: `train.py`, then `render.py` (TSDF fusion) | `fuse_post.ply` (else `fuse.ply`) |
| SuGaR | `run_sugar.sh`: `train_full_pipeline.py` with the regulariser and refinement time above | refined `.obj` |
| TripoSR | `run_triposr.sh`: `run.py` on the middle input image | `mesh.obj`, then placed against the SfM points seen in that image (scale from the RMS spreads, then rigid ICP) |

2DGS's README recommends `--depth_ratio 1` for bounded scenes and 0 for
unbounded ones. The pipeline sets it from `bounded` in `scene.json`: 1 for
tabletops, 0 for rooms. Rooms also use its unbounded mesh extraction
(`--unbounded --mesh_res 1024`), because the default bounded one drops all surface
beyond twice the smallest camera distance (about 1 m in Replica).

The visibility Delaunay baseline is COLMAP's `delaunay_mesher` and needs a COLMAP
built with CGAL; `candor doctor` reports whether it is there. Bayes' Rays and VGGT
are confidence estimators, not meshes: they are read at the faces of the mesh
being evaluated (`candor/estimators.py`).

## The patches

They change no algorithm; they only make the official code run with current
dependencies.

| Patch | Change |
|---|---|
| `2d_gaussian_splatting.patch` | a logging failure in `training_report` no longer aborts training; image logging works with matplotlib ≥ 3.8 (no `tostring_rgb`) |
| `sugar.patch` | compatibility with newer `diff-gaussian-rasterization`: pass `antialiasing=False` where supported and accept its extra return value; the viewer uses any free port, so that several runs can share a machine |
| `triposr.patch` | lazy import of the texture baker; scikit-image marching cubes when `torchmcubes` is unavailable; config loading from a local model directory without network access |

## Failures

A baseline that exits non-zero or writes no mesh is recorded as failed for
that scene (`work/methods/<name>/method.json`, the log next to it, and
`failures.csv` after `candor aggregate`). It is never silently dropped or
replaced. Aggregates state the number of scenes they cover.
