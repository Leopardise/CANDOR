# CANDOR: observation certificates for contact-ready reconstruction

Reconstructions used for robot manipulation are usually judged by how they
look (Chamfer distance), but a grasp fails when a finger is placed on surface
that was never observed and does not exist. CANDOR asks a narrower question
than "is the mesh accurate?": **which faces of the mesh were actually observed,
and may therefore be touched?**

From RGB images only:

1. **Classical reconstruction.** COLMAP SfM, PatchMatch MVS and screened
   Poisson give a watertight visual mesh **M_v**. On its own, M_v is the
   *unmodified classical baseline*.
2. **Per-face certificate** (Eq. 1). Each face gets a score from the same
   multi-view evidence:
   `s_f = clip(w_s·support + w_d·density + w_n·normal − w_e·free-space, 0, 1)`.
   - *support*: views whose MVS depth agrees with the face.
   - *density*: fused MVS points near the face.
   - *normal*: agreement of the face normal with the MVS normals.
   - *free-space*: views that saw *through* the face, which means Poisson
     closed a hole across observed empty space.

   A face counts as certified only if it also agrees in depth with at least
   two views (the *view gate*), so density and normals alone can never
   certify unseen surface. All radii are in units of the MVS point spacing,
   so the score is scale-free.
3. **Asset split** (Alg. 2). M_v is kept for rendering. The collision mesh
   **M_c** contains only certified faces, and a do-not-contact cloud **D**
   marks the rest. In the default mode M_c is exactly the certified subset of
   M_v, so every collision triangle is observation-supported. This guarantee
   is verified on every scene, not assumed. There is no convex-hull fallback
   and no hole filling; with too little certified surface the split abstains.
4. **Certified grasping.** Antipodal parallel-jaw grasps are planned on M_v,
   so that unobserved geometry still counts as an obstacle. A grasp is executed
   only if *both finger pads* lie on certified surface. If no such grasp exists,
   the policy abstains.

Every method in the benchmark (CANDOR, visibility Delaunay, 2DGS, SuGaR, and
TripoSR as a negative control) reconstructs from the same undistorted RGB images and poses. Every
resulting mesh is evaluated by the same geometry metrics, the same confidence
metrics and the same downstream grasp test. Ground truth is used only for
evaluation. See [docs/PROTOCOL.md](docs/PROTOCOL.md).

> **Status (2026-12-22).** The code has been rewritten to fix the
> evaluation-protocol bugs found in the first version (the `main` branch). The
> benchmark has **not** been re-run yet: the numbers published with the first
> version came from a leaky protocol and must not be reused.

## What is evaluated

| Question | Measured by |
|---|---|
| Is the reconstruction accurate? | accuracy, completeness, Chamfer, precision/recall/F-score at τ, and floaters outside the scene (`outside_frac`) as a separate number |
| Does it reproduce support surfaces? | `support_recall` and `support_normal_err_deg`, with one definition (docs/PROTOCOL.md) |
| Is the certificate a good confidence estimator? | area-weighted AP/AUROC against an *accurate-surface* label, risk–coverage AURC and E-AURC, ECE and Brier, precision/coverage at the threshold. Compared at matched coverage with random, view count, view support, MVS-cloud distance, Poisson density, bootstrap-Poisson disagreement, Bayes' Rays, VGGT confidence, and the certificate with each term removed |
| Does the split matter, separately from the certificate? | M_c vs the unmodified M_v; the plug-in certificate applied to Delaunay, 2DGS and SuGaR meshes |
| Does it change what a robot would do? | one grasp per object and policy replayed on the GT mesh (collision, contact, force closure); success, failure and abstention sum to one; on synthetic scenes, a MuJoCo lift test |
| What does it cost? | wall time, peak RAM and peak GPU memory per stage and per method |

All per-scene values are written to CSV. Aggregates come with 95% bootstrap
CIs, paired Wilcoxon tests with Holm correction, ratios of means and win counts.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # numpy, scipy, open3d, trimesh, pillow; mujoco + matplotlib for dev
```

**COLMAP** (≥ 3.8, a **CUDA build** for PatchMatch stereo) must be on `PATH`, or
set `colmap.binary` in the config. The baselines need their own environments;
see [baselines/SETUP.md](baselines/SETUP.md). Then check the machine:

```bash
candor doctor            # Python deps, COLMAP + CUDA, GPUs, free VRAM, suggested PatchMatch image size
```

`candor doctor` reads free VRAM per GPU and suggests `colmap.pm_max_image_size`.
PatchMatch memory grows with image size, so lower that value first if the GPU
runs out of memory. `colmap.gpu_index` selects the GPU(s) for COLMAP, and
`CANDOR_GPU` for the baselines.

## Run

```bash
# 1. data (see docs/DATASETS.md)
candor prepare synthetic --out data/synthetic --n 10 --seed 0      # calibration split
candor prepare synthetic --out data/synthetic --n 40 --seed 100    # test split
candor prepare scannet --src <sens_export>/scene0011_00 --gt-mesh <scans>/scene0011_00_vh_clean_2.ply \
    --out data/scannet --name scene0011_00

# 2. calibrate the certificate on the calibration split only
candor run data/synthetic --split configs/splits/synthetic_calib.txt --methods candor
candor calibrate data/synthetic --split configs/splits/synthetic_calib.txt --out results/weights.json

# 3. benchmark (set certificate.weights_file = "results/weights.json" in a copy of configs/default.toml)
candor run data/synthetic --split configs/splits/synthetic_test.txt --config configs/benchmark.toml --physics
candor run data/scannet --split configs/splits/scannet_test.txt --config configs/benchmark.toml

# 4. tables and figures
candor aggregate data/synthetic --split configs/splits/synthetic_test.txt --out results/synthetic
candor figures data/synthetic --split configs/splits/synthetic_test.txt \
    --summary results/synthetic/summary.csv --out results/synthetic/figures
```

`candor aggregate` writes `results/<dataset>/tables/<dataset>_<section>[_main].tex`
and `candor figures` writes the PDFs. The paper includes them unchanged from
its `tables/` and `figures/results/` folders, so a result enters the paper
only by uploading these files.

`scripts/run_benchmark.sh` chains all of this; [docs/GPU_RUNS.md](docs/GPU_RUNS.md)
lists its steps in order, and the protocol for trials on a real robot arm. `candor run` is resumable.
Every stage (`sfm, mvs, methods, estimators, certify, grasp, evaluate`) skips its
work if its outputs exist with the same settings; `--tag` keeps variants apart. `--stages` selects stages and `--force` recomputes them. A
failed baseline is recorded in `method.json` and listed in `failures.csv`; it
is never dropped silently.

## Repository layout

| Path | What |
|---|---|
| `candor/reconstruct.py` | COLMAP wrapper (version-tolerant options), SfM, MVS, Poisson |
| `candor/certificate.py` | per-face certificate (Eq. 1), evidence loading |
| `candor/split.py` | asset split (Alg. 2) and guarantee verification |
| `candor/grasp.py` | antipodal planner, gripper collision model, pad-patch confidence, policies |
| `candor/confidence.py` | alternative confidence estimators and term ablations |
| `candor/estimators.py` | published estimators read at mesh faces: Bayes' Rays, VGGT |
| `candor/methods/` | method registry: CANDOR, Delaunay, 2DGS, SuGaR, TripoSR (negative control) |
| `candor/datasets/` | scene format; synthetic tabletop, GraspNet-1Billion, ScanNet/Replica, image folders |
| `candor/evaluation/` | geometry, confidence, GT-grasp and physics metrics; statistics |
| `candor/pipeline.py` | per-scene stages |
| `candor/report.py`, `candor/figures.py` | aggregation, LaTeX/Markdown tables, figures |
| `candor/calibrate.py` | weight/threshold fitting with leave-one-scene-out and isotonic calibration |
| `candor/robot.py` | blinded trial lists for a real arm, and their scoring |
| `configs/` | default configuration, scene splits |
| `scripts/` | baseline runners and installer, end-to-end benchmark script |
| `tests/` | unit tests and an end-to-end test of every stage after MVS |

## Tests

```bash
pytest          # a few minutes on a laptop; needs no COLMAP and no GPU
ruff check .
```

The end-to-end test stands in for MVS with depth maps rendered from the GT
mesh. That fixture exists only in `tests/`; the benchmark never builds
evidence from ground truth.

## License

MIT (see `LICENSE`). Datasets keep their own licenses; none are redistributed
here (see [docs/DATASETS.md](docs/DATASETS.md)).
