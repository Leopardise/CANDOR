# Baseline comparison (Table E0 — measured Chamfer vs contact)

Full E0 finished **2026-08-04**: **60 scenes × 4 methods** (ETH3D 20 + ScanNet 30 + Replica 10).

| | |
|---|---|
| Meshes | **219 / 240** |
| All-4 scenes | **54 / 60** |
| Summary | [E0_RESULTS.md](E0_RESULTS.md) |
| Per-cell table | [compare/TABLE.md](compare/TABLE.md) |

**Known gaps:** 5 ETH3D scenes excluded (COLMAP &lt;12 images); `2dgs/eth3d_lamp` TSDF produced 0 vertices (honest miss — other methods OK).

```bash
# Full portable run (resume-safe; skips valid mesh.ply)
export GH200_OFFLOAD_GT=0   # run ours+TripoSR locally
bash scripts/baselines/run_full_e0_portable.sh

# Or fill missing cells only
bash scripts/baselines/run_fillin_missing.sh

# Regenerate TABLE.md + all_metrics.json
python scripts/baselines/06_collect_compare.py
```

Environments: `vggt-slam` (ours, TripoSR, COLMAP, collect) · `nerf_hyperlapse` (2DGS, SuGaR).

## Layout

```
outputs/baselines_compare/
  datasets/
    scannet_scene0000_00/   # GT mesh + rendered multi-view COLMAP
    eth3d_dino/             # real RGB + COLMAP SfM
    eth3d_boxes/
  methods/
    ours_contact_cert/<scene>/mesh.ply, collision_mesh.ply, certificate_colored.ply
    2dgs/<scene>/mesh.ply
    sugar/<scene>/mesh.ply
    triposr_generative/<scene>/mesh.ply
  compare/<scene>/
    00_gt.ply
    01_ours_poisson.ply
    01_ours_collision.ply
    01_ours_cert_colored.ply
    02_2dgs.ply
    03_sugar.ply
    04_triposr.ply
    metrics.json
    README.txt
  compare/TABLE.md
```

Open any `compare/<scene>/*.ply` in MeshLab side-by-side.

## Official repos (cloned under `baselines/`)

| Method | Repo |
|--------|------|
| 2DGS | https://github.com/hbb1/2d-gaussian-splatting |
| SuGaR | https://github.com/Anttwo/sugar |
| 3DGS (SuGaR dep) | https://github.com/graphdeco-inria/gaussian-splatting |
| TripoSR (generative fill-in) | https://github.com/VAST-AI-Research/TripoSR |
