# Paper evaluation split (reviewer-facing)

## Why not 3 scenes only

Three scenes (`eth3d_boxes`, `eth3d_dino`, `scannet_scene0000_00`) are a **pilot**.
CoRL/RSS tables need a multi-scene split analogous to TUM for SLAM.

## Primary split (this repo)

### A. ETH3D real RGB-D (main real-capture track)

Source: `dataset_negroni/eth_3d/test/` with RGB+depth for GT fusion.
GT mesh: depth fused + COLMAP scale-aligned (`00c_eth3d_gt_mesh.py`).

**Inclusion rule:** COLMAP must register **≥12 images** (else SfM is not usable for multi-view mesh methods).

| seq | role | COLMAP n_img | in E0? |
|-----|------|--------------|--------|
| boxes | pilot | 36 | yes (core) |
| dino | pilot | 12 | yes (core) |
| table_1 | table-top | 56 | yes (core) |
| desk_1 | desktop clutter | 15 | yes (core) |
| helmet | object-ish indoor | 23 | yes (core) |
| lamp | thin structures | 32 | yes (core) |
| planar_1 | large planar contact | 34 | yes (core) |
| buddha | object / sculpture | TBD | expand (images ready) |
| table_5 / table_6 | table-top | TBD | expand |
| cables_5 | thin | TBD | expand |
| drone | larger volume | TBD | expand |
| large_loop_2/3 | trajectory | TBD | expand |
| scale_change | scale stress | TBD | expand |
| foreground_occlusion | occlusion | TBD | expand |
| reflective_2 | appearance stress | TBD | expand |
| table_2 | table-top | 2 | **exclude** (SfM fail) |
| desk_2 | desktop clutter | 2 | **exclude** (SfM fail) |
| cables_4 | thin / hard | 2 | **exclude** (SfM fail) |

### B. ScanNet GT-mesh track

**30 scenes** prepared under `outputs/baselines_compare/datasets/scannet_*`  
(`scene0000_00` … `scene0013_01`). GT meshes from `*_vh_clean_2.ply`; orbit renders + COLMAP sparse via `00_prepare_gt_mesh_scenes.py`. **All 4 methods complete** on all 30.

### C. Synthetic incomplete-orbit (certificate calibration)

Existing `outputs/contact_cert/paper/synth_gt/` — certificate AP/F1 vs GT visibility
(not Chamfer bake-off).

## Methods on every included scene

| method | notes |
|--------|-------|
| ours_contact_cert | COLMAP/MVS/Poisson + certificates |
| 2dgs | official 2DGS mesh |
| sugar | official SuGaR (pytorch3d + density→refine); PATH must prefer `nerf_hyperlapse` |
| triposr_generative | official TripoSR, ICP-aligned to GT |

## Status (2026-08-20)

- **Full E0 DONE** (finished 2026-08-04): **60 scenes × 4 methods**, **219/240** meshes, **54/60** all-four complete.
- **ScanNet:** 30/30 all methods · **Replica:** 10/10 all methods · **ETH3D:** 15 runnable (5 COLMAP failures excluded).
- **Honest gaps:** `eth3d_cables_4`, `desk_2`, `large_loop_2`, `reflective_2`, `table_2` (no sparse); **2DGS `eth3d_lamp`** (TSDF 0-vertex).
- **SuGaR bug fixed** mid-campaign; contaminated cross-scene copies removed/retrained.
- **E1 synth_gt:** 6 primitives — certificate AP/F1 in `outputs/contact_cert/paper/synth_gt/`.
- **E3 Buddha:** real capture proxies in `outputs/contact_cert/paper/buddha/`.
- **Not in E0:** ScanNet++ (token expired); Mip-NeRF 360 (no GT mesh).
- **Aggregate numbers:** [E0_RESULTS.md](../../outputs/baselines_compare/E0_RESULTS.md) · [compare/TABLE.md](../../outputs/baselines_compare/compare/TABLE.md).

## How to prepare + run

```bash
# 1) proxy auth (IITD)
python ~/scratch/proxy/iitdproxy.py ~/scratch/proxy/passAuth.txt
source ~/scratch/proxy/set.sh

# 2) prepare core + expand ETH3D
bash scripts/baselines/00_prepare_paper_split.sh
bash scripts/baselines/00_prepare_eth3d_expand.sh

# 3) run / fill missing meshes (skips existing valid mesh.ply)
bash scripts/baselines/run_paper_split.sh
# or:
bash scripts/baselines/run_fillin_missing.sh

# 4) collect E0
python scripts/baselines/06_collect_compare.py
```
