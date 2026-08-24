# Baseline benchmark scripts

Numbered by pipeline stage; each stage's script runs identically for every
scene in the benchmark (ScanNet, Replica, ETH3D).

| Stage | Script | What |
|---|---|---|
| 0. Prepare | `00_prepare_datasets.py`, `00_prepare_gt_mesh_scenes.py`, `00_prepare_paper_split.sh`, `00_prepare_eth3d_expand.sh`, `00b_colmap_eth3d.sh`, `00c_eth3d_gt_mesh.py`, `download_scannet_meshes.py` | Render/collect identical multi-view input (posed RGB + COLMAP sparse model + GT mesh) per scene, per dataset. Requires the official ScanNet/Replica/ETH3D data (see top-level `README.md`). |
| 1. Install | `01_install_baselines.sh` | Install 2DGS/SuGaR/TripoSR CUDA ops + deps into conda envs. Run after cloning baselines per `../SETUP.md`. |
| 2. Ours | `02_run_ours.py`, `02_run_ours_gt_visible.py`, `02b_run_ours_scannet_visible.py` | Run CANDOR's classical pipeline + certificate/asset-split on each prepared scene. |
| 3. 2DGS | `03_run_2dgs.sh` | Train + extract mesh with 2D Gaussian Splatting on the shared input. |
| 4. SuGaR | `04_run_sugar.sh` | Train + refine mesh with SuGaR (reuses a vanilla 3DGS checkpoint). |
| 5. TripoSR | `05_run_triposr.sh`, `05b_run_generative_fillin.py` | Single-view generative reconstruction (negative control) + ICP alignment to GT scale. |
| 6. Collect | `06_collect_compare.py` | Compute `metrics_vs_gt.json` per method/scene and aggregate into `outputs/baselines_compare/compare/TABLE.md`. |

Orchestration wrappers that run several of the above end-to-end:
`run_all_baselines.sh`, `run_baselines_parallel.sh`, `run_baselines_fixed.sh`,
`run_full_e0_portable.sh` (resumable -- skips scenes with an existing
`mesh.ply`), `run_fillin_missing.sh`, `run_paper_split.sh`,
`run_gh200_ours_triposr.sh` (GPU-host-specific variant of stage 2/5).

`download_scannetpp_real2sim.yml` is a Conda env spec used only by the
ScanNet++ download helper.
