# GPU runs, one after another

Status: **nothing here has been run on a GPU yet.** The scripts were exercised on
a CPU with stand-ins for COLMAP and the baselines, which checks the plumbing,
not the results.

## Hardware

- Linux, an NVIDIA GPU, a CUDA build of COLMAP (≥ 3.8). 24 GB of GPU memory is
  the safe choice (SuGaR and VGGT are the largest); with less, lower
  `colmap.pm_max_image_size` and `CANDOR_VGGT_CHUNK`.
- One job per GPU, otherwise the recorded peak GPU memory is wrong.
- Time and disk: read them from the smoke run (`results/smoke/`) and multiply by
  the number of scenes in the table. We give no estimate because none was measured.

## Setup, once

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                             # no GPU needed
bash scripts/baselines/install_baselines.sh        # then create the environments of baselines/SETUP.md
bash scripts/run_benchmark.sh check                # COLMAP + CUDA, GPUs, baseline environments
```

## The runs, in order

Every step is `bash scripts/run_benchmark.sh <step>`. Steps can be repeated:
finished stages are skipped. If a step stops with an error, fix it before going on.

| # | Step | What it runs | Scenes | Paper claim it decides | GPU |
|---|---|---|---|---|---|
| 1 | `synthetic` | renders the tabletop scenes | 10 + 3 × 40 | (data) | no |
| 2 | `smoke` | every method and estimator on one scene; stops at the first failure | 1 | (gate for all later runs) | yes |
| 3 | `calibrate` | fits weights, threshold and isotonic maps | 10 | the score is calibrated | yes |
| 4 | `test` | full benchmark and MuJoCo lift | 40 | certificate vs. other estimators; grasp outcome | yes |
| 5 | `graspnet` | full benchmark, real RGB tabletops | 30 | the same on real images | yes |
| 6 | `scannet` | full benchmark, real rooms | 30 | transfer to rooms | yes |
| 7 | `replica` | full benchmark, rendered rooms | 10 | dense ground truth, upper bound for MVS | yes |
| 8 | `coverage` | CANDOR only, 120° and 360° orbits | 2 × 40 | behaviour with less and more coverage | yes |
| 9 | `poses` | CANDOR only, poses estimated by COLMAP | 40 | does not depend on given poses | yes |
| 10 | `transfer` | refits weights on real data, leave-one-scene-out | (5, 6) | synthetic weights transfer | no |
| 11 | `tables` | robustness table; collects tables and figures in `results/paper/` | all | (paper inputs) | no |

Prepare GraspNet-1Billion, ScanNet and Replica before steps 5–7
([DATASETS.md](DATASETS.md)); a missing dataset is skipped with a message.
`bash scripts/run_benchmark.sh` without a step runs all of them.

## Look at these before writing any claim

1. `results/weights.json`: `threshold_binding`. If false, the view gate decides alone.
2. `results/*/failures.csv`: report every failure.
3. `results/*/comparisons.csv`: certificate vs. `view_count` and `support_only`.
   If they tie, the certificate is a view count and the paper must say so.
4. Object grasping: success, failure and abstention together. Fewer failures
   bought only by abstaining is not an improvement.

## Robot arm (optional)

Works with any arm that has a parallel gripper. The arm's own software moves it;
this code only writes poses and scores outcomes.

```bash
# images from a hand-eye calibrated wrist camera; poses in the robot base frame, in metres
candor prepare images --src captures/s01 --poses captures/s01_colmap --out data/robot --name s01 --up 0,0,1
candor run data/robot --config results/candor_only.toml --stages sfm,mvs,methods,estimators,certify,grasp
candor robot plan data/robot --config results/candor_only.toml --out results/robot
# execute trials.csv in order, fill in `outcome` (success / failure / void); do not open key.json
candor robot score results/robot
```

Fix the number of scenes and the success rule (lifted 10 cm, held 3 s) before the
first trial. Check every pose for reachability and collisions in your robot's
planner, and use a low speed and force limit: the planner here knows neither the
arm nor its surroundings.
