# Evaluation protocol

This document fixes what every method sees, what is measured, and how results
are aggregated. The code is the reference: section names point to it.

## 1. Inputs and fairness

* **One input for everyone.** Each scene is a folder of RGB images
  (`images/`). Under the default `known_poses` protocol the dataset's camera
  poses (`input_poses/`) are also given. These are the robot's odometry, and
  for synthetic scenes they are the rendering poses.
* **Shared SfM.** COLMAP extracts and matches SIFT features from the images.
  The sparse points are triangulated with the given poses (`known_poses`), or
  computed by incremental SfM and similarity-aligned once to the reference
  poses (`sfm`), to fix metric scale and gravity. The original submission
  seeded the sparse points with samples of the GT mesh; that has been removed.
* **Shared undistorted images.** COLMAP's `image_undistorter` output, with its
  PINHOLE model and SfM points, is the input of every method: CANDOR, Delaunay,
  2DGS, SuGaR and TripoSR (`candor/pipeline.py: stage_methods`). A `MethodInput`
  has no path to `gt/`.
* **Ground truth** (`gt/mesh.ply`, `gt/poses/`) is read only by the
  `evaluate` stage and by calibration.
* **Baselines** run their official code with the repositories' default
  training schedules (2DGS 30k iterations, SuGaR `long` refinement). SuGaR's script
  holds out every 8th image by default; this is disabled, so it trains on all
  images like the others. 2DGS uses depth ratio 1 on tabletops and 0 in rooms, as
  its README recommends. Settings are logged per run (`scripts/baselines/`).
* **TripoSR** is a single-image generative model: it is the negative control.
  Its mesh is placed against the shared SfM points seen in its input image,
  never against GT: the scale is the ratio of the two RMS spreads, then rigid ICP
  is started from 24 rotations. (ICP that may also change the scale shrinks the mesh.) It appears in `per_scene.csv` and
  `summary.csv` but in no headline table or comparison.
* **Mesh orientation.** Methods differ in face winding. Every mesh is globally
  oriented once with the input cameras only (`grasp.orient_outward`).
* **Failures** are recorded (`method.json: status`, `failures.csv`) and the
  number of scenes behind every aggregate is reported (`n`).

## 2. Certificate and split

* Certificate (Eq. 1, `certificate.py`).
  - Evidence: COLMAP's geometric depth maps and the fused cloud with normals.
    When no depth maps exist, a z-buffer of the fused cloud is used instead.
  - A view *observes* a face when the face is in the view's frustum, faces the
    camera, and the MVS depth agrees within `max(1% depth, 2 spacings)`.
  - A view *violates* a face when the MVS depth at the face's pixel lies
    beyond the face.
  - `support = 0.5·min(k/τ_min, 1) + 0.5·k/m` and `free = v/(v+k)`, where k
    counts observing views, m candidate views, and v violating views.
  - Density and normal terms use a radius of 3 spacings.
  - View gate (`require_min_views`, on): the score is multiplied by
    `1[k ≥ τ_min]`, with τ_min = 2. Without it, density and normal agreement
    alone (w_d + w_n = 0.5 ≥ τ) could certify a face no view confirmed. The
    ablation `cert_without_gate` measures its effect.
* Weights and threshold are fit by `candor calibrate` on the synthetic
  calibration split only (disjoint seeds from the test split). The fit
  maximises AP against the *accurate* label with w_s + w_d + w_n = 1 (AP ignores
  the scale), picks τ as the lowest positive threshold
  with pooled precision ≥ 0.95, and reports leave-one-scene-out results and an
  isotonic map. The defaults (0.45, 0.35, 0.15, 0.20; τ = 0.45) are the
  submission's values and are used only when no calibration file is given.
* Split (`split.py`). `collision_mode = "subset"`: M_c is exactly the certified
  faces of M_v. The guarantee "every point of M_c lies on a certified face of
  M_v" is checked by sampling and reported (`split.guarantee`). Hole closing
  is off (`close_holes_max_faces = 0`); if enabled, the number of uncertified
  faces it adds is reported. There is no convex-hull fallback. Below
  `min_certified_faces` the split reports `status = "abstain"`.

## 3. Metrics

All distances are exact point-to-triangle distances in metres. The threshold τ
is 5 mm for synthetic scenes and 5 cm for rooms (`scene.json: eval_threshold`).

**Geometry** (`evaluation/geometry.py`). 200k area-uniform samples on each
surface.
- *Accuracy* is the mean distance from prediction samples to GT and
  *completeness* the reverse; Chamfer is their mean; precision, recall and F
  are at τ.
- Prediction samples outside the GT bounding box (expanded by 5% of its
  diagonal) are excluded from accuracy and precision. Their area fraction is
  reported as `outside_frac`, so floaters can neither dominate nor hide.
- Rows: every method's mesh; `candor/M_v` (the unmodified classical baseline);
  `candor/M_c`; and `<method>/certified` (the plug-in certificate's certified
  subset of a baseline mesh, with `area_coverage`).

**Support surfaces** (one definition). GT samples whose normal is within 20°
of gravity-up are support samples (floors, table tops, seats, shelves).
- `support_recall` is the fraction of support samples with predicted surface
  within τ.
- `support_normal_err_deg` is the mean unoriented normal angle between the
  closest predicted face and GT, over recalled samples only.

The submission used two different definitions in text and code (bottom 12% of
faces by height vs. nearest GT normal); both are gone.

**Confidence estimators** (`evaluation/confidence.py`). Per face of the
evaluated mesh:
- `accurate`: distance to GT ≤ τ and normal within 30° of the GT normal. This
  is the label a contact certificate should predict.
- `position`: distance to GT ≤ τ only. The normal condition of `accurate` favours
  scores that use surface normals, such as the certificate, so AUROC against this
  label is reported next to the main one.
- `observed`: depth-consistent with GT surface in ≥ 1 GT view; reported for
  continuity.

All metrics are face-area weighted:
- AP and AUROC for all three labels.
- Risk–coverage: AURC and E-AURC (0 = oracle ranking) with risk =
  1 − accurate, and the same with the distance error (a sparsification /
  AUSE-type measure).
- Calibration: ECE (10 bins) and Brier score, raw and after the isotonic map
  fitted on the calibration split. Every estimator gets its own map.
- The same with a strict label (0.4 τ), and on thin plates only.
- Spearman correlation of score and −distance.
- Precision, recall and coverage at the threshold.

Each estimator is compared with every other at the *same coverage*: its
threshold is the score quantile that keeps the area fraction the certificate
keeps at τ. Ties are broken at random (seeded), so tied scores cannot exceed
that coverage. The estimators:
- `random`
- `view_count` (agreeing views, k/(k+2))
- `support_only` (the support term alone)
- `cloud_distance` (exp(−d/2s) to the fused cloud)
- `poisson_density` (Poisson's own trimming signal)
- `bootstrap_poisson` (disagreement across Poisson meshes rebuilt from
  random 70% subsets of the MVS cloud; a post-hoc perturbation estimate in the spirit
  of Bayes' Rays)
- `bayesrays` (Goli et al., CVPR 2024: official code on a nerfacto model of the
  shared images and poses, read at the face centres)
- `vggt` (depth confidence of VGGT, averaged over the views that see the face)
- `cert_without_<term>` (the certificate with one term removed)

**Grasping** (`grasp.py`, `evaluation/grasp.py`).
- Planner: antipodal pairs within the friction cone (μ = 0.5), width ≤ 8 cm.
  The approach must be collision-free for a box model of a Panda-like hand,
  including a 6 cm straight-line approach sweep, against the *whole* mesh.
- Patch confidence: the face score that 95% of the area within the pad radius
  (8 mm) of a contact reaches, for the worse of the two pads. The rule is the same
  for every estimator. It replaced the minimum over faces, which depends on how
  finely a mesh is triangulated, after inspecting calibration scenes only.
- Policies, per mesh:
  - `quality`: antipodal quality only, i.e. what the mesh alone offers; for
    `candor/M_v` this is the classical pipeline.
  - `certificate`: grasps with patch confidence ≥ τ, ranked by quality (for
    `candor/M_v` this is CANDOR; for baselines, the plug-in certificate).
  - One policy per alternative estimator, at matched coverage.
- GT verification: the same gripper replayed on the GT mesh. Outcomes are
  `collision`, `no_contact` (a pad closes on air: the grasp targeted
  hallucinated geometry), `no_force_closure` (the GT contacts are outside the
  friction cones), or `success`.
- Reported: success@{1,5,10,25} after 1.5 cm NMS, abstention, the outcome
  breakdown, and grasp-level AP/AUROC of every patch confidence against GT
  success.
- Per object (scenes with labelled objects): each policy picks one grasp per
  object or abstains. Success, failure and abstention are fractions of all
  objects and sum to one.
- Physics (synthetic only, `evaluation/physics.py`): MuJoCo executes each
  policy's pick for each object. The hand approaches, closes with 20 N per finger and
  lifts 10 cm; success means the object rises at least 5 cm and stays.

**Cost.** Wall time, peak RSS (process and children) and peak GPU memory
(nvidia-smi, device-wide; run one job per GPU) per stage and method.

## 4. Statistics (`evaluation/stats.py`, `report.py`)

* The unit of analysis is the scene. Aggregates are means with 95% percentile
  bootstrap CIs (10k resamples).
* Comparisons are paired over the scenes where both entries exist:
  - mean difference with bootstrap CI;
  - **ratio of means** with paired-bootstrap CI, never a mean of per-scene or
    per-baseline ratios;
  - win/tie counts;
  - Wilcoxon signed-rank p, Holm-adjusted within each (dataset, section,
    metric) family.
* Families compared:
  - `candor/M_c` vs `candor/M_v` (the split alone);
  - `candor/M_v` vs each baseline mesh;
  - `X/certified` vs `X` (plug-in certificate);
  - the CANDOR grasp policy vs every other policy;
  - the certificate vs every other estimator on the same mesh.

## 5. Splits

`configs/splits/`:
- `synthetic_calib.txt` (seeds 0–9): calibration only.
- `synthetic_test.txt` (seeds 100–139).
- `scannet_test.txt`: 30 distinct rooms from the official validation list,
  one scan each.
- `graspnet_test.txt`: 30 scenes, ten per official test split.
- `replica_test.txt`: 10 scenes.

Coverage ablations are separate synthetic sets generated with
`--yaw-span 120` and `360`.
