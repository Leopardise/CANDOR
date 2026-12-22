"""Real-robot trials: blinded, randomised grasp lists and their paired analysis.

Works with any parallel-jaw arm: ``plan_trials`` writes gripper poses, the arm's
own software executes them, and the operator records the outcome. The operator
sees trial ids only; which policy chose a grasp is in a separate key file, so
the outcome cannot be judged with the policy in mind. A grasp chosen by several
policies is executed once and counts for each of them; abstentions are kept.

Poses are in the scene frame, i.e. the frame of the camera poses given to
``candor prepare images --poses`` (use the robot base frame, in metres).
Columns of the 3x3 rotation: x = closing axis, z = approach direction. The
position is the point midway between the finger pads.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .config import PipelineConfig
from .evaluation.confidence import threshold_at_coverage
from .evaluation.stats import bootstrap_ci, paired_comparison
from .grasp import Grasps, _frames, rank_grasps
from .io import dump_json, ensure_dir, load_json
from .pipeline import CERT, SceneRun, _all_confidences

OUTCOMES = ("success", "failure", "void")  # void: hardware fault or unreachable pose, excluded and reported
POSE = [f"r{i}{j}" for i in range(3) for j in range(3)]
FIELDS = ["trial", "scene", "x", "y", "z", *POSE, "pre_x", "pre_y", "pre_z", "open_width_m", "outcome", "note"]


def plan_trials(
    scenes: list, cfg: PipelineConfig, policies: tuple[str, ...], out: str | Path, seed: int = 0
) -> list[dict]:
    """First grasp of every policy on CANDOR's mesh of every scene -> ``trials.csv`` and ``key.json``."""
    out = ensure_dir(out)
    if (out / "trials.csv").exists():
        raise FileExistsError(f"{out / 'trials.csv'} exists; recorded outcomes are never overwritten")
    rng = np.random.default_rng(seed)
    choices, picks = [], []
    for scene in scenes:
        run = SceneRun(scene, cfg)
        d = run.method_dir("candor")
        areas = run.mesh("candor").face_areas()
        confs = _all_confidences(d)
        coverage = float(areas[confs[CERT] >= cfg.certificate.threshold].sum() / areas.sum())
        data = np.load(d / "grasps.npz")
        grasps = Grasps.from_npz(data)
        first: dict[int, list[str]] = {}
        for policy in policies:
            if policy == "quality":
                order = rank_grasps(grasps, "quality", k_max=1)
            else:
                t = cfg.certificate.threshold
                if policy != CERT:
                    t = threshold_at_coverage(confs[policy], areas, coverage)
                order = rank_grasps(grasps, "certified", data[f"conf__{policy}"], t, k_max=1)
            if len(order):
                first.setdefault(int(order[0]), []).append(policy)
            else:
                choices.append({"scene": scene.name, "policy": policy, "trial": None})
        picks += [(scene.name, grasps.subset(np.array([i])), names) for i, names in first.items()]
    rows = []
    for n, k in enumerate(rng.permutation(len(picks)), start=1):
        scene_name, g, names = picks[k]
        pos, pre = g.center[0], g.center[0] - cfg.grasp.gripper.approach_distance * g.approach[0]
        R = _frames(g.axis, g.approach)[0]
        values = [n, scene_name, *pos, *R.reshape(-1), *pre, g.open_width[0]]
        rows.append(dict(zip(FIELDS, [*(f"{v:.6f}" if isinstance(v, float) else v for v in values), "", ""])))
        choices += [{"scene": scene_name, "policy": p, "trial": n} for p in names]
    with open(out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    dump_json(out / "key.json", {"policies": list(policies), "seed": seed, "choices": choices})
    return rows


def score_trials(trials_dir: str | Path) -> dict:
    """Success / failure / abstention per policy, and the certificate against every other policy, paired by scene."""
    trials_dir = Path(trials_dir)
    with open(trials_dir / "trials.csv", newline="") as f:
        outcome = {int(r["trial"]): r["outcome"].strip().lower() for r in csv.DictReader(f)}
    bad = sorted(t for t, o in outcome.items() if o not in OUTCOMES)
    if bad:
        raise ValueError(f"outcome must be one of {OUTCOMES}; missing or invalid for trials {bad}")
    key = load_json(trials_dir / "key.json")
    void = {c["scene"] for c in key["choices"] if c["trial"] and outcome[c["trial"]] == "void"}
    result: dict = {"void_scenes": sorted(void), "policies": {}, "comparisons": {}}
    values: dict[str, dict[str, np.ndarray]] = {}
    for policy in key["policies"]:
        trials = {c["scene"]: c["trial"] for c in key["choices"] if c["policy"] == policy and c["scene"] not in void}
        got = ["abstain" if trials[s] is None else outcome[trials[s]] for s in sorted(trials)]
        values[policy] = {o: np.array([g == o for g in got], dtype=float) for o in ("success", "failure", "abstain")}
        result["policies"][policy] = {
            "n_scenes": len(got),
            **{o: dict(zip(("mean", "ci_lo", "ci_hi"), bootstrap_ci(v))) for o, v in values[policy].items()},
        }
    for policy in key["policies"]:
        if policy != CERT and CERT in values:
            result["comparisons"][policy] = {
                o: paired_comparison(values[CERT][o], values[policy][o], lower_is_better=o == "failure")
                for o in ("success", "failure")
            }
    dump_json(trials_dir / "summary.json", result)
    return result
