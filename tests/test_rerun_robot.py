"""Re-running with calibrated weights, refusing to mix settings, and the robot-trial files."""

import numpy as np
import pytest

from candor.config import apply_weights_file
from candor.io import dump_json, load_json
from candor.pipeline import SceneRun, stage_certify, stage_evaluate, stage_grasp, stage_methods
from candor.robot import plan_trials, score_trials

from .conftest import small_config

STAGES = (stage_methods, stage_certify, stage_grasp, stage_evaluate)


def test_new_weights_and_robot_trials(synthetic_scenes, tmp_path):
    scene = synthetic_scenes[0]
    cfg = small_config()
    for stage in STAGES:
        stage(SceneRun(scene, cfg))
    line = {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    dump_json(
        tmp_path / "weights.json",
        {
            "weights": {"support": 0.5, "density": 0.3, "normal": 0.2, "freespace": 0.1},
            "threshold": 0.6,
            "isotonic": {"certificate": line, "bootstrap_poisson": line},
        },
    )

    # new weights: the CPU stages notice and recompute, and calibrated errors appear
    before = load_json(scene.work_dir / "eval" / "metrics.json")
    cfg.certificate.weights_file = str(tmp_path / "weights.json")
    apply_weights_file(cfg.certificate, cfg.certificate.weights_file)
    run = SceneRun(scene, cfg)
    for stage in STAGES:
        stage(run)
    after = load_json(scene.work_dir / "eval" / "metrics.json")
    assert after["key"] != before["key"] and after["split"]["min_views_on_collision"] >= 2
    assert "ece_cal" in after["confidence"]["candor"]["bootstrap_poisson"]
    cfg.poisson.depth += 1  # a reconstruction setting: refuse to mix
    with pytest.raises(RuntimeError, match="other settings"):
        stage_methods(SceneRun(scene, cfg))
    cfg.poisson.depth -= 1

    # robot trials: plan, refuse to overwrite, record, score
    rows = plan_trials([scene], cfg, ("quality", "certificate", "view_count"), tmp_path / "robot")
    with pytest.raises(FileExistsError):
        plan_trials([scene], cfg, ("quality",), tmp_path / "robot")
    R = np.array([[float(rows[0][f"r{i}{j}"]) for j in range(3)] for i in range(3)])
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-4) and np.linalg.det(R) > 0
    with pytest.raises(ValueError):
        score_trials(tmp_path / "robot")
    csv_path = tmp_path / "robot" / "trials.csv"
    csv_path.write_text(csv_path.read_text().replace(",,", ",success,"))
    scored = score_trials(tmp_path / "robot")["policies"]
    for p in scored.values():
        assert np.isclose(p["success"]["mean"] + p["abstain"]["mean"], 1.0)
