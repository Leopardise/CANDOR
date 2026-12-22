"""End-to-end test of every stage after MVS on two small synthetic scenes.

The MVS workspace is the GT-rendered fixture from conftest.py (COLMAP is not
needed). A second, deliberately broken "method" (the GT mesh plus a floating
slab) checks that plug-in certification and evaluation treat baselines the
same way as CANDOR.
"""

import numpy as np
import pytest
import trimesh

from candor.calibrate import calibrate
from candor.geometry import TriMesh, merge_meshes
from candor.io import load_json, save_mesh
from candor.methods.base import REGISTRY, Method
from candor.pipeline import SceneRun, stage_certify, stage_evaluate, stage_grasp, stage_methods
from candor.report import aggregate, write_robustness

from .conftest import small_config


@pytest.fixture
def fake_method(synthetic_scenes, monkeypatch):
    """The GT mesh plus a floating slab, registered like any other baseline."""
    gt = {s.name: s.gt_mesh() for s in synthetic_scenes}

    class Fake(Method):
        name = "fake"

        def run(self, inp):
            slab = trimesh.creation.box(extents=[0.06, 0.06, 0.01])
            slab.apply_translation([0.25, 0.25, 0.12])
            mesh = merge_meshes([gt[inp.scene_name], TriMesh(slab.vertices, slab.faces)])
            save_mesh(inp.out_dir / "mesh.ply", mesh)
            return {}

    monkeypatch.setitem(REGISTRY, "fake", Fake)


def test_pipeline_after_mvs(synthetic_scenes, fake_method, tmp_path):
    cfg = small_config()
    cfg.methods = ("candor", "fake")
    cfg.physics = True
    for scene in synthetic_scenes:
        run = SceneRun(scene, cfg)
        stage_methods(run)
        assert load_json(run.method_dir("candor") / "method.json")["status"] == "ok"
        stage_certify(run)
        stage_grasp(run)
        stage_evaluate(run)
        res = load_json(scene.work_dir / "eval" / "metrics.json")
        assert {"candor/M_v", "candor/M_c", "fake", "fake/certified"} <= set(res["geometry"])
        assert res["split"]["guarantee"]["holds"]
        assert res["split"]["min_views_on_collision"] >= 2
        # the certified subset is more precise than the full Poisson mesh
        assert res["geometry"]["candor/M_c"]["accuracy"] <= res["geometry"]["candor/M_v"]["accuracy"]
        # plug-in certificate removes the fake slab from the baseline mesh
        assert res["geometry"]["fake/certified"]["outside_frac"] <= res["geometry"]["fake"]["outside_frac"]
        conf = res["confidence"]["candor"]
        assert {
            "certificate",
            "random",
            "support_only",
            "cloud_distance",
            "poisson_density",
            "bootstrap_poisson",
        } <= set(conf)
        assert conf["certificate"]["auroc_accurate"] > conf["random"]["auroc_accurate"]
        assert "candor/M_v|certificate" in res["grasp"] and "fake|certificate" in res["grasp"]
        assert res["failed"] == {}
        assert "candor" in res["thin"]  # every synthetic scene has a plate
        for section in ("object_grasp", "physics"):
            m = res[section]["candor/M_v|certificate"]
            names = ("yield_at_1", "failure_at_1") if section == "object_grasp" else ("lift_yield", "lift_failure")
            assert np.isclose(sum(m[k] for k in names) + m["abstain"], 1.0)
        cert_policy = res["grasp"]["fake|certificate"]
        if not cert_policy["abstain"]:
            assert cert_policy["frac_no_contact"] == 0.0

    info = aggregate(synthetic_scenes, tmp_path / "agg")
    assert info["n_scenes"] == 2 and info["n_tables"] > 0
    tex = (tmp_path / "agg" / "tables" / "synthetic_geometry.tex").read_text()
    assert r"\toprule" in tex and "CANDOR" in tex

    from candor.figures import make_figures

    figs = make_figures(synthetic_scenes, tmp_path / "agg" / "summary.csv", tmp_path / "figs")
    assert any(f.name.startswith("risk_coverage") for f in figs)
    assert any(f.name.startswith("grasp_outcomes") for f in figs)

    res = calibrate(synthetic_scenes, tmp_path / "weights.json", step=0.3)
    assert len(res["loso"]) == 2 and 0.0 < res["threshold"] <= 1.0
    assert np.isfinite(res["pooled_ap"])
    assert {"certificate", "view_count", "bootstrap_poisson"} <= set(res["isotonic"])

    table = write_robustness(
        [("fixture", tmp_path / "agg" / "summary.csv"), ("refit", tmp_path / "weights.json")], tmp_path / "r.tex"
    ).read_text()
    assert table.count(" \\\\\n") == 3 and "fixture" in table
