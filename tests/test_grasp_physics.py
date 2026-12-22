import numpy as np
import pytest
import trimesh

from candor.config import GraspConfig
from candor.evaluation.grasp import REASONS, policy_metrics, verify_grasps
from candor.geometry import TriMesh, merge_meshes
from candor.grasp import patch_confidence, patch_faces, plan_grasps, rank_grasps
from candor.raycast import RayCaster

UP = np.array([0.0, 0.0, 1.0])


def _tabletop():
    box = trimesh.creation.box(extents=[0.05, 0.04, 0.06])
    box.apply_translation([0, 0, 0.03])
    ground = TriMesh(
        np.array([[-0.3, -0.3, 0], [0.3, -0.3, 0], [0.3, 0.3, 0], [-0.3, 0.3, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]])
    )
    objects = [{"type": "plane", "pos": [0, 0, 0]}, {"type": "box", "size": [0.025, 0.02, 0.03], "pos": [0, 0, 0.03]}]
    return merge_meshes([TriMesh(box.vertices, box.faces), ground]), objects


def test_grasps_on_gt_succeed_and_hallucinated_ones_fail():
    gt, _ = _tabletop()
    slab = trimesh.creation.box(extents=[0.03, 0.06, 0.01])
    slab.apply_translation([0.15, 0.0, 0.10])
    recon = merge_meshes([gt, TriMesh(slab.vertices, slab.faces)])
    cfg = GraspConfig(n_seeds=3000, max_candidates=400)
    grasps = plan_grasps(recon, cfg, up=UP)
    assert len(grasps) > 20
    on_slab = grasps.center[:, 0] > 0.1
    assert on_slab.any() and (~on_slab).any()
    out = verify_grasps(RayCaster(gt), grasps, cfg.gripper)
    assert out["success"][~on_slab].mean() > 0.95
    assert not out["success"][on_slab].any()
    assert np.all(out["reason"][on_slab] == REASONS.index("no_contact"))

    # a certificate that rejects the slab turns into a policy that never grasps it
    face_scores = np.r_[np.ones(gt.n_faces), np.zeros(recon.n_faces - gt.n_faces)]
    conf = patch_confidence(
        face_scores, recon.face_areas(), patch_faces(recon, grasps, cfg.gripper.pad_radius), cfg.pad_area_tolerance
    )
    assert np.all(conf[on_slab] == 0.0)
    certified = policy_metrics(grasps, out, "certified", conf, 0.5, cfg.nms_radius, (1, 5))
    assert certified["success_at_5"] == 1.0 and certified["frac_no_contact"] == 0.0
    order = rank_grasps(grasps, "certified", conf, 0.5)
    assert not on_slab[order].any()


def test_lift_test():
    pytest.importorskip("mujoco")
    from candor.evaluation.physics import lift_test

    gt, objects = _tabletop()
    cfg = GraspConfig(n_seeds=2000, max_candidates=300)
    grasps = plan_grasps(gt, cfg, up=UP)
    top = grasps.subset(rank_grasps(grasps, "quality", nms_radius=cfg.nms_radius, k_max=4))
    res = lift_test(objects, top, cfg.gripper, UP)
    assert res["success"].all() and np.all(res["lift"] > 0.09)
    air = top.subset(np.arange(2))
    air.center = air.center + np.array([0.0, 0.0, 0.3])
    assert not lift_test(objects, air, cfg.gripper, UP)["success"].any()


def test_patch_confidence_does_not_depend_on_triangulation():
    pad = lambda n: [(np.arange(n), np.arange(n))]  # noqa: E731
    for n in (100, 1000):  # the same 3% of bad area, in a coarse and in a fine mesh
        scores = np.where(np.arange(n) < 0.03 * n, 0.0, 0.9)
        assert patch_confidence(scores, np.full(n, 1.0 / n), pad(n), 0.05)[0] == 0.9
        assert patch_confidence(scores, np.full(n, 1.0 / n), pad(n), 0.0)[0] == 0.0  # the strict minimum
    scores = np.where(np.arange(100) < 10, 0.0, 0.9)  # 10% bad area is too much, on either pad
    good = np.arange(10, 100)
    assert patch_confidence(scores, np.ones(100), [(good, np.arange(100))], 0.05)[0] == 0.0
