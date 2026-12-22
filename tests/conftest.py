"""Shared fixtures.

``fake_mvs_workspace`` stands in for COLMAP's dense output so that every stage
after MVS can be tested without COLMAP or a GPU. It renders noisy depth maps
of the GT mesh from the input cameras (so unseen surfaces get no evidence,
exactly as with real MVS) and back-projects them into a fused cloud.
It is a TEST FIXTURE ONLY: the benchmark never builds evidence from GT.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from candor.camera import model_from_cameras, write_model_txt
from candor.config import PipelineConfig
from candor.datasets.scene import Scene
from candor.datasets.synthetic import SyntheticConfig, make_scene
from candor.geometry import unit
from candor.io import ensure_dir, save_cloud, write_colmap_array
from candor.raycast import RayCaster

SMALL = SyntheticConfig(n_objects=(2, 3), n_views=16, width=240, height=180, supersample=1, noise_std=0.0)


def fake_mvs_workspace(scene: Scene, dense_dir: Path, depth_noise: float = 0.0005, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    gt = scene.gt_mesh()
    caster = RayCaster(gt)
    cams = scene.input_cameras()
    if dense_dir.exists():
        shutil.rmtree(dense_dir)
    ensure_dir(dense_dir / "stereo" / "depth_maps")
    shutil.copytree(scene.images_dir, dense_dir / "images")
    write_model_txt(model_from_cameras(cams), dense_dir / "sparse")
    pts, nrm = [], []
    for cam in cams:
        depth, face = caster.render_depth(cam, step=1)
        hit = depth > 0
        depth = np.where(hit, depth + rng.normal(0, depth_noise, depth.shape), 0.0)
        write_colmap_array(dense_dir / "stereo" / "depth_maps" / f"{cam.name}.geometric.bin", depth)
        dirs, dz, _ = cam.pixel_rays(1)
        m = hit.reshape(-1)
        p = cam.center + dirs[m] * (depth.reshape(-1)[m] / dz[m])[:, None]
        n = gt.face_normals()[face.reshape(-1)[m]]
        n = np.where(((cam.center - p) * n).sum(1, keepdims=True) < 0, -n, n)
        keep = rng.random(len(p)) < 0.25
        pts.append(p[keep])
        nrm.append(n[keep])
    save_cloud(dense_dir / "fused.ply", np.concatenate(pts), unit(np.concatenate(nrm)))


def small_config() -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.methods = ("candor",)
    cfg.poisson.depth = 8
    cfg.poisson.min_points = 200
    cfg.eval.n_samples = 20_000
    cfg.eval.bootstrap_meshes = 2
    cfg.grasp.n_seeds = 1500
    cfg.grasp.max_candidates = 300
    return cfg


@pytest.fixture(scope="session")
def synthetic_scenes(tmp_path_factory) -> list[Scene]:
    root = tmp_path_factory.mktemp("scenes")
    scenes = []
    for seed in (0, 1):
        scene = make_scene(root / f"synth_{seed:03d}", f"synth_{seed:03d}", seed, SMALL)
        fake_mvs_workspace(scene, scene.work_dir / "mvs", seed=seed)
        scenes.append(scene)
    return scenes
