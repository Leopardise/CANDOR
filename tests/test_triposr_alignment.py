"""Placement of the TripoSR mesh, and orientation of degenerate meshes."""

import numpy as np
import pytest

from candor.geometry import TriMesh
from candor.grasp import orient_outward
from candor.methods.external import align_scaled_icp


def _surface(rng, lo, hi, n):
    p = rng.uniform(lo, hi, (n, 3))
    axis, side = rng.integers(0, 3, n), rng.integers(0, 2, n)
    p[np.arange(n), axis] = np.where(side, np.asarray(hi)[axis], np.asarray(lo)[axis])
    return p


@pytest.fixture
def block():
    rng = np.random.default_rng(0)
    return np.r_[_surface(rng, [0, 0, 0], [1, 0.4, 0.3], 6000), _surface(rng, [0, 0, 0.3], [0.3, 0.4, 0.9], 4000)]


def test_recovers_a_known_similarity(block):
    a = np.radians(100)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    truth = 0.3 * block @ R.T + [0.1, 0.2, 0.3]
    T, _ = align_scaled_icp(block, truth[::3])
    assert np.abs(block @ T[:3, :3].T + T[:3, 3] - truth).max() < 0.005


def test_does_not_shrink_when_the_shapes_differ(block):
    rng = np.random.default_rng(1)
    dst = np.c_[rng.uniform(-0.2, 0.2, (3000, 2)), rng.normal(0, 0.01, 3000)]  # a table top, unlike the block
    T, _ = align_scaled_icp(block, dst)
    placed = block @ T[:3, :3].T + T[:3, 3]
    spread = [np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()) for p in (placed, dst)]
    assert spread[0] == pytest.approx(spread[1], rel=0.05)


def test_orientation_accepts_meshes_with_zero_area_faces():
    cams = np.array([[0.0, 0.0, 5.0]])
    point = TriMesh(np.zeros((3, 3)), np.array([[0, 1, 2]]))
    assert orient_outward(point, cams).n_faces == 1
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    away = TriMesh(v, np.array([[0, 2, 1], [0, 0, 0]]))  # one face pointing away from the camera, one collapsed
    assert orient_outward(away, cams).face_normals()[0, 2] > 0.9
