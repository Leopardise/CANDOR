"""COLMAP wrapper: version-tolerant option names, command construction, DB re-keying."""

import sqlite3

import numpy as np
import pytest

from candor.camera import model_from_cameras, orbit_cameras, read_model
from candor.config import ColmapConfig, PoissonConfig
from candor.reconstruct import Colmap, ColmapError, poisson_mesh, write_known_pose_model


def _fake_colmap(tmp_path, new_names: bool):
    prefix = "FeatureExtraction" if new_names else "SiftExtraction"
    script = tmp_path / "colmap"
    script.write_text(f"""#!/usr/bin/env bash
if [[ "$2" == "-h" ]]; then
  echo "  --database_path arg"
  echo "  --{prefix}.use_gpu arg (=1)"
  echo "  --{prefix}.max_image_size arg"
  echo "  --SiftExtraction.max_num_features arg"
  exit 0
fi
echo "$@" >> "{tmp_path}/calls.txt"
[[ "$1" == "fail" ]] && exit 3
exit 0
""")
    script.chmod(0o755)
    return Colmap(ColmapConfig(binary=str(script)), log_dir=tmp_path / "logs")


@pytest.mark.parametrize("new_names", [True, False])
def test_option_resolution_and_command(tmp_path, new_names):
    colmap = _fake_colmap(tmp_path, new_names)
    expected = "FeatureExtraction.use_gpu" if new_names else "SiftExtraction.use_gpu"
    assert colmap.resolve("feature_extractor", "extract.use_gpu") == expected
    assert colmap.resolve("feature_extractor", "extract.gpu_index") is None  # unsupported -> dropped
    colmap.run(
        "feature_extractor", {"database_path": "db", "extract.use_gpu": True, "extract.gpu_index": "0", "skip_me": None}
    )
    call = (tmp_path / "calls.txt").read_text().split()
    assert call[0] == "feature_extractor" and f"--{expected}" in call and "1" in call
    assert not any("gpu_index" in c or "skip_me" in c for c in call)
    with pytest.raises(ColmapError):
        colmap.run("fail", {})


def test_known_pose_model_is_rekeyed_to_database_ids(tmp_path):
    cams = orbit_cameras(np.zeros(3), 1.0, np.array([0, 0, 1.0]), 4, 64, 48, 60.0)
    known = model_from_cameras(cams, shared_intrinsics=True)
    db = tmp_path / "database.db"
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, "
            "height INTEGER, params BLOB, prior_focal_length INTEGER)"
        )
        con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        con.execute("INSERT INTO cameras VALUES (7, 2, 64, 48, ?, 0)", (np.zeros(4).tobytes(),))
        # database ids differ from the known model's ids and order
        for iid, cam in zip((40, 30, 20, 10), cams):
            con.execute("INSERT INTO images VALUES (?, ?, 7)", (iid, cam.name))
    model = write_known_pose_model(db, known, tmp_path / "keyed")
    assert set(model.images) == {10, 20, 30, 40} and set(model.cameras) == {7}
    back = read_model(tmp_path / "keyed").to_cameras()
    for cam in cams:
        match = next(c for c in back if c.name == cam.name)
        assert np.allclose(match.R, cam.R, atol=1e-8) and np.allclose(match.K, cam.K)
    with sqlite3.connect(db) as con:
        model_id, params = con.execute("SELECT model, params FROM cameras WHERE camera_id=7").fetchone()
    assert model_id == 1 and np.allclose(np.frombuffer(params), [cams[0].K[0, 0], cams[0].K[1, 1], 32, 24])


def test_poisson_mesh_on_sphere():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(20000, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    mesh, density = poisson_mesh(p, p.copy(), PoissonConfig(depth=6, min_points=100))
    r = np.linalg.norm(mesh.vertices, axis=1)
    assert len(density) == len(mesh.vertices)
    assert np.abs(r - 1).mean() < 0.02
    with pytest.raises(ValueError):
        poisson_mesh(p[:10], None, PoissonConfig())
