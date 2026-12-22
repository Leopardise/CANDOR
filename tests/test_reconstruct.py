"""COLMAP wrapper: version-tolerant option names, command construction, DB re-keying."""

import shutil
import sqlite3
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from candor.camera import model_from_cameras, orbit_cameras, qvec_to_rotmat, read_model, write_model_txt
from candor.config import ColmapConfig, PoissonConfig
from candor.reconstruct import Colmap, ColmapError, align_to_reference, poisson_mesh, write_known_pose_model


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


def _moved_cameras():
    """Reference cameras, and the same ones in an arbitrary frame and scale (as SfM returns them)."""
    ref = orbit_cameras(np.zeros(3), 1.0, np.array([0, 0, 1.0]), 8, 64, 48, 60.0)
    R, s, t = qvec_to_rotmat(np.array([0.5, 0.1, -0.7, 0.5]) / np.linalg.norm([0.5, 0.1, -0.7, 0.5])), 3.7, np.ones(3)
    moved = [replace(c, R=c.R @ R.T, t=s * c.t - c.R @ R.T @ t) for c in ref]  # x_moved = s R x + t
    return ref, moved


def test_alignment_transform_maps_sfm_cameras_onto_the_reference(tmp_path):
    ref, moved = _moved_cameras()
    write_model_txt(model_from_cameras(moved), tmp_path / "raw")
    info = align_to_reference(
        _fake_colmap(tmp_path, True), tmp_path / "raw", model_from_cameras(ref), tmp_path / "sfm" / "sparse"
    )
    s, *rest = (float(v) for v in (tmp_path / "sfm" / "alignment.txt").read_text().split())
    R, t = qvec_to_rotmat(np.array(rest[:4])), np.array(rest[4:])
    for a, b in zip(moved, ref):
        assert np.allclose(s * R @ a.center + t, b.center, atol=1e-8)
    assert np.isclose(info["scale"], 1 / 3.7) and info["median_center_error"] < 1e-8
    assert "model_transformer" in (tmp_path / "calls.txt").read_text()


@pytest.mark.skipif(shutil.which("colmap") is None, reason="needs COLMAP")
def test_alignment_keeps_the_image_observations(tmp_path):
    """PatchMatch chooses its source views from the observations; without them it computes no depth map."""
    ref, moved = _moved_cameras()
    raw = tmp_path / "raw"
    write_model_txt(model_from_cameras(moved), raw)
    ids = {name: iid for iid, (name, *_) in read_model(raw).images.items()}
    lines = [ln for ln in (raw / "images.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    (raw / "images.txt").write_text("".join(f"{ln}\n32.0 24.0 1\n" for ln in lines))  # every image sees point 1
    track = " ".join(f"{i} 0" for i in ids.values())
    (raw / "points3D.txt").write_text(f"1 1.0 1.0 1.0 255 255 255 0.5 {track}\n")
    out = tmp_path / "sfm" / "sparse"
    align_to_reference(Colmap(ColmapConfig(), log_dir=tmp_path / "logs"), raw, model_from_cameras(ref), out)
    for a, b in zip(sorted(read_model(out).to_cameras(), key=lambda c: c.name), sorted(ref, key=lambda c: c.name)):
        assert np.allclose(a.center, b.center, atol=1e-6) and np.allclose(a.R, b.R, atol=1e-6)
    txt = tmp_path / "txt"
    txt.mkdir()
    subprocess.run(
        ["colmap", "model_converter", "--input_path", out, "--output_path", txt, "--output_type", "TXT"],
        check=True, capture_output=True,
    )  # fmt: skip
    point = [ln for ln in (txt / "points3D.txt").read_text().splitlines() if not ln.startswith("#")]
    assert len(point) == 1 and len(point[0].split()) == 8 + 2 * len(ref)
