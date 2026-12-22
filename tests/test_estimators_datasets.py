"""External estimators (frame conversions and read-out) and the GraspNet-1Billion loader, on fake data."""

import struct

import numpy as np
import trimesh

from candor.camera import orbit_cameras, rotmat_to_qvec
from candor.config import CertificateConfig
from candor.datasets.graspnet import prepare_graspnet
from candor.datasets.meshes import inside_out_cameras, scannet_frames
from candor.estimators import bayesrays_queries, bayesrays_scores, vggt_scores, write_nerfstudio_dataset
from candor.geometry import TriMesh, merge_meshes
from candor.io import load_json, save_image, save_mesh
from candor.raycast import RayCaster

UP = np.array([0.0, 0.0, 1.0])


def _box_and_cameras():
    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1]).subdivide().subdivide()
    mesh = TriMesh(np.asarray(box.vertices) + [1.0, 2.0, 3.0], np.asarray(box.faces))
    cams = orbit_cameras(np.array([1.0, 2.0, 3.0]), 0.5, UP, 8, 64, 48, 50.0, yaw_span_deg=90, pitch_deg=30.0)
    return mesh, cams


def test_nerfstudio_poses_and_queries_share_one_frame(tmp_path):
    mesh, cams = _box_and_cameras()
    frames = load_json(write_nerfstudio_dataset(cams, tmp_path, tmp_path / "ns"))["frames"]
    c2w = np.array([f["transform_matrix"] for f in frames])
    assert np.isclose(np.abs(c2w[:, :3, 3]).max(), 1.0)
    # projecting a normalised query with the OpenGL pose must hit the pixel of the original camera
    q = bayesrays_queries(mesh, cams).astype(float)
    for cam, T in zip(cams, c2w):
        x = (q - T[:3, 3]) @ T[:3, :3] * [1, -1, -1]
        uv = x[:, :2] / x[:, 2:] * [cam.K[0, 0], cam.K[1, 1]] + cam.K[:2, 2]
        assert np.allclose(uv, cam.project(mesh.face_centers())[0], atol=1e-2)


def test_bayesrays_scores_decrease_with_uncertainty():
    s = bayesrays_scores(np.array([-12.0, -3.0, 0.0, 6.0]))
    assert np.allclose(s, [1.0, 1.0, 2 / 3, 0.0])


def test_vggt_scores_follow_visibility(tmp_path):
    mesh, cams = _box_and_cameras()
    for cam in cams:
        np.save(tmp_path / f"{cam.name}.npy", np.full((24, 32), 5.0))  # any resolution
    s = vggt_scores(mesh, cams, tmp_path, spacing=0.002, cfg=CertificateConfig())
    n = mesh.face_normals()
    top = s[n[:, 2] > 0.9]  # seen: 1 - 1/5, except where a 2-pixel z-buffer misses a silhouette face
    assert np.mean(np.isclose(top, 0.8)) > 0.9 and np.all(np.isclose(top, 0.8) | (top == 0.0))
    assert np.all(s[n[:, 2] < -0.9] == 0.0)  # bottom: never seen


def test_graspnet_scene_is_in_the_table_frame(tmp_path):
    cams = orbit_cameras(np.zeros(3), 0.6, UP, 4, 64, 48, 60.0, yaw_span_deg=90)
    c2w = []
    for cam in cams:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cam.R.T, cam.center
        c2w.append(T)
    src = tmp_path / "gn" / "scenes" / "scene_0100" / "realsense"
    for i in range(4):
        save_image(src / "rgb" / f"{i:04d}.png", np.zeros((48, 64, 3)))
    np.save(src / "cam0_wrt_table.npy", c2w[0])
    np.save(src / "camera_poses.npy", np.array([np.linalg.inv(c2w[0]) @ T for T in c2w]))
    np.save(src / "camK.npy", cams[0].K)
    obj = np.eye(4)
    obj[:3, 3] = [0.1, -0.05, 0.02]  # resting on the table
    pose = np.linalg.inv(c2w[0]) @ obj
    q, t = rotmat_to_qvec(pose[:3, :3]), pose[:3, 3]
    (src / "annotations").mkdir()
    (src / "annotations" / "0000.xml").write_text(
        f"<scene><obj><obj_id>7</obj_id><obj_name>a</obj_name><obj_path>a</obj_path>"
        f"<pos_in_world>{t[0]} {t[1]} {t[2]}</pos_in_world>"
        f"<ori_in_world>{q[0]} {q[1]} {q[2]} {q[3]}</ori_in_world></obj></scene>"
    )
    box = trimesh.creation.box(extents=[0.04, 0.04, 0.04])
    save_mesh(tmp_path / "gn" / "models" / "007" / "nontextured.ply", TriMesh(box.vertices, box.faces))
    scene = prepare_graspnet(tmp_path / "gn", "scene_0100", tmp_path / "out", frame_step=1)
    gt, labels = scene.gt_mesh(), scene.gt_face_labels()
    assert len(labels) == gt.n_faces and scene.bounded
    centre = gt.submesh(labels == 1).vertices.mean(axis=0)
    assert np.allclose(centre, [0.1, -0.05, 0.02], atol=1e-4)
    for cam, ref in zip(scene.gt_cameras(), cams):
        assert np.allclose(cam.center, ref.center, atol=1e-6) and np.allclose(cam.R, ref.R, atol=1e-6)


def test_scannet_sens_file_and_export_agree(tmp_path):
    rng = np.random.default_rng(0)
    K = np.eye(4)
    K[:3, :3] = [[50.0, 0, 32], [0, 50, 24], [0, 0, 1]]
    export = tmp_path / "export"
    for d in ("color", "pose", "intrinsic"):
        (export / d).mkdir(parents=True)
    np.savetxt(export / "intrinsic" / "intrinsic_color.txt", K)
    frames = b""
    for i in range(12):
        T = np.eye(4)
        T[:3, 3] = rng.random(3)
        if i == 5:
            T[:] = -np.inf  # tracking lost
        save_image(export / "color" / f"{i}.jpg", rng.random((48, 64, 3)))
        np.savetxt(export / "pose" / f"{i}.txt", T)
        rgb, depth = (export / "color" / f"{i}.jpg").read_bytes(), b"x" * (i + 1)
        frames += struct.pack("<16f4Q", *T.reshape(-1), 0, 0, len(rgb), len(depth)) + rgb + depth
    header = struct.pack("<IQ4s", 4, 4, b"test") + struct.pack("<64f", *K.reshape(-1), *np.eye(4).reshape(-1).repeat(3))
    header += struct.pack("<ii4IfQ", 2, 1, 64, 48, 8, 6, 1000.0, 12)
    sens = tmp_path / "scan.sens"
    sens.write_bytes(header + frames)
    a, b = list(scannet_frames(sens, 5, 0)), list(scannet_frames(export, 5, 0))
    assert [c.name for c, _ in a] == [c.name for c, _ in b] == ["0.jpg", "10.jpg"]
    for (ca, ia), (cb, ib) in zip(a, b):
        assert np.allclose(ca.center, cb.center, atol=1e-6) and np.allclose(ca.K, cb.K) and np.array_equal(ia, ib)


def test_inside_out_cameras_stay_in_open_space():
    def box(size, centre, inward=False):
        b = trimesh.creation.box(extents=size)
        return TriMesh(np.asarray(b.vertices) + centre, np.asarray(b.faces)[:, ::-1] if inward else np.asarray(b.faces))

    room = box([6.0, 4.0, 2.6], [0, 0, 1.3], inward=True)
    pillar, table = box([1.0, 1.0, 2.6], [0, 0, 1.3]), box([1.5, 1.0, 0.8], [2, 1, 0.4])
    cams = inside_out_cameras(RayCaster(merge_meshes([room, pillar, table])), UP, 48, 64, 48, 70.0)
    c = np.array([cam.center for cam in cams])
    assert len(cams) == 48 and np.allclose(c[:, 2], 1.4, atol=0.01)
    assert np.all(np.abs(c[:, 0]) <= 2.6) and np.all(np.abs(c[:, 1]) <= 1.6)  # 0.4 m from the walls
    assert np.all(np.abs(c[:, :2]).max(axis=1) >= 0.5)  # not in the pillar
    assert not np.any((np.abs(c[:, 0] - 2) < 0.75) & (np.abs(c[:, 1] - 1) < 0.5))  # not above the table
    assert np.ptp(c[:, 0]) > 3  # spread over the room


def test_prepare_uses_the_documented_settings_of_each_dataset(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from candor import cli
    from candor.datasets import graspnet, meshes

    seen = {}
    scene = SimpleNamespace(root=tmp_path, up=np.array([0.0, 0.0, 1.0]))
    monkeypatch.setattr(graspnet, "prepare_graspnet", lambda *a: seen.update(graspnet=a[3:5]) or scene)
    monkeypatch.setattr(meshes, "prepare_real", lambda *a: seen.update({a[0]: a[5:8]}) or scene)
    common = ["--src", "s", "--name", "n", "--out", str(tmp_path)]
    cli.main(["prepare", "graspnet", *common])
    cli.main(["prepare", "scannet", "--gt-mesh", "m.ply", *common])
    assert seen == {"graspnet": (4, 1280), "scannet": (10, 300, 640)}  # docs/DATASETS.md
