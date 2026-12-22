import numpy as np

from candor.camera import (
    Camera,
    look_at,
    model_from_cameras,
    orbit_cameras,
    qvec_to_rotmat,
    read_model,
    rotmat_to_qvec,
    write_model_txt,
)
from candor.geometry import TriMesh
from candor.io import load_mesh, read_colmap_array, write_colmap_array
from candor.raycast import RayCaster


def test_quaternion_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = qvec_to_rotmat(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert np.allclose(qvec_to_rotmat(rotmat_to_qvec(R)), R, atol=1e-10)


def test_look_at_projects_target_to_principal_point():
    R, t = look_at(np.array([1.0, 2.0, 3.0]), np.zeros(3), np.array([0.0, 0.0, 1.0]))
    cam = Camera("a.png", np.array([[100, 0, 50], [0, 100, 40], [0, 0, 1.0]]), R, t, 100, 80)
    uv, z = cam.project(np.zeros((1, 3)))
    assert np.allclose(uv, [[50, 40]]) and z[0] > 0
    assert np.allclose(cam.center, [1, 2, 3])


def test_colmap_text_roundtrip(tmp_path):
    cams = orbit_cameras(np.zeros(3), 1.0, np.array([0, 0, 1.0]), 5, 64, 48, 60.0, yaw_span_deg=180)
    model = model_from_cameras(cams, shared_intrinsics=True)
    model.points_xyz = np.random.default_rng(0).normal(size=(10, 3))
    model.points_rgb = np.zeros((10, 3), dtype=np.uint8)
    write_model_txt(model, tmp_path)
    back = read_model(tmp_path)
    assert len(back.cameras) == 1 and len(back.images) == 5
    assert np.allclose(back.points_xyz, model.points_xyz, atol=1e-6)
    for a, b in zip(cams, back.to_cameras()):
        assert a.name == b.name
        assert np.allclose(a.K, b.K) and np.allclose(a.R, b.R, atol=1e-8) and np.allclose(a.t, b.t, atol=1e-8)


def test_colmap_array_roundtrip(tmp_path):
    arr = np.random.default_rng(0).random((7, 11)).astype(np.float32)
    write_colmap_array(tmp_path / "d.bin", arr)
    assert np.array_equal(read_colmap_array(tmp_path / "d.bin"), arr)


def test_render_depth_matches_plane_distance():
    plane = TriMesh(np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]))
    R, t = look_at(np.array([0, 0, 2.0]), np.zeros(3), np.array([0, 1.0, 0]))
    cam = Camera("a.png", np.array([[50, 0, 32], [0, 50, 24], [0, 0, 1.0]]), R, t, 64, 48)
    depth, face = RayCaster(plane).render_depth(cam, step=2)
    assert depth.shape == (24, 32) and np.all(face >= 0)
    assert np.allclose(depth, 2.0, atol=1e-5)  # z-depth, not ray length


def test_raycast_barycentrics():
    tri = TriMesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([[0, 1, 2]]))
    res = RayCaster(tri).cast(np.array([[0.2, 0.3, 1.0]]), np.array([[0, 0, -1.0]]))
    u, v = res["uv"][0]
    hit = (1 - u - v) * tri.vertices[0] + u * tri.vertices[1] + v * tri.vertices[2]
    assert np.allclose(hit, [0.2, 0.3, 0.0], atol=1e-6)


def test_ply_with_polygons_is_loaded_completely(tmp_path):
    """Open3D silently returns a fragment when it cannot split a polygon; Replica's meshes are quads."""
    n = 6
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    verts = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3).astype("<f4")
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).reshape(-1)
    quads = np.stack([i, i + 1, i + n + 1, i + n], axis=1).astype("<i4")
    quads[7] = quads[7, 0]  # degenerate, cannot be split
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(verts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(quads)}\nproperty list uint8 int vertex_indices\nend_header\n"
    )
    body = b"".join(b"\x04" + q.tobytes() for q in quads)
    (tmp_path / "quads.ply").write_bytes(header.encode() + verts.tobytes() + body)
    mesh = load_mesh(tmp_path / "quads.ply")
    assert mesh.n_faces == 2 * len(quads) and len(mesh.vertices) == n * n
