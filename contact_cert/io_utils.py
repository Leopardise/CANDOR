"""I/O helpers for meshes, clouds, and experiment artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_mesh(path: Path | str) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) == 0:
        raise FileNotFoundError(f"Empty or missing mesh: {path}")
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return mesh


def load_cloud(path: Path | str) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(str(path))
    if len(pcd.points) == 0:
        raise FileNotFoundError(f"Empty or missing cloud: {path}")
    return pcd


def save_mesh(path: Path | str, mesh: o3d.geometry.TriangleMesh) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_colors=True)


def save_cloud(path: Path | str, cloud: o3d.geometry.PointCloud) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    o3d.io.write_point_cloud(str(path), cloud)


def face_centers_normals(
    mesh: o3d.geometry.TriangleMesh,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (N,3) face centers and unit face normals."""
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    if len(faces) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    tri = verts[faces]
    centers = tri.mean(axis=1)
    if mesh.has_triangle_normals():
        normals = np.asarray(mesh.triangle_normals)
    else:
        e1 = tri[:, 1] - tri[:, 0]
        e2 = tri[:, 2] - tri[:, 0]
        normals = np.cross(e1, e2)
    nn = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    normals = normals / nn
    return centers.astype(np.float64), normals.astype(np.float64)


def colorize_mesh_by_score(
    mesh: o3d.geometry.TriangleMesh,
    face_score: np.ndarray,
    cmap: str = "cert",
) -> o3d.geometry.TriangleMesh:
    """Vertex colors from face scores (averaging incident faces)."""
    out = o3d.geometry.TriangleMesh(mesh)
    faces = np.asarray(out.triangles)
    n_v = len(out.vertices)
    acc = np.zeros(n_v, dtype=np.float64)
    cnt = np.zeros(n_v, dtype=np.float64)
    for fi, f in enumerate(faces):
        s = float(face_score[fi]) if fi < len(face_score) else 0.0
        acc[f] += s
        cnt[f] += 1.0
    vscore = acc / np.maximum(cnt, 1.0)
    if cmap == "cert":
        # red (uncertified) -> yellow -> green (certified)
        colors = np.stack(
            [
                np.clip(1.0 - vscore, 0, 1),
                np.clip(vscore, 0, 1),
                np.clip(0.15 * (1.0 - np.abs(vscore - 0.5) * 2), 0, 1),
            ],
            axis=1,
        )
    else:
        colors = np.stack([vscore, vscore, vscore], axis=1)
    out.vertex_colors = o3d.utility.Vector3dVector(colors)
    return out


def dump_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)

    def _default(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: Path | str, **arrays: np.ndarray) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    np.savez_compressed(str(path), **arrays)


def mesh_bbox_diag(mesh: o3d.geometry.TriangleMesh) -> float:
    aabb = mesh.get_axis_aligned_bounding_box()
    return float(np.linalg.norm(aabb.get_extent()) + 1e-9)
