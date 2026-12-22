"""Exact ray casting and point-to-surface queries (Open3D RaycastingScene)."""

from __future__ import annotations

import numpy as np

from .camera import Camera
from .geometry import TriMesh

INVALID = np.iinfo(np.uint32).max


class RayCaster:
    """Ray/closest-point queries against a fixed triangle mesh."""

    def __init__(self, mesh: TriMesh):
        import open3d as o3d

        if mesh.is_empty:
            raise ValueError("cannot build a RayCaster on an empty mesh")
        self._o3c = o3d.core
        self.mesh = mesh
        self.face_normals = mesh.face_normals()
        self._scene = o3d.t.geometry.RaycastingScene()
        tmesh = o3d.t.geometry.TriangleMesh()
        tmesh.vertex.positions = o3d.core.Tensor(mesh.vertices.astype(np.float32))
        tmesh.triangle.indices = o3d.core.Tensor(mesh.faces.astype(np.int32))
        self._scene.add_triangles(tmesh)

    def _tensor(self, a: np.ndarray):
        return self._o3c.Tensor(np.ascontiguousarray(a, dtype=np.float32))

    def cast(self, origins: np.ndarray, directions: np.ndarray, t_max: float | np.ndarray = np.inf) -> dict:
        """Cast rays (directions need not be unit; ``t`` is in units of |direction|).

        Returns dict with ``t`` (inf on miss), ``face`` (-1 on miss), ``uv``
        barycentric (u, v) with hit = (1-u-v) v0 + u v1 + v v2, ``normal``
        (geometric face normal, unoriented) and ``hit`` mask.
        """
        origins = np.atleast_2d(origins)
        directions = np.atleast_2d(directions)
        if len(origins) == 0:
            return {
                "t": np.zeros(0),
                "face": np.zeros(0, dtype=np.int64),
                "uv": np.zeros((0, 2)),
                "normal": np.zeros((0, 3)),
                "hit": np.zeros(0, dtype=bool),
            }
        rays = np.concatenate([origins, directions], axis=1)
        ans = self._scene.cast_rays(self._tensor(rays))
        t = ans["t_hit"].numpy().astype(np.float64)
        prim = ans["primitive_ids"].numpy().astype(np.int64)
        hit = np.isfinite(t) & (prim != INVALID) & (t <= t_max)
        t = np.where(hit, t, np.inf)
        face = np.where(hit, prim, -1)
        normal = np.zeros((len(t), 3))
        normal[hit] = self.face_normals[face[hit]]
        return {
            "t": t,
            "face": face,
            "uv": ans["primitive_uvs"].numpy().astype(np.float64),
            "normal": normal,
            "hit": hit,
        }

    def closest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closest surface point, face index and Euclidean distance for each query."""
        points = np.atleast_2d(points)
        if len(points) == 0:
            return np.zeros((0, 3)), np.zeros(0, dtype=np.int64), np.zeros(0)
        ans = self._scene.compute_closest_points(self._tensor(points))
        cp = ans["points"].numpy().astype(np.float64)
        face = ans["primitive_ids"].numpy().astype(np.int64)
        return cp, face, np.linalg.norm(cp - points, axis=1)

    def distance(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        if len(points) == 0:
            return np.zeros(0)
        return self._scene.compute_distance(self._tensor(points)).numpy().astype(np.float64)

    def render_depth(self, cam: Camera, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Z-depth (0 where nothing is hit) and face-id (-1) images on a strided pixel grid."""
        dirs, dz, (h, w) = cam.pixel_rays(step)
        res = self.cast(np.repeat(cam.center[None], len(dirs), axis=0), dirs)
        depth = np.where(res["hit"], res["t"] * dz, 0.0)
        return depth.reshape(h, w), res["face"].reshape(h, w)
