"""Triangle-mesh container and numpy geometry helpers.

Core algorithms operate on :class:`TriMesh` (plain numpy arrays) so they are
independent of any mesh library; Open3D is only used at the boundaries
(Poisson meshing, ray casting, file I/O).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

_EPS = 1e-12


@dataclass
class TriMesh:
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int64
    vertex_colors: np.ndarray | None = None  # (V, 3) float in [0, 1]

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64).reshape(-1, 3)
        if self.vertex_colors is not None:
            self.vertex_colors = np.asarray(self.vertex_colors, dtype=np.float64).reshape(-1, 3)
            if len(self.vertex_colors) != len(self.vertices):
                self.vertex_colors = None

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    @property
    def is_empty(self) -> bool:
        return len(self.faces) == 0

    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    def face_centers(self) -> np.ndarray:
        return self.triangles().mean(axis=1)

    def face_normals(self) -> np.ndarray:
        tri = self.triangles()
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        return n / (np.linalg.norm(n, axis=1, keepdims=True) + _EPS)

    def face_areas(self) -> np.ndarray:
        tri = self.triangles()
        return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)

    def area(self) -> float:
        return float(self.face_areas().sum())

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.vertices) == 0:
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def diagonal(self) -> float:
        lo, hi = self.bounds()
        return float(np.linalg.norm(hi - lo))

    def submesh(self, face_mask: np.ndarray) -> TriMesh:
        """Mesh made of the selected faces, with unreferenced vertices dropped."""
        faces = self.faces[np.asarray(face_mask, dtype=bool)]
        used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
        colors = self.vertex_colors[used] if self.vertex_colors is not None else None
        return TriMesh(self.vertices[used], inverse.reshape(-1, 3), colors)

    def transformed(self, T: np.ndarray) -> TriMesh:
        v = self.vertices @ T[:3, :3].T + T[:3, 3]
        return TriMesh(v, self.faces.copy(), self.vertex_colors)

    def sample(
        self, n: int, rng: np.random.Generator, face_weights: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Area-weighted uniform surface samples. Returns (points, face_index)."""
        if self.is_empty or n <= 0:
            return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
        w = self.face_areas() if face_weights is None else self.face_areas() * face_weights
        total = w.sum()
        if total <= 0:
            return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
        fi = rng.choice(self.n_faces, size=n, p=w / total)
        r1 = np.sqrt(rng.random((n, 1)))
        r2 = rng.random((n, 1))
        tri = self.triangles()[fi]
        pts = (1 - r1) * tri[:, 0] + r1 * (1 - r2) * tri[:, 1] + r1 * r2 * tri[:, 2]
        return pts, fi


def merge_meshes(meshes: list[TriMesh]) -> TriMesh:
    verts, faces, colors = [], [], []
    offset = 0
    has_colors = all(m.vertex_colors is not None for m in meshes)
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + offset)
        if has_colors:
            colors.append(m.vertex_colors)
        offset += len(m.vertices)
    if not verts:
        return TriMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    return TriMesh(np.concatenate(verts), np.concatenate(faces), np.concatenate(colors) if has_colors else None)


def unit(v: np.ndarray, axis: int = -1) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v, axis=axis, keepdims=True) + _EPS)


def point_spacing(points: np.ndarray, k: int = 8, max_points: int = 50_000, seed: int = 0) -> float:
    """Median distance to the k-th nearest neighbour (scale of the MVS sampling)."""
    if len(points) <= k:
        return 0.0
    tree = cKDTree(points)
    query = points
    if len(points) > max_points:
        query = points[np.random.default_rng(seed).choice(len(points), max_points, replace=False)]
    d, _ = tree.query(query, k=k + 1, workers=-1)
    return float(np.median(d[:, -1]))


def orient_normals_towards(points: np.ndarray, normals: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Flip each normal to face its nearest camera centre (MVS points are seen from there)."""
    _, idx = cKDTree(centers).query(points, k=1, workers=-1)
    to_cam = centers[idx] - points
    flip = (normals * to_cam).sum(axis=1) < 0
    out = normals.copy()
    out[flip] *= -1
    return out


def estimate_normals(points: np.ndarray, k: int = 30) -> np.ndarray:
    """PCA normals from the k nearest neighbours (unoriented)."""
    k = min(k, len(points))
    _, idx = cKDTree(points).query(points, k=k, workers=-1)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, :, 0]


def face_adjacency(faces: np.ndarray, n_vertices: int) -> sp.csr_matrix:
    """Face-face adjacency through shared vertices, as a sparse boolean matrix."""
    n_f = len(faces)
    rows = np.repeat(np.arange(n_f), 3)
    incidence = sp.csr_matrix((np.ones(3 * n_f, dtype=bool), (rows, faces.reshape(-1))), shape=(n_f, n_vertices))
    adj = (incidence @ incidence.T).astype(bool).tocsr()
    adj.setdiag(False)
    adj.eliminate_zeros()
    return adj


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-10:
        if c > 0:
            return np.eye(3)
        axis = unit(np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> np.ndarray:
    """Least-squares similarity transform (4x4) mapping src points onto dst."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var_s = (xs**2).sum() / len(src)
    s = float(np.trace(np.diag(S) @ D) / var_s) if with_scale else 1.0
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = mu_d - s * R @ mu_s
    return T
