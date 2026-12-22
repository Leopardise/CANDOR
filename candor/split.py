"""Contact-ready asset split (paper Sec. 3.3, Alg. 2).

M_v  visual mesh: the unmodified Poisson reconstruction.
M_c  collision mesh: certified surface only.
D    do-not-contact cloud: samples of the uncertified faces.

Guarantee: every point of M_c lies within ``guarantee_tol`` of a certified face
of M_v (``guarantee_tol = 0`` in the default ``subset`` mode). The guarantee is
*verified* on every split and reported, not just assumed: there is no
convex-hull fallback and hole closing is off by default, because both can add
geometry that was never observed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components

from .config import PoissonConfig, SplitConfig
from .geometry import TriMesh, face_adjacency
from .raycast import RayCaster
from .reconstruct import poisson_mesh


@dataclass
class AssetSplit:
    visual: TriMesh
    collision: TriMesh
    certified: np.ndarray  # per face of `visual`, after optional hole closing
    do_not_contact: np.ndarray  # (K, 3) points on uncertified faces
    report: dict


def boundary_faces(faces: np.ndarray) -> np.ndarray:
    """Mask of faces that own an edge used by only one face (open mesh boundary)."""
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    on_boundary = counts[inverse.reshape(-1)] == 1
    return on_boundary.reshape(-1, 3).any(axis=1)


def close_small_holes(mesh: TriMesh, certified: np.ndarray, max_faces: int) -> tuple[np.ndarray, int]:
    """Certify small uncertified islands that are completely enclosed by certified faces.

    An island qualifies when it has at most ``max_faces`` faces, does not touch
    the open boundary of the mesh, and all of its neighbouring faces are
    certified. Returns the new mask and the number of faces added; those faces
    are *not* observation-supported and the count is reported in the split.
    """
    if max_faces <= 0 or certified.all() or not certified.any():
        return certified, 0
    adj = face_adjacency(mesh.faces, len(mesh.vertices))
    on_boundary = boundary_faces(mesh.faces)
    unc = np.where(~certified)[0]
    n_comp, labels = connected_components(adj[unc][:, unc], directed=False)
    sizes = np.bincount(labels, minlength=n_comp)
    out = certified.copy()
    added = 0
    for c in np.where(sizes <= max_faces)[0]:
        members = unc[labels == c]
        if on_boundary[members].any():
            continue
        neighbours = np.setdiff1d(adj[members].indices, members)
        if len(neighbours) and certified[neighbours].all():
            out[members] = True
            added += len(members)
    return out, added


def _poisson_trimmed(certified_mesh: TriMesh, depth: int, tol: float, rng: np.random.Generator) -> TriMesh:
    n = int(min(400_000, max(20_000, 4 * certified_mesh.n_faces)))
    pts, fi = certified_mesh.sample(n, rng)
    normals = certified_mesh.face_normals()[fi]
    mesh, _ = poisson_mesh(pts, normals, PoissonConfig(depth=depth, density_trim_quantile=0.0))
    if mesh.is_empty:
        return mesh
    keep_v = RayCaster(certified_mesh).distance(mesh.vertices) <= tol
    keep_f = keep_v[mesh.faces].all(axis=1)
    return mesh.submesh(keep_f) if keep_f.any() else TriMesh(np.zeros((0, 3)), np.zeros((0, 3)))


def verify_guarantee(collision: TriMesh, certified_mesh: TriMesh, tol: float, n: int = 50_000) -> dict:
    """Distance from M_c surface samples to the certified part of M_v."""
    if collision.is_empty:
        return {"max_dev": 0.0, "p99_dev": 0.0, "frac_within_tol": 1.0, "holds": True}
    pts, _ = collision.sample(n, np.random.default_rng(0))
    pts = np.concatenate([pts, collision.vertices])
    d = RayCaster(certified_mesh).distance(pts)
    eps = 1e-6 * max(certified_mesh.diagonal(), 1.0)
    return {
        "max_dev": float(d.max()),
        "p99_dev": float(np.quantile(d, 0.99)),
        "frac_within_tol": float(np.mean(d <= tol + eps)),
        "holds": bool(d.max() <= tol + eps),
    }


def split_assets(mesh: TriMesh, certified: np.ndarray, cfg: SplitConfig, spacing: float, seed: int = 0) -> AssetSplit:
    """Algorithm 2: produce (M_v, M_c, D) from the certificate flags."""
    certified = np.asarray(certified, dtype=bool)
    if len(certified) != mesh.n_faces:
        raise ValueError("certified mask must have one entry per face")
    rng = np.random.default_rng(seed)
    mask, n_added = close_small_holes(mesh, certified, cfg.close_holes_max_faces)
    areas = mesh.face_areas()
    report: dict = {
        "collision_mode": cfg.collision_mode,
        "n_faces": int(mesh.n_faces),
        "n_certified": int(certified.sum()),
        "certified_area_frac": float(areas[certified].sum() / max(areas.sum(), 1e-12)),
        "n_uncertified_faces_added_by_hole_closing": int(n_added),
    }

    if mask.sum() < cfg.min_certified_faces:
        collision = TriMesh(np.zeros((0, 3)), np.zeros((0, 3)))
        report["status"] = "abstain"
        tol = 0.0
    else:
        certified_mesh = mesh.submesh(mask)
        if cfg.collision_mode == "subset":
            collision, tol = certified_mesh, 0.0
        elif cfg.collision_mode == "poisson_trimmed":
            tol = cfg.trim_distance_spacings * spacing
            collision = _poisson_trimmed(certified_mesh, cfg.poisson_depth, tol, rng)
        else:
            raise ValueError(f"unknown collision_mode {cfg.collision_mode!r}")
        report["status"] = "ok" if not collision.is_empty else "abstain"
        report["guarantee"] = verify_guarantee(collision, certified_mesh, tol)
    report["guarantee_tol"] = tol
    report["n_collision_faces"] = int(collision.n_faces)

    unc = ~mask
    dnc = mesh.face_centers()[unc]
    if cfg.dnc_points_per_face > 1 and unc.any():
        extra, _ = mesh.submesh(unc).sample(int(unc.sum()) * (cfg.dnc_points_per_face - 1), rng)
        dnc = np.concatenate([dnc, extra])
    report["n_do_not_contact_points"] = len(dnc)
    return AssetSplit(mesh, collision, mask, dnc, report)
