"""Per-face observation certificates (paper Sec. 3.2, Eq. 1, Alg. 1).

For every face f of the reconstructed mesh (centroid c_f, normal n_f) four
signals are computed from classical multi-view evidence only, i.e. the cameras
and the MVS output (per-view PatchMatch depth maps and/or the fused cloud):

supp_f  View support. A view *observes* c_f when c_f is in its frustum, the face
        faces the camera, and the MVS depth at c_f's pixel agrees with c_f's
        depth. With k_f observing views and m_f candidate views (in frustum and
        facing), ``supp_f = 0.5*min(k_f/tau_min, 1) + 0.5*k_f/max(m_f, 1)``.
dens_f  MVS density: fused points within r of c_f, normalised by the median
        count around the fused points themselves, clipped to [0, 1].
nrm_f   Normal agreement: mean |n_f . n_p| over fused points p within r of c_f
        (0 if there are none).
gate_f  View gate (on by default): 1 if k_f >= tau_min else 0.

free_f  Free-space violation: among views whose MVS depth at c_f's pixel is
        informative (it either observes c_f or lies *behind* it), the fraction
        whose measured depth lies beyond c_f. Such a camera saw through the
        location where the mesh claims a surface, which is the signature of
        Poisson closing a hole across observed empty space. Views where c_f is
        occluded (measured depth in front of c_f) carry no evidence and are
        ignored.

``s_f = gate_f * clip(w_s*supp + w_d*dens + w_n*nrm - w_e*free, 0, 1)``. Without the
gate, density and normal agreement alone (w_d + w_n = 0.5 >= tau with the default
weights) could certify a face that no view confirmed, e.g. the unseen back of a
thin plate next to points fused from its front.

The radius r and the depth tolerance are expressed in multiples of the MVS
point spacing, so the certificate is scale-free (objects and rooms alike).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree

from .camera import Camera, load_cameras
from .config import CertificateConfig
from .geometry import TriMesh, point_spacing, unit
from .io import load_cloud, load_depth_maps


@dataclass
class Evidence:
    """Classical multi-view evidence available to the certificate."""

    cameras: list[Camera]
    points: np.ndarray  # fused MVS points (N, 3)
    normals: np.ndarray | None = None  # fused MVS normals (N, 3)
    depth_maps: dict[str, np.ndarray] | None = None  # PatchMatch z-depth per image name (0 = invalid)
    spacing: float = 0.0
    _tree: cKDTree | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
        if self.normals is not None:
            self.normals = unit(np.asarray(self.normals, dtype=np.float64).reshape(-1, 3))
        if self.spacing <= 0 and len(self.points) > 8:
            self.spacing = point_spacing(self.points)

    @property
    def tree(self) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self.points)
        return self._tree


def load_evidence(dense_dir: str | Path, cfg: CertificateConfig) -> Evidence:
    """Evidence from a COLMAP dense workspace: undistorted cameras, fused cloud, depth maps."""
    dense_dir = Path(dense_dir)
    cameras = load_cameras(dense_dir / "sparse")
    points, normals, _ = load_cloud(dense_dir / "fused.ply")
    maps = None
    if cfg.evidence != "cloud":
        maps = load_depth_maps(dense_dir, "geometric") or load_depth_maps(dense_dir, "photometric") or None
    return Evidence(cameras, points, normals, maps)


def _zbuffer(cam: Camera, points: np.ndarray, downsample: int, min_filter: int) -> np.ndarray:
    """Coarse depth map from splatting the fused cloud (0 = no observation)."""
    h, w = max(cam.height // downsample, 1), max(cam.width // downsample, 1)
    uv, z = cam.project(points)
    ok = (z > 0) & np.isfinite(uv).all(axis=1)
    ui = np.floor(uv[ok, 0] / downsample).astype(np.int64)
    vi = np.floor(uv[ok, 1] / downsample).astype(np.int64)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    zbuf = np.full(h * w, np.inf)
    np.minimum.at(zbuf, vi[inside] * w + ui[inside], z[ok][inside])
    zbuf = zbuf.reshape(h, w)
    if min_filter > 0:
        zbuf = minimum_filter(zbuf, size=2 * min_filter + 1, mode="nearest")
    zbuf[~np.isfinite(zbuf)] = 0.0
    return zbuf


def depth_lookup(depth: np.ndarray, cam: Camera, uv: np.ndarray) -> np.ndarray:
    """Nearest-neighbour depth lookup; depth may be at a lower resolution than cam."""
    h, w = depth.shape
    ui = np.floor(uv[:, 0] * (w / cam.width)).astype(np.int64)
    vi = np.floor(uv[:, 1] * (h / cam.height)).astype(np.int64)
    np.clip(ui, 0, w - 1, out=ui)
    np.clip(vi, 0, h - 1, out=vi)
    return depth[vi, ui]


def view_evidence_counts(
    centers: np.ndarray, normals: np.ndarray, evidence: Evidence, cfg: CertificateConfig
) -> dict[str, np.ndarray]:
    """Per-face counts of candidate, observing and free-space-violating views."""
    n = len(centers)
    candidate = np.zeros(n, dtype=np.int32)
    observed = np.zeros(n, dtype=np.int32)
    violated = np.zeros(n, dtype=np.int32)
    cams = evidence.cameras
    if cfg.max_cameras and len(cams) > cfg.max_cameras:
        cams = [cams[i] for i in np.linspace(0, len(cams) - 1, cfg.max_cameras).astype(int)]
    use_maps = cfg.evidence == "depth_maps" or (cfg.evidence == "auto" and evidence.depth_maps)
    if use_maps and not evidence.depth_maps:
        raise ValueError("certificate.evidence='depth_maps' but no depth maps were provided")
    spacing_tol = cfg.depth_spacing_tol * evidence.spacing

    for cam in cams:
        uv, z = cam.project(centers)
        in_frame = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        if not np.any(in_frame):
            continue
        to_cam = unit(cam.center[None] - centers)
        facing = (normals * to_cam).sum(axis=1) > cfg.front_dot_min
        if use_maps:
            depth = evidence.depth_maps.get(cam.name)
            if depth is None:
                continue
        else:
            depth = _zbuffer(cam, evidence.points, cfg.zbuffer_downsample, cfg.zbuffer_min_filter)
        idx = np.where(in_frame)[0]
        d_obs = depth_lookup(depth, cam, uv[idx])
        zf = z[idx]
        tol = np.maximum(cfg.depth_rel_tol * zf, spacing_tol)
        valid = d_obs > 0
        agrees = valid & (np.abs(d_obs - zf) <= tol)
        beyond = valid & (d_obs > zf + tol)
        candidate[idx] += facing[idx]
        observed[idx] += agrees & facing[idx]
        violated[idx] += beyond
    return {"candidate": candidate, "observed": observed, "violated": violated}


def certificate_components(mesh: TriMesh, evidence: Evidence, cfg: CertificateConfig) -> dict[str, np.ndarray]:
    """The four Eq. 1 signals (each in [0, 1]) plus raw view counts, per face."""
    centers, normals = mesh.face_centers(), mesh.face_normals()
    counts = view_evidence_counts(centers, normals, evidence, cfg)
    k, m, v = counts["observed"], counts["candidate"], counts["violated"]
    support = 0.5 * np.minimum(k / max(cfg.min_support_views, 1), 1.0) + 0.5 * k / np.maximum(m, 1)
    freespace = v / np.maximum(v + k, 1)

    density = np.zeros(len(centers))
    normal_agree = np.zeros(len(centers))
    if len(evidence.points) > 0 and evidence.spacing > 0:
        radius = cfg.density_radius_spacings * evidence.spacing
        tree = evidence.tree
        counts_f = np.asarray(tree.query_ball_point(centers, r=radius, return_length=True), dtype=np.float64)
        rng = np.random.default_rng(0)
        probe = evidence.points[rng.choice(len(evidence.points), min(20_000, len(evidence.points)), replace=False)]
        ref = np.median(np.asarray(tree.query_ball_point(probe, r=radius, return_length=True), dtype=np.float64))
        density = np.clip(counts_f / max(ref, 1.0), 0.0, 1.0)
        if evidence.normals is not None:
            kq = min(cfg.normal_k, len(evidence.points))
            dist, idx = tree.query(centers, k=kq, distance_upper_bound=radius, workers=-1)
            dist, idx = dist.reshape(len(centers), kq), idx.reshape(len(centers), kq)
            valid = np.isfinite(dist)
            safe = np.where(valid, idx, 0)
            dots = np.abs(np.einsum("nkd,nd->nk", evidence.normals[safe], normals))
            normal_agree = np.where(valid, dots, 0.0).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    out = {
        "support": support,
        "density": density,
        "normal": normal_agree,
        "freespace": freespace,
        "n_observed": k,
        "n_candidate": m,
        "n_violated": v,
    }
    if cfg.require_min_views:
        out["gate"] = (k >= cfg.min_support_views).astype(np.float64)
    return out


def combine(components: dict[str, np.ndarray], weights: tuple[float, float, float, float]) -> np.ndarray:
    """Eq. 1: linear combination of the four signals, clipped to [0, 1], times the view gate if present."""
    ws, wd, wn, we = weights
    s = ws * components["support"] + wd * components["density"] + wn * components["normal"]
    s = np.clip(s - we * components["freespace"], 0.0, 1.0)
    if "gate" in components:
        s = s * components["gate"]
    return s


@dataclass
class Certificate:
    score: np.ndarray  # (F,) in [0, 1]
    certified: np.ndarray  # (F,) bool
    components: dict[str, np.ndarray]
    threshold: float
    weights: tuple[float, float, float, float]

    def summary(self, face_areas: np.ndarray | None = None) -> dict:
        w = np.ones(len(self.score)) if face_areas is None else face_areas
        total = max(float(w.sum()), 1e-12)
        return {
            "n_faces": len(self.score),
            "threshold": self.threshold,
            "weights": dict(zip(("support", "density", "normal", "freespace"), self.weights)),
            "certified_face_frac": float(self.certified.mean()) if len(self.score) else 0.0,
            "certified_area_frac": float(w[self.certified].sum() / total) if len(self.score) else 0.0,
            "mean_score": float(self.score.mean()) if len(self.score) else 0.0,
        }

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        out = {"score": self.score.astype(np.float32), "certified": self.certified}
        out.update({f"c_{k}": v for k, v in self.components.items()})
        return out


def compute_certificate(mesh: TriMesh, evidence: Evidence, cfg: CertificateConfig) -> Certificate:
    """Algorithm 1: certificate score and certified flag for every face."""
    if not cfg.threshold > 0:
        raise ValueError("certificate.threshold must be positive: score 0 means the view gate failed")
    comps = certificate_components(mesh, evidence, cfg)
    score = combine(comps, cfg.weights)
    return Certificate(score, score >= cfg.threshold, comps, cfg.threshold, cfg.weights)
