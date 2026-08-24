"""Multi-view visibility / free-space checks for observation certificates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from .cameras import Camera


@dataclass
class VisibilityConfig:
    front_dot_min: float = 0.05  # n · view_dir (camera <- point)
    margin_px: int = 2
    depth_rel_tol: float = 0.03
    depth_abs_tol: float = 0.0
    zbuffer_res: int = 256
    max_cameras: int = 48
    # Soft free-space: sample along view ray; penalize empty near-surface bins.
    freespace_samples: int = 8


def _subsample_cameras(cameras: list[Camera], max_n: int) -> list[Camera]:
    if len(cameras) <= max_n:
        return cameras
    idx = np.linspace(0, len(cameras) - 1, max_n).astype(int)
    return [cameras[i] for i in idx]


def build_zbuffers(
    cameras: list[Camera],
    cloud_xyz: np.ndarray,
    res: int = 256,
) -> dict[str, np.ndarray]:
    """Coarse depth buffers by projecting MVS points (proxy for occlusion)."""
    buffers: dict[str, np.ndarray] = {}
    if len(cloud_xyz) == 0:
        return buffers
    for cam in cameras:
        zbuf = np.full((res, res), np.inf, dtype=np.float64)
        uv, z, front = cam.project(cloud_xyz)
        m = front & np.isfinite(uv).all(axis=1)
        if not np.any(m):
            buffers[cam.name] = zbuf
            continue
        u = uv[m, 0] / max(cam.width - 1, 1) * (res - 1)
        v = uv[m, 1] / max(cam.height - 1, 1) * (res - 1)
        ui = np.round(u).astype(int)
        vi = np.round(v).astype(int)
        inside = (ui >= 0) & (ui < res) & (vi >= 0) & (vi < res)
        ui, vi, zz = ui[inside], vi[inside], z[m][inside]
        for x, y, d in zip(ui, vi, zz):
            if d < zbuf[y, x]:
                zbuf[y, x] = d
        buffers[cam.name] = zbuf
    return buffers


def _sample_zbuf(zbuf: np.ndarray, uv: np.ndarray, width: int, height: int) -> np.ndarray:
    res_y, res_x = zbuf.shape
    u = uv[:, 0] / max(width - 1, 1) * (res_x - 1)
    v = uv[:, 1] / max(height - 1, 1) * (res_y - 1)
    ui = np.clip(np.round(u).astype(int), 0, res_x - 1)
    vi = np.clip(np.round(v).astype(int), 0, res_y - 1)
    return zbuf[vi, ui]


def face_visibility_counts(
    centers: np.ndarray,
    normals: np.ndarray,
    cameras: list[Camera],
    cfg: VisibilityConfig | None = None,
    gt_depth_fn: Callable[[Camera, np.ndarray], np.ndarray] | None = None,
    zbuffers: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Count supporting cameras per face center.

    A view supports a face if: front-facing, in-frame, and depth is consistent
    with either GT depth maps or a coarse MVS z-buffer (when available).
    """
    cfg = cfg or VisibilityConfig()
    cams = _subsample_cameras(cameras, cfg.max_cameras)
    n = len(centers)
    support = np.zeros(n, dtype=np.int32)
    front_count = np.zeros(n, dtype=np.int32)

    for cam in cams:
        uv, z, front = cam.project(centers)
        view_dir = cam.center[None, :] - centers
        view_dir = view_dir / (np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-12)
        facing = (normals * view_dir).sum(axis=1) > cfg.front_dot_min
        in_frame = (
            front
            & (uv[:, 0] >= cfg.margin_px)
            & (uv[:, 0] < cam.width - cfg.margin_px)
            & (uv[:, 1] >= cfg.margin_px)
            & (uv[:, 1] < cam.height - cfg.margin_px)
        )
        cand = facing & in_frame
        front_count += cand.astype(np.int32)
        if not np.any(cand):
            continue

        depth_ok = np.ones(n, dtype=bool)
        if gt_depth_fn is not None:
            gt_z = gt_depth_fn(cam, uv[cand])
            tol = cfg.depth_abs_tol + cfg.depth_rel_tol * np.maximum(z[cand], 1e-6)
            local = np.isfinite(gt_z) & (gt_z > 0) & (np.abs(gt_z - z[cand]) <= tol)
            depth_ok[:] = False
            depth_ok[np.where(cand)[0][local]] = True
            cand = depth_ok
        elif zbuffers is not None and cam.name in zbuffers:
            zb = _sample_zbuf(zbuffers[cam.name], uv, cam.width, cam.height)
            tol = cfg.depth_abs_tol + cfg.depth_rel_tol * np.maximum(z, 1e-6)
            # Visible if not clearly behind the MVS free-space frontier.
            depth_ok = (~np.isfinite(zb)) | (z <= zb + tol)
            cand = cand & depth_ok

        support += cand.astype(np.int32)

    return {
        "support_count": support,
        "front_count": front_count,
        "n_cameras": np.full(n, len(cams), dtype=np.int32),
    }


def point_density_score(
    query: np.ndarray,
    cloud_xyz: np.ndarray,
    radius: float,
    k: int = 12,
) -> np.ndarray:
    """Local MVS density in [0,1] via neighbor count within radius."""
    n = len(query)
    if n == 0:
        return np.zeros(0)
    if len(cloud_xyz) == 0:
        return np.zeros(n)
    tree = cKDTree(cloud_xyz)
    # Count neighbors; also use knn distance as soft fallback.
    counts = tree.query_ball_point(query, r=radius, return_length=True)
    counts = np.asarray(counts, dtype=np.float64)
    dens = np.clip(counts / float(max(k, 1)), 0.0, 1.0)
    # Boost from nearest neighbor proximity.
    d, _ = tree.query(query, k=1, workers=-1)
    d = np.asarray(d, dtype=np.float64)
    near = np.clip(1.0 - d / (radius + 1e-9), 0.0, 1.0)
    return 0.7 * dens + 0.3 * near


def nearest_point_normal_agreement(
    centers: np.ndarray,
    normals: np.ndarray,
    cloud_xyz: np.ndarray,
    cloud_nrm: np.ndarray | None,
) -> np.ndarray:
    """Agreement of face normal with nearest MVS point normal in [0,1]."""
    n = len(centers)
    if n == 0 or cloud_nrm is None or len(cloud_xyz) == 0:
        return np.zeros(n)
    tree = cKDTree(cloud_xyz)
    _, idx = tree.query(centers, k=1, workers=-1)
    idx = np.asarray(idx, dtype=int)
    cn = cloud_nrm[idx]
    cn = cn / (np.linalg.norm(cn, axis=1, keepdims=True) + 1e-12)
    dots = np.abs((normals * cn).sum(axis=1))
    return np.clip(dots, 0.0, 1.0)


def free_space_penalty(
    centers: np.ndarray,
    cameras: list[Camera],
    cloud_xyz: np.ndarray,
    ray_step: float,
    occ_radius: float,
    n_samples: int = 8,
    max_cameras: int = 16,
) -> np.ndarray:
    """Penalize claimed surfaces sitting in empty space along camera rays.

    For each face, pick the most frontal camera and sample points between the
    camera and the face. If those samples have no nearby MVS points, the face
    is likely Poisson hallucination → high penalty.
    """
    n = len(centers)
    if n == 0:
        return np.zeros(0)
    if len(cloud_xyz) == 0:
        return np.ones(n)  # no evidence → fully penalize
    cams = _subsample_cameras(cameras, max_cameras)
    tree = cKDTree(cloud_xyz)
    pen = np.zeros(n, dtype=np.float64)

    # Precompute best frontal camera per face.
    best_dot = np.full(n, -np.inf)
    best_cam_i = np.zeros(n, dtype=int)
    for i, cam in enumerate(cams):
        view_dir = cam.center[None, :] - centers
        view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-12
        # Use camera forward from face (same as certificates: facing camera).
        # We do not have normals here for free-space; use distance only.
        # Prefer cameras that see the point in-frame.
        uv, z, front = cam.project(centers)
        in_frame = (
            front
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < cam.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < cam.height)
        )
        score = np.where(in_frame, 1.0 / (z + 1e-6), -1.0)
        better = score > best_dot
        best_dot[better] = score[better]
        best_cam_i[better] = i

    for i, cam in enumerate(cams):
        mask = best_cam_i == i
        if not np.any(mask):
            continue
        pts = centers[mask]
        cam_c = cam.center
        # Sample fractions near the surface (last 30% of ray) — hallucination zone.
        fracs = np.linspace(0.70, 0.98, n_samples)
        empty_hits = np.zeros(len(pts), dtype=np.float64)
        for f in fracs:
            sample = cam_c[None, :] * (1.0 - f) + pts * f
            # Also offset slightly outward from object along cam ray.
            dirs = pts - cam_c[None, :]
            dirs = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
            sample = sample - dirs * (0.5 * ray_step)
            cnt = tree.query_ball_point(sample, r=occ_radius, return_length=True)
            cnt = np.asarray(cnt, dtype=np.float64)
            empty_hits += (cnt == 0).astype(np.float64)
        pen[mask] = empty_hits / float(n_samples)

    return np.clip(pen, 0.0, 1.0)
