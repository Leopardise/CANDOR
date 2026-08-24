"""Honest observation certificates for reconstructed meshes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import open3d as o3d

from .cameras import Camera
from .io_utils import face_centers_normals
from .visibility import (
    VisibilityConfig,
    build_zbuffers,
    face_visibility_counts,
    free_space_penalty,
    nearest_point_normal_agreement,
    point_density_score,
)


@dataclass
class CertificateConfig:
    density_radius_scale: float = 0.02  # relative to bbox diagonal
    density_k: int = 12
    min_support_views: int = 2
    w_support: float = 0.45
    w_density: float = 0.35
    w_normal: float = 0.15
    w_freespace: float = 0.20  # subtracted
    certify_threshold: float = 0.45
    max_faces: int = 250_000
    visibility: VisibilityConfig | None = None


def _bbox_diag(mesh: o3d.geometry.TriangleMesh) -> float:
    aabb = mesh.get_axis_aligned_bounding_box()
    return float(np.linalg.norm(aabb.get_extent()) + 1e-9)


def compute_face_certificates(
    mesh: o3d.geometry.TriangleMesh,
    cameras: list[Camera],
    cloud: o3d.geometry.PointCloud | None = None,
    cfg: CertificateConfig | None = None,
) -> dict[str, Any]:
    """Compute per-face observation certificates in [0, 1].

    Certificate is high only when multi-view support AND local MVS density
    agree. Free-space emptiness near the claimed surface lowers the score.
    Uncertified faces are the ones Real2Sim should *admit it did not see*.
    """
    cfg = cfg or CertificateConfig()
    vis_cfg = cfg.visibility or VisibilityConfig()

    centers, normals = face_centers_normals(mesh)
    n_faces = len(centers)
    if n_faces == 0:
        return {
            "score": np.zeros(0),
            "certified": np.zeros(0, dtype=bool),
            "components": {},
            "meta": asdict(cfg),
        }

    # Optional downsample for very dense meshes (uniform face stride).
    stride = 1
    if n_faces > cfg.max_faces:
        stride = int(np.ceil(n_faces / cfg.max_faces))
    idx = np.arange(0, n_faces, stride)
    c_sub, n_sub = centers[idx], normals[idx]

    cloud_xyz = np.asarray(cloud.points) if cloud is not None else np.zeros((0, 3))
    cloud_nrm = None
    if cloud is not None and cloud.has_normals():
        cloud_nrm = np.asarray(cloud.normals)
    elif cloud is not None and len(cloud_xyz) > 0:
        tmp = o3d.geometry.PointCloud(cloud)
        tmp.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=_bbox_diag(mesh) * 0.03, max_nn=30
            )
        )
        cloud_nrm = np.asarray(tmp.normals)

    diag = _bbox_diag(mesh)
    dens = point_density_score(
        c_sub, cloud_xyz, radius=cfg.density_radius_scale * diag, k=cfg.density_k
    )
    zbuffers = build_zbuffers(cameras, cloud_xyz, res=vis_cfg.zbuffer_res) if len(cloud_xyz) else {}
    vis = face_visibility_counts(
        c_sub, n_sub, cameras, cfg=vis_cfg, zbuffers=zbuffers or None
    )
    support_frac = vis["support_count"] / np.maximum(vis["n_cameras"], 1)
    # Soft gate: require a minimum absolute number of supporting views.
    support_gate = np.clip(vis["support_count"] / float(max(cfg.min_support_views, 1)), 0.0, 1.0)
    support = 0.5 * support_frac + 0.5 * support_gate

    n_agree = nearest_point_normal_agreement(c_sub, n_sub, cloud_xyz, cloud_nrm)
    fs_pen = free_space_penalty(c_sub, cameras, cloud_xyz, ray_step=0.02 * diag, occ_radius=0.012 * diag)

    score_sub = (
        cfg.w_support * support
        + cfg.w_density * dens
        + cfg.w_normal * n_agree
        - cfg.w_freespace * fs_pen
    )
    score_sub = np.clip(score_sub, 0.0, 1.0)

    # Scatter back to full face array (repeat stride blocks).
    score = np.zeros(n_faces, dtype=np.float64)
    support_full = np.zeros(n_faces, dtype=np.float64)
    dens_full = np.zeros(n_faces, dtype=np.float64)
    nagree_full = np.zeros(n_faces, dtype=np.float64)
    fsp_full = np.zeros(n_faces, dtype=np.float64)
    scount_full = np.zeros(n_faces, dtype=np.int32)
    for j, i in enumerate(idx):
        j1 = min(i + stride, n_faces)
        score[i:j1] = score_sub[j]
        support_full[i:j1] = support[j]
        dens_full[i:j1] = dens[j]
        nagree_full[i:j1] = n_agree[j]
        fsp_full[i:j1] = fs_pen[j]
        scount_full[i:j1] = vis["support_count"][j]

    certified = score >= cfg.certify_threshold
    return {
        "score": score,
        "certified": certified,
        "components": {
            "support": support_full,
            "density": dens_full,
            "normal_agree": nagree_full,
            "freespace_penalty": fsp_full,
            "support_count": scount_full,
        },
        "meta": {
            "certify_threshold": cfg.certify_threshold,
            "min_support_views": cfg.min_support_views,
            "w_support": cfg.w_support,
            "w_density": cfg.w_density,
            "w_normal": cfg.w_normal,
            "w_freespace": cfg.w_freespace,
            "n_faces": int(n_faces),
            "n_cameras": len(cameras),
            "n_cloud": int(len(cloud_xyz)),
            "diag": diag,
            "certified_frac": float(certified.mean()) if n_faces else 0.0,
            "stride": int(stride),
        },
    }


def gt_visibility_labels(
    mesh: o3d.geometry.TriangleMesh,
    cameras: list[Camera],
    depth_maps: dict[str, np.ndarray],
    cfg: VisibilityConfig | None = None,
    min_views: int = 2,
) -> np.ndarray:
    """Binary GT: face is observed if >= min_views cameras see it with depth match."""
    cfg = cfg or VisibilityConfig()
    centers, normals = face_centers_normals(mesh)

    def gt_depth_fn(cam: Camera, uv: np.ndarray) -> np.ndarray:
        depth = depth_maps[cam.name]
        h, w = depth.shape[:2]
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        return depth[vi, ui].astype(np.float64)

    vis = face_visibility_counts(centers, normals, cameras, cfg=cfg, gt_depth_fn=gt_depth_fn)
    return vis["support_count"] >= min_views
