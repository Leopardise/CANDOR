"""Contact-ready evaluation metrics (geometry ↔ physics proxies)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .io_utils import face_centers_normals, mesh_bbox_diag


@dataclass
class ContactEvalConfig:
    support_quantile: float = 0.12  # bottom band along gravity for resting contact
    grasp_band: tuple[float, float] = (0.35, 0.65)  # height quantiles for grasp belt
    normal_angle_deg_thresh: float = 20.0
    chamfer_n: int = 20000
    plane_fit_min_points: int = 50
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0)  # object-up is +Z after orient


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def _height(points: np.ndarray, up: np.ndarray) -> np.ndarray:
    return points @ up


def orient_mesh_up(
    mesh: o3d.geometry.TriangleMesh,
    up_hint: np.ndarray | None = None,
) -> tuple[o3d.geometry.TriangleMesh, np.ndarray]:
    """Return a copy with gravity-aligned up (+Z). Uses PCA if no hint."""
    out = o3d.geometry.TriangleMesh(mesh)
    pts = np.asarray(out.vertices)
    if up_hint is None:
        # PCA: smallest variance ~ up for standing object approximation is unreliable;
        # use AABB: assume current max extent axis is horizontal, pick vertical as
        # the axis with largest (max-min) after checking mesh AABB.
        aabb = out.get_axis_aligned_bounding_box()
        ext = aabb.get_extent()
        up = np.zeros(3)
        up[int(np.argmax(ext))] = 1.0
    else:
        up = _unit(up_hint)
    # Rotate up -> +Z
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    c = float(np.dot(up, z))
    if np.linalg.norm(v) < 1e-8:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array(
            [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64
        )
        R = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
    out.rotate(R, center=pts.mean(axis=0))
    return out, np.array([0.0, 0.0, 1.0])


def sample_mesh_points(mesh: o3d.geometry.TriangleMesh, n: int) -> np.ndarray:
    if len(mesh.triangles) == 0:
        return np.zeros((0, 3))
    return np.asarray(mesh.sample_points_uniformly(number_of_points=n).points)


def chamfer_l2(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    if len(a) == 0 or len(b) == 0:
        return {"chamfer": float("nan"), "a_to_b": float("nan"), "b_to_a": float("nan")}
    ta, tb = cKDTree(a), cKDTree(b)
    d_ab, _ = ta.query(b, k=1, workers=-1)
    d_ba, _ = tb.query(a, k=1, workers=-1)
    a_to_b = float(np.mean(d_ba))
    b_to_a = float(np.mean(d_ab))
    return {"chamfer": 0.5 * (a_to_b + b_to_a), "a_to_b": a_to_b, "b_to_a": b_to_a}


def contact_band_mask(
    centers: np.ndarray,
    up: np.ndarray,
    mode: str,
    cfg: ContactEvalConfig,
) -> np.ndarray:
    h = _height(centers, up)
    if mode == "support":
        thr = np.quantile(h, cfg.support_quantile)
        return h <= thr
    if mode == "grasp":
        lo, hi = np.quantile(h, list(cfg.grasp_band))
        return (h >= lo) & (h <= hi)
    raise ValueError(mode)


def normal_angular_error_deg(
    pred_n: np.ndarray,
    gt_n: np.ndarray,
) -> np.ndarray:
    dots = np.clip((pred_n * gt_n).sum(axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(np.abs(dots)))


def support_plane_residual(
    points: np.ndarray,
    up: np.ndarray,
) -> dict[str, float]:
    """Fit a plane to support points; report RMS residual and tilt vs gravity."""
    if len(points) < 3:
        return {"plane_rms": float("nan"), "tilt_deg": float("nan")}
    c = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - c, full_matrices=False)
    n = vh[-1]
    n = n / (np.linalg.norm(n) + 1e-12)
    # Orient plane normal against gravity (up).
    if np.dot(n, up) < 0:
        n = -n
    rms = float(np.sqrt(np.mean(((points - c) @ n) ** 2)))
    tilt = float(np.degrees(np.arccos(np.clip(np.dot(n, up), -1, 1))))
    return {"plane_rms": rms, "tilt_deg": tilt}


def resting_penetration(
    mesh: o3d.geometry.TriangleMesh,
    up: np.ndarray,
    n_samples: int = 5000,
) -> dict[str, float]:
    """Proxy: drop object onto z=min plane; measure fraction/depth below plane."""
    pts = sample_mesh_points(mesh, n_samples)
    if len(pts) == 0:
        return {"pen_frac": float("nan"), "pen_mean": float("nan"), "pen_max": float("nan")}
    h = _height(pts, up)
    z0 = float(h.min())
    # Plane at z0; any reconstructed foam below true support is penetration after snap.
    # After snapping min to 0, negative residuals from non-planar base = instability proxy.
    h0 = h - z0
    # Fit support using lowest 10%.
    thr = np.quantile(h0, 0.1)
    base = pts[h0 <= thr]
    plane = support_plane_residual(base, up)
    # Points of full mesh below fitted plane.
    c = base.mean(axis=0)
    # Recompute plane normal from residual helper values via SVD again.
    _, _, vh = np.linalg.svd(base - c, full_matrices=False)
    n = vh[-1]
    n = n / (np.linalg.norm(n) + 1e-12)
    if np.dot(n, up) < 0:
        n = -n
    signed = (pts - c) @ n
    below = signed < -1e-6
    return {
        "pen_frac": float(below.mean()),
        "pen_mean": float(np.abs(signed[below]).mean()) if np.any(below) else 0.0,
        "pen_max": float(np.abs(signed[below]).max()) if np.any(below) else 0.0,
        **plane,
    }


def contact_metrics_vs_gt(
    pred_mesh: o3d.geometry.TriangleMesh,
    gt_mesh: o3d.geometry.TriangleMesh,
    pred_cert: np.ndarray | None = None,
    up: np.ndarray | None = None,
    cfg: ContactEvalConfig | None = None,
) -> dict[str, Any]:
    """Core paper metrics: visual Chamfer vs contact-band errors."""
    cfg = cfg or ContactEvalConfig()
    up = _unit(up) if up is not None else np.array([0.0, 0.0, 1.0])

    pred_c, pred_n = face_centers_normals(pred_mesh)
    gt_c, gt_n = face_centers_normals(gt_mesh)
    diag = mesh_bbox_diag(gt_mesh)

    # Visual metrics on surface samples.
    pa = sample_mesh_points(pred_mesh, cfg.chamfer_n)
    ga = sample_mesh_points(gt_mesh, cfg.chamfer_n)
    visual = chamfer_l2(pa, ga)
    visual = {f"visual_{k}": v / diag for k, v in visual.items()}

    gt_tree = cKDTree(gt_c)
    # Map each pred face to nearest GT face for normal/position error.
    d, idx = gt_tree.query(pred_c, k=1, workers=-1)
    idx = np.asarray(idx, dtype=int)
    pos_err = np.asarray(d, dtype=np.float64) / diag
    ang = normal_angular_error_deg(pred_n, gt_n[idx])

    results: dict[str, Any] = {**visual, "diag": diag}

    for band in ("support", "grasp"):
        m = contact_band_mask(pred_c, up, band, cfg)
        if pred_cert is not None:
            m_cert = m & pred_cert.astype(bool)
            m_uncert = m & (~pred_cert.astype(bool))
        else:
            m_cert = m
            m_uncert = np.zeros_like(m)

        def _agg(mask: np.ndarray, prefix: str) -> None:
            if not np.any(mask):
                results[f"{prefix}_{band}_pos"] = float("nan")
                results[f"{prefix}_{band}_ang"] = float("nan")
                results[f"{prefix}_{band}_ang_ok_frac"] = float("nan")
                results[f"{prefix}_{band}_n"] = 0
                return
            results[f"{prefix}_{band}_pos"] = float(pos_err[mask].mean())
            results[f"{prefix}_{band}_ang"] = float(ang[mask].mean())
            results[f"{prefix}_{band}_ang_ok_frac"] = float(
                (ang[mask] <= cfg.normal_angle_deg_thresh).mean()
            )
            results[f"{prefix}_{band}_n"] = int(mask.sum())

        _agg(m, "all")
        _agg(m_cert, "cert")
        _agg(m_uncert, "uncert")

        # GT band plane residual on pred support points.
        if band == "support" and np.any(m):
            results[f"pred_{band}_plane"] = support_plane_residual(pred_c[m], up)

    results["resting"] = resting_penetration(pred_mesh, up)
    results["certified_frac"] = (
        float(pred_cert.mean()) if pred_cert is not None and len(pred_cert) else float("nan")
    )
    results["meta"] = asdict(cfg)
    return results


def evaluate_contact_ready(
    pred_mesh: o3d.geometry.TriangleMesh,
    gt_mesh: o3d.geometry.TriangleMesh | None = None,
    pred_cert: np.ndarray | None = None,
    up: np.ndarray | None = None,
    cfg: ContactEvalConfig | None = None,
) -> dict[str, Any]:
    """Public eval entry. If no GT, report resting/plane proxies only."""
    cfg = cfg or ContactEvalConfig()
    up = _unit(up) if up is not None else np.array([0.0, 0.0, 1.0])
    if gt_mesh is not None:
        return contact_metrics_vs_gt(pred_mesh, gt_mesh, pred_cert, up, cfg)

    centers, _ = face_centers_normals(pred_mesh)
    out: dict[str, Any] = {
        "resting": resting_penetration(pred_mesh, up),
        "certified_frac": float(pred_cert.mean()) if pred_cert is not None else float("nan"),
        "diag": mesh_bbox_diag(pred_mesh),
    }
    m = contact_band_mask(centers, up, "support", cfg)
    out["pred_support_plane"] = support_plane_residual(centers[m], up) if np.any(m) else {}
    if pred_cert is not None and len(pred_cert) == len(centers):
        out["support_certified_frac"] = float(pred_cert[m].mean()) if np.any(m) else float("nan")
    out["meta"] = asdict(cfg)
    return out


def certificate_quality_vs_gt(
    score: np.ndarray,
    gt_observed: np.ndarray,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Precision/recall of certified faces vs GT visibility labels."""
    thresholds = thresholds or [0.3, 0.4, 0.45, 0.5, 0.6, 0.7]
    gt = gt_observed.astype(bool)
    rows = []
    for thr in thresholds:
        pred = score >= thr
        tp = float((pred & gt).sum())
        fp = float((pred & ~gt).sum())
        fn = float((~pred & gt).sum())
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        rows.append(
            {"thr": thr, "precision": prec, "recall": rec, "f1": f1, "cert_frac": float(pred.mean())}
        )
    # Average precision (score ranking).
    order = np.argsort(-score)
    gt_sorted = gt[order]
    cum_tp = np.cumsum(gt_sorted)
    cum_fp = np.cumsum(~gt_sorted)
    prec_c = cum_tp / np.maximum(cum_tp + cum_fp, 1)
    rec_c = cum_tp / max(gt.sum(), 1)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    ap = float(trapz(prec_c, rec_c)) if len(rec_c) > 1 else float("nan")
    best = max(rows, key=lambda r: r["f1"])
    return {"curves": rows, "ap": ap, "best": best}
