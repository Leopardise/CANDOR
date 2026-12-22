"""Is a per-face confidence a good *contact* certificate?

Labels (computed from the GT mesh and GT cameras, never seen by any method):

accurate  the face lies within ``dist_thr`` of the GT surface AND its normal is
          within ``normal_deg`` of the GT normal there. This is the label a
          contact certificate should predict: high AP against a visibility
          label only shows that the face was seen, not that it is right.
observed  the face centre coincides (depth agreement) with GT surface visible in
          at least ``min_views`` GT views. Reported for continuity with the
          original calibration.
strict    like ``accurate`` with ``strict_ratio`` x the distance threshold.

Metrics (face-area weighted): AP / AUROC on both labels; risk-coverage AURC and
excess AURC (E-AURC, 0 = oracle ranking) with risk = 1 - accurate; the same with
the continuous distance error (a sparsification / AUSE-style measure); ECE and
Brier score of the score as a probability of being accurate; Spearman rank
correlation between score and -distance; precision/recall at the threshold.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from ..camera import Camera
from ..geometry import TriMesh
from ..raycast import RayCaster


def face_labels(
    pred: TriMesh,
    gt: TriMesh,
    gt_caster: RayCaster,
    gt_cameras: list[Camera],
    dist_thr: float,
    normal_deg: float,
    min_views: int = 1,
    depth_rel_tol: float = 0.01,
    depth_step: int = 2,
    max_cameras: int = 0,
    strict_ratio: float = 0.4,
) -> dict[str, np.ndarray]:
    if max_cameras and len(gt_cameras) > max_cameras:
        gt_cameras = [gt_cameras[i] for i in np.linspace(0, len(gt_cameras) - 1, max_cameras).astype(int)]
    centers, normals = pred.face_centers(), pred.face_normals()
    _, gfi, dist = gt_caster.closest(centers)
    cos = np.abs((normals * gt.face_normals()[gfi]).sum(axis=1))
    angle = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
    views = np.zeros(len(centers), dtype=np.int32)
    for cam in gt_cameras:
        depth, _ = gt_caster.render_depth(cam, step=depth_step)
        uv, z = cam.project(centers)
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        idx = np.where(ok)[0]
        ui = np.clip((uv[idx, 0] / depth_step).astype(np.int64), 0, depth.shape[1] - 1)
        vi = np.clip((uv[idx, 1] / depth_step).astype(np.int64), 0, depth.shape[0] - 1)
        d = depth[vi, ui]
        tol = np.maximum(depth_rel_tol * z[idx], dist_thr)
        views[idx] += (d > 0) & (np.abs(d - z[idx]) <= tol)
    return {
        "dist": dist,
        "angle": angle,
        "gt_face": gfi,
        "accurate": (dist <= dist_thr) & (angle <= normal_deg),
        "position": dist <= dist_thr,
        "strict": (dist <= strict_ratio * dist_thr) & (angle <= normal_deg),
        "observed": views >= min_views,
        "views": views,
    }


def _sorted(score: np.ndarray, *arrays: np.ndarray) -> tuple:
    order = np.argsort(-score, kind="stable")
    return (score[order], *(a[order] for a in arrays))


def _distinct_ends(sorted_score: np.ndarray) -> np.ndarray:
    return np.r_[np.where(np.diff(sorted_score))[0], len(sorted_score) - 1]


def average_precision(score: np.ndarray, label: np.ndarray, weight: np.ndarray | None = None) -> float:
    w = np.ones(len(score)) if weight is None else weight
    s, y, w = _sorted(score, label.astype(bool), w)
    tp = np.cumsum(w * y)
    total = tp[-1] if len(tp) else 0.0
    if total <= 0:
        return float("nan")
    ends = _distinct_ends(s)
    prec = tp[ends] / np.cumsum(w)[ends]
    rec = tp[ends] / total
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def auroc(score: np.ndarray, label: np.ndarray, weight: np.ndarray | None = None) -> float:
    w = np.ones(len(score)) if weight is None else weight
    s, y, w = _sorted(score, label.astype(bool), w)
    pos, neg = (w * y).sum(), (w * ~y).sum()
    if pos <= 0 or neg <= 0:
        return float("nan")
    ends = _distinct_ends(s)
    tpr = np.r_[0.0, np.cumsum(w * y)[ends] / pos]
    fpr = np.r_[0.0, np.cumsum(w * ~y)[ends] / neg]
    return float(np.trapezoid(tpr, fpr))


def risk_coverage(
    score: np.ndarray, risk: np.ndarray, weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and mean risk of the retained set when keeping the most confident faces first."""
    w = np.ones(len(score)) if weight is None else weight
    s, r, w = _sorted(score, risk.astype(np.float64), w)
    ends = _distinct_ends(s)
    cw = np.cumsum(w)
    return cw[ends] / cw[-1], np.cumsum(w * r)[ends] / cw[ends]


def aurc(score: np.ndarray, risk: np.ndarray, weight: np.ndarray | None = None) -> float:
    cov, rk = risk_coverage(score, risk, weight)
    return float(np.trapezoid(np.r_[rk[0], rk], np.r_[0.0, cov]))


def excess_aurc(score: np.ndarray, risk: np.ndarray, weight: np.ndarray | None = None) -> float:
    """AURC minus the AURC of the oracle ranking (by true risk); 0 is perfect."""
    return aurc(score, risk, weight) - aurc(-risk.astype(np.float64), risk, weight)


def threshold_at_coverage(score: np.ndarray, weight: np.ndarray, coverage: float) -> float:
    """Score threshold whose retained set (score >= thr) covers ~``coverage`` of the total weight.

    Used to compare confidence estimators at the *same* coverage as the
    certificate's threshold, so that no baseline is judged at a worse operating point.
    """
    if len(score) == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    cw = np.cumsum(weight[order]) / max(weight.sum(), 1e-12)
    k = min(int(np.searchsorted(cw, np.clip(coverage, 0.0, 1.0))), len(score) - 1)
    return float(score[order][k])


def risk_coverage_curve(score: np.ndarray, risk: np.ndarray, weight: np.ndarray, n_points: int = 50) -> dict:
    """Risk-coverage curve resampled at evenly spaced coverages (for plots)."""
    cov, rk = risk_coverage(score, risk, weight)
    grid = np.linspace(1.0 / n_points, 1.0, n_points)
    idx = np.minimum(np.searchsorted(cov, grid), len(cov) - 1)
    return {"coverage": grid.tolist(), "risk": rk[idx].tolist()}


def expected_calibration_error(
    prob: np.ndarray, label: np.ndarray, weight: np.ndarray | None = None, bins: int = 10
) -> float:
    w = np.ones(len(prob)) if weight is None else weight
    idx = np.minimum((np.clip(prob, 0, 1) * bins).astype(int), bins - 1)
    total = w.sum()
    ece = 0.0
    for b in range(bins):
        m = idx == b
        wb = w[m].sum()
        if wb > 0:
            ece += wb / total * abs(np.average(label[m], weights=w[m]) - np.average(prob[m], weights=w[m]))
    return float(ece)


def brier(prob: np.ndarray, label: np.ndarray, weight: np.ndarray | None = None) -> float:
    return float(np.average((np.clip(prob, 0, 1) - label) ** 2, weights=weight))


def confidence_metrics(
    score: np.ndarray,
    labels: dict[str, np.ndarray],
    weight: np.ndarray,
    threshold: float | None = None,
    max_spearman: int = 200_000,
    isotonic: dict | None = None,
) -> dict:
    """All metrics of one estimator. ``isotonic`` is its score -> P(accurate) map from the calibration split.

    Raw ECE/Brier only make sense for scores meant as probabilities, which the
    alternatives are not; ``ece_cal``/``brier_cal`` recalibrate every estimator the same way.
    """
    acc = labels["accurate"].astype(bool)
    out = {
        "ap_accurate": average_precision(score, acc, weight),
        "auroc_accurate": auroc(score, acc, weight),
        "ap_position": average_precision(score, labels["position"], weight),
        "auroc_position": auroc(score, labels["position"], weight),
        "ap_observed": average_precision(score, labels["observed"], weight),
        "auroc_observed": auroc(score, labels["observed"], weight),
        "aurc": aurc(score, ~acc, weight),
        "eaurc": excess_aurc(score, ~acc, weight),
        "aurc_dist": aurc(score, labels["dist"], weight),
        "eaurc_dist": excess_aurc(score, labels["dist"], weight),
        "ece": expected_calibration_error(score, acc.astype(np.float64), weight),
        "brier": brier(score, acc.astype(np.float64), weight),
        "ap_strict": average_precision(score, labels["strict"], weight),
        "base_rate_accurate": float(np.average(acc, weights=weight)),
    }
    if isotonic is not None:
        p = apply_isotonic(score, np.asarray(isotonic["x"]), np.asarray(isotonic["y"]))
        out["ece_cal"] = expected_calibration_error(p, acc.astype(np.float64), weight)
        out["brier_cal"] = brier(p, acc.astype(np.float64), weight)
    sub = np.arange(len(score))
    if len(sub) > max_spearman:
        sub = np.random.default_rng(0).choice(len(score), max_spearman, replace=False)
    out["spearman"] = float(spearmanr(score[sub], -labels["dist"][sub]).statistic) if len(sub) > 2 else float("nan")
    if threshold is not None:
        sel = score >= threshold
        ws = weight[sel].sum()
        out["precision_at_threshold"] = float(weight[sel & acc].sum() / ws) if ws > 0 else float("nan")
        out["precision_strict_at_threshold"] = (
            float(weight[sel & labels["strict"]].sum() / ws) if ws > 0 else float("nan")
        )
        out["recall_at_threshold"] = float(weight[sel & acc].sum() / max(weight[acc].sum(), 1e-12))
        out["coverage_at_threshold"] = float(ws / weight.sum())
    return out


def isotonic_fit(
    score: np.ndarray, label: np.ndarray, weight: np.ndarray | None = None, n_knots: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Monotone (pool-adjacent-violators) map score -> P(accurate), returned as knots.

    Faces are first grouped into at most ``n_knots`` bins of equal weight, so that every part of the
    score range is represented by its share of the surface; equal scores always share a bin.
    """
    w = np.ones(len(score)) if weight is None else np.asarray(weight, dtype=np.float64)
    order = np.argsort(score, kind="stable")
    x, y, w = score[order].astype(np.float64), label[order].astype(np.float64), w[order]
    _, first, tie = np.unique(x, return_index=True, return_inverse=True)
    bins = np.minimum((np.cumsum(w) - w) / w.sum() * n_knots, n_knots - 1).astype(int)[first][tie]
    _, bins = np.unique(bins, return_inverse=True)
    mass = np.bincount(bins, w)
    centre, mean = np.bincount(bins, w * x) / mass, np.bincount(bins, w * y) / mass
    blocks: list[list] = []  # [mean label, weight, number of bins]
    for v, m in zip(mean, mass):
        blocks.append([v, m, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, m2, n2 = blocks.pop()
            v1, m1, n1 = blocks.pop()
            blocks.append([(v1 * m1 + v2 * m2) / (m1 + m2), m1 + m2, n1 + n2])
    return centre, np.concatenate([np.full(n, v) for v, _, n in blocks])


def apply_isotonic(score: np.ndarray, knots_x: np.ndarray, knots_y: np.ndarray) -> np.ndarray:
    return np.interp(score, knots_x, knots_y)
