"""Surface-reconstruction metrics against a ground-truth mesh.

All distances are exact point-to-triangle distances in scene units (metres for
every dataset in the benchmark).

Accuracy / precision are computed on prediction samples inside the GT bounding
box expanded by ``bbox_margin`` x GT diagonal; the area fraction outside that
box is reported separately as ``outside_frac``. Floaters far outside the scene
therefore cannot dominate the mean (the SuGaR effect in the original
submission), but they are not hidden either.

Support metric (single definition, used everywhere):
  GT support samples are area-uniform GT surface samples whose outward normal
  is within ``support_up_angle_deg`` of gravity-up (floors, table tops, seats,
  shelves: where objects rest). For each, the closest predicted surface point
  is found. ``support_recall`` is the fraction within ``threshold``;
  ``support_normal_err_deg`` is the mean unoriented angle between predicted
  and GT normals over the recalled samples only. Walls and other non-support
  surfaces never enter this metric, and completeness and normal accuracy are
  reported as separate numbers.
"""

from __future__ import annotations

import numpy as np

from ..geometry import TriMesh, unit
from ..raycast import RayCaster

NAN = float("nan")


def surface_metrics(
    pred: TriMesh,
    gt: TriMesh,
    threshold: float,
    n_samples: int,
    bbox_margin: float,
    rng: np.random.Generator,
    gt_caster: RayCaster | None = None,
) -> dict:
    out = {"threshold": threshold, "pred_faces": int(pred.n_faces), "pred_area": pred.area()}
    if pred.is_empty:
        return {
            **out,
            "accuracy": NAN,
            "completeness": NAN,
            "chamfer": NAN,
            "precision": 0.0,
            "recall": 0.0,
            "fscore": 0.0,
            "outside_frac": NAN,
            "empty": True,
        }
    gt_caster = gt_caster or RayCaster(gt)
    lo, hi = gt.bounds()
    margin = bbox_margin * gt.diagonal()
    pp, _ = pred.sample(n_samples, rng)
    inside = np.all((pp >= lo - margin) & (pp <= hi + margin), axis=1)
    d_pred = gt_caster.distance(pp[inside])
    gp, _ = gt.sample(n_samples, rng)
    d_gt = RayCaster(pred).distance(gp)
    precision = float(np.mean(d_pred <= threshold)) if len(d_pred) else 0.0
    recall = float(np.mean(d_gt <= threshold))
    accuracy = float(d_pred.mean()) if len(d_pred) else NAN
    completeness = float(d_gt.mean())
    return {
        **out,
        "accuracy": accuracy,
        "accuracy_median": float(np.median(d_pred)) if len(d_pred) else NAN,
        "completeness": completeness,
        "completeness_median": float(np.median(d_gt)),
        "chamfer": 0.5 * (accuracy + completeness) if len(d_pred) else NAN,
        "precision": precision,
        "recall": recall,
        "fscore": 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0,
        "outside_frac": float(1.0 - inside.mean()),
        "empty": False,
    }


def support_metrics(
    pred: TriMesh,
    gt: TriMesh,
    up: np.ndarray,
    threshold: float,
    up_angle_deg: float,
    n_samples: int,
    rng: np.random.Generator,
) -> dict:
    up = unit(np.asarray(up, dtype=np.float64))
    gp, gfi = gt.sample(n_samples, rng)
    gn = gt.face_normals()[gfi]
    support = gn @ up >= np.cos(np.deg2rad(up_angle_deg))
    n_sup = int(support.sum())
    if n_sup == 0:
        return {
            "support_samples": 0,
            "support_recall": NAN,
            "support_normal_err_deg": NAN,
            "support_normal_err_median_deg": NAN,
        }
    if pred.is_empty:
        return {
            "support_samples": n_sup,
            "support_recall": 0.0,
            "support_normal_err_deg": NAN,
            "support_normal_err_median_deg": NAN,
        }
    _, pfi, d = RayCaster(pred).closest(gp[support])
    rec = d <= threshold
    cos = np.abs((pred.face_normals()[pfi[rec]] * gn[support][rec]).sum(axis=1))
    ang = np.degrees(np.arccos(np.clip(cos, 0.0, 1.0)))
    return {
        "support_samples": n_sup,
        "support_recall": float(rec.mean()),
        "support_normal_err_deg": float(ang.mean()) if len(ang) else NAN,
        "support_normal_err_median_deg": float(np.median(ang)) if len(ang) else NAN,
    }
