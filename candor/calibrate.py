"""Fit the certificate weights and threshold on a calibration split only.

Inputs per calibration scene (written by ``candor run``): CANDOR's per-face
certificate terms (``methods/candor/certificate.npz``) and GT face labels
(``eval/labels_candor.npz``). The target is the *accurate* label (the face is
within the evaluation threshold of GT with a consistent normal), not mere
visibility.

1. Weights: grid search maximising pooled, area-weighted AP. AP does not change
   when all weights are scaled together, so the three positive weights are
   normalised to sum to 1; the score then uses the whole [0, 1] range.
2. Threshold: the smallest *positive* tau whose pooled precision reaches the
   target. A zero score means "failed the view gate or no evidence" and is never
   certifiable, whatever the base rate of accurate surface is.
3. Leave-one-scene-out (LOSO): refit 1-2 on all but one scene and report AP,
   precision and coverage on the held-out scene.
4. One isotonic map from score to P(accurate) for *every* confidence estimator,
   so that calibration error on the test split compares like with like; for the
   certificate also the LOSO ECE before/after.

The resulting JSON is loaded with ``certificate.weights_file`` in the config.
Test scenes must not appear in the calibration split.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from .certificate import combine
from .confidence import term_ablations
from .datasets.scene import Scene
from .evaluation.confidence import apply_isotonic, average_precision, expected_calibration_error, isotonic_fit
from .io import dump_json

TERMS = ("support", "density", "normal", "freespace")


def load_calibration_data(scenes: list[Scene], max_faces: int = 20_000, seed: int = 0) -> list[dict]:
    """Per scene: the four terms, accurate labels and face areas (area-weighted subsample)."""
    rng = np.random.default_rng(seed)
    data = []
    for scene in scenes:
        cert = scene.work_dir / "methods" / "candor" / "certificate.npz"
        labels = scene.work_dir / "eval" / "labels_candor.npz"
        if not (cert.is_file() and labels.is_file()):
            raise FileNotFoundError(f"{scene.name}: run the pipeline through 'evaluate' first")
        c, lab = np.load(cert), np.load(labels)
        area = lab["area"].astype(np.float64)
        idx = np.arange(len(area))
        if len(idx) > max_faces:
            idx = np.sort(rng.choice(len(area), max_faces, replace=False, p=area / area.sum()))
            w = np.ones(len(idx)) * area.sum() / len(idx)  # area-proportional sample, equal weights
        else:
            w = area
        terms = {t: c[f"c_{t}"][idx].astype(np.float64) for t in TERMS}
        if "c_gate" in c:
            terms["gate"] = c["c_gate"][idx].astype(np.float64)
        confs = np.load(cert.parent / "confidences.npz")
        data.append(
            {
                "scene": scene.name,
                "terms": terms,
                "confidences": {k: confs[k][idx] for k in confs.files if not k.startswith("cert_without_")},
                "accurate": lab["accurate"][idx].astype(bool),
                "weight": w,
            }
        )
    return data


def _pool(data: list[dict]) -> tuple[dict, np.ndarray, np.ndarray]:
    keys = [t for t in (*TERMS, "gate") if all(t in d["terms"] for d in data)]
    terms = {t: np.concatenate([d["terms"][t] for d in data]) for t in keys}
    # each scene contributes equally, regardless of its size
    w = np.concatenate([d["weight"] / d["weight"].sum() for d in data])
    return terms, np.concatenate([d["accurate"] for d in data]), w


def weight_grid(step: float = 0.1, w_e_max: float = 0.6) -> list[tuple[float, float, float, float]]:
    """(w_s, w_d, w_n) on the unit simplex with w_s > 0, times the free-space penalty w_e."""
    n = round(1.0 / step)
    simplex = [(i / n, j / n, (n - i - j) / n) for i in range(1, n + 1) for j in range(n + 1 - i)]
    return [(*p, float(e)) for p, e in itertools.product(simplex, np.round(np.arange(0.0, w_e_max + 1e-9, step), 6))]


def fit_weights(data: list[dict], step: float = 0.1) -> tuple[tuple[float, ...], float]:
    terms, y, w = _pool(data)
    best, best_ap = (), -1.0
    for weights in weight_grid(step):
        ap = average_precision(combine(terms, weights), y, w)
        if ap > best_ap:
            best, best_ap = tuple(float(x) for x in weights), ap
    return best, best_ap


def fit_threshold(score: np.ndarray, y: np.ndarray, w: np.ndarray, target_precision: float) -> float:
    order = np.argsort(-score, kind="stable")
    s, yy, ww = score[order], y[order], w[order]
    prec = np.cumsum(ww * yy) / np.cumsum(ww)
    ends = np.r_[np.where(np.diff(s))[0], len(s) - 1]  # only cut between distinct scores
    ends = ends[s[ends] > 0]  # score 0 = gated out: never certifiable
    if len(ends) == 0:
        raise ValueError("no calibration face has a positive certificate score")
    ok = ends[prec[ends] >= target_precision]
    return float(s[ok.max()]) if len(ok) else float(s[0])


def _evaluate(d: dict, weights: tuple, tau: float) -> dict:
    s = combine(d["terms"], weights)
    sel = s >= tau
    w, y = d["weight"], d["accurate"]
    return {
        "ap": average_precision(s, y, w),
        "precision": float(w[sel & y].sum() / w[sel].sum()) if sel.any() else float("nan"),
        "coverage": float(w[sel].sum() / w.sum()),
    }


def calibrate(
    scenes: list[Scene], out: str | Path, target_precision: float = 0.95, step: float = 0.1, loso: bool = True
) -> dict:
    data = load_calibration_data(scenes)
    weights, pooled_ap = fit_weights(data, step)
    terms, y, w = _pool(data)
    score = combine(terms, weights)
    tau = fit_threshold(score, y, w, target_precision)
    sel = score >= tau
    scores = {"certificate": score, **term_ablations(terms, weights)}
    names = set.intersection(*(set(d["confidences"]) for d in data))
    scores.update({k: np.concatenate([d["confidences"][k] for d in data]) for k in sorted(names)})
    maps = {}
    for name, s in scores.items():
        x, p = isotonic_fit(s, y.astype(float), w)
        maps[name] = {"x": x.tolist(), "y": p.tolist()}
    result: dict = {
        "weights": dict(zip(TERMS, weights)),
        "threshold": tau,
        "target_precision": target_precision,
        "grid_step": step,
        "calibration_scenes": [d["scene"] for d in data],
        "pooled_ap": pooled_ap,
        "base_rate_accurate": float(w[y].sum() / w.sum()),
        "precision_at_threshold": float(w[sel & y].sum() / w[sel].sum()),
        "coverage_at_threshold": float(w[sel].sum() / w.sum()),
        # False: every face that passes the view gate already meets the target precision,
        # i.e. the threshold adds nothing to the gate. Report it.
        "threshold_binding": bool(tau > score[score > 0].min()),
        "isotonic": maps,
        "loso": [],
    }
    if loso and len(data) > 1:
        for i, held in enumerate(data):
            train = data[:i] + data[i + 1 :]
            w_i, _ = fit_weights(train, step)
            t_terms, t_y, t_w = _pool(train)
            t_score = combine(t_terms, w_i)
            tau_i = fit_threshold(t_score, t_y, t_w, target_precision)
            ix, iy = isotonic_fit(t_score, t_y.astype(float), t_w)
            h_score = combine(held["terms"], w_i)
            result["loso"].append(
                {
                    "held_out": held["scene"],
                    "weights": dict(zip(TERMS, w_i)),
                    "threshold": tau_i,
                    **_evaluate(held, w_i, tau_i),
                    "ece_raw": expected_calibration_error(h_score, held["accurate"].astype(float), held["weight"]),
                    "ece_isotonic": expected_calibration_error(
                        apply_isotonic(h_score, ix, iy), held["accurate"].astype(float), held["weight"]
                    ),
                }
            )
    dump_json(out, result)
    return result
