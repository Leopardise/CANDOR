import numpy as np

from candor.calibrate import fit_threshold, fit_weights, weight_grid
from candor.certificate import combine
from candor.confidence import break_ties
from candor.evaluation.confidence import (
    apply_isotonic,
    auroc,
    average_precision,
    excess_aurc,
    expected_calibration_error,
    isotonic_fit,
    threshold_at_coverage,
)
from candor.evaluation.geometry import support_metrics, surface_metrics
from candor.evaluation.stats import bootstrap_ci, holm, paired_comparison
from candor.geometry import TriMesh


def test_ranking_metrics_on_known_cases():
    y = np.array([1, 1, 0, 0], bool)
    assert average_precision(np.array([0.9, 0.8, 0.2, 0.1]), y) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 1.0
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 0.0
    # ties count as half
    assert np.isclose(auroc(np.ones(4), y), 0.5)
    # AP = mean precision at each positive: ranks 1 and 3 -> (1 + 2/3) / 2
    assert np.isclose(average_precision(np.array([0.9, 0.5, 0.8, 0.1]), np.array([1, 1, 0, 0], bool)), (1 + 2 / 3) / 2)
    # weights act like replicated samples
    w = np.array([2.0, 1.0, 1.0, 1.0])
    s = np.array([0.9, 0.5, 0.8, 0.1])
    rep_s, rep_y = np.r_[s, 0.9], np.r_[y, True]
    assert np.isclose(average_precision(s, y, w), average_precision(rep_s, rep_y))


def test_eaurc_zero_for_oracle_and_positive_for_reversed():
    rng = np.random.default_rng(0)
    risk = (rng.random(500) < 0.3).astype(float)
    assert np.isclose(excess_aurc(-risk, risk), 0.0)
    assert excess_aurc(risk, risk) > 0.1


def test_ece_and_isotonic():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(float)
    assert expected_calibration_error(p, y) < 0.02
    skewed = p**3
    kx, ky = isotonic_fit(skewed, y)
    assert np.all(np.diff(ky) >= -1e-12)
    assert expected_calibration_error(apply_isotonic(skewed, kx, ky), y) < expected_calibration_error(skewed, y)


def test_threshold_at_coverage():
    s = np.linspace(0, 1, 101)
    w = np.ones(101)
    t = threshold_at_coverage(s, w, 0.3)
    assert abs(np.mean(s >= t) - 0.3) < 0.02


def test_matched_coverage_with_tied_scores():
    k = np.random.default_rng(0).integers(0, 5, 20000).astype(float)
    w = np.ones(len(k))
    s = break_ties(k)
    assert np.all((s >= k) & (s < k + 1e-6))
    for c in (0.3, 0.5, 0.7):
        assert abs(np.mean(s >= threshold_at_coverage(s, w, c)) - c) < 1e-3


def test_calibration_never_certifies_gated_faces():
    """Even when nearly all surface is accurate, score 0 (view gate failed) stays uncertified."""
    rng = np.random.default_rng(0)
    n = 5000
    y = rng.random(n) < 0.97
    terms = {k: rng.random(n) for k in ("support", "density", "normal", "freespace")}
    terms["gate"] = (rng.random(n) < 0.9).astype(float)
    w = np.ones(n)
    weights, _ = fit_weights([{"terms": terms, "accurate": y, "weight": w}], step=0.5)
    score = combine(terms, weights)
    tau = fit_threshold(score, y, w, 0.9)
    assert tau > 0 and not np.any((score >= tau) & (terms["gate"] == 0))
    assert all(np.isclose(sum(g[:3]), 1.0) and g[0] > 0 for g in weight_grid(0.1))


def test_surface_and_support_metrics():
    rng = np.random.default_rng(0)
    plane = TriMesh(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]))
    shifted = TriMesh(plane.vertices + [0, 0, 0.002], plane.faces)
    m = surface_metrics(shifted, plane, 0.005, 5000, 0.05, rng)
    assert np.isclose(m["accuracy"], 0.002, atol=1e-6) and m["fscore"] == 1.0 and m["outside_frac"] == 0.0
    s = support_metrics(shifted, plane, np.array([0, 0, 1.0]), 0.005, 20.0, 5000, rng)
    assert s["support_recall"] == 1.0 and s["support_normal_err_deg"] < 1e-3
    floater = TriMesh(plane.vertices + [0, 0, 5.0], plane.faces)
    m = surface_metrics(floater, plane, 0.005, 5000, 0.05, rng)
    assert m["outside_frac"] == 1.0 and m["precision"] == 0.0


def test_stats():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 0.1, 50)
    mean, lo, hi = bootstrap_ci(v)
    assert lo < mean < hi
    a, b = rng.normal(1.0, 0.1, 30), rng.normal(2.0, 0.1, 30)
    c = paired_comparison(a, b, lower_is_better=True)
    assert c["wins_a"] == 30 and c["wilcoxon_p"] < 1e-3
    assert np.isclose(c["ratio_of_means"], a.mean() / b.mean())
    adj = holm({"x": 0.01, "y": 0.04, "z": float("nan")})
    assert np.isclose(adj["x"], 0.02) and np.isclose(adj["y"], 0.04) and np.isnan(adj["z"])


def test_isotonic_map_is_right_in_every_part_of_the_score_range():
    # Most of the mass sits near score 1, where nearly every face is accurate; the sparse middle must survive.
    rng = np.random.default_rng(0)
    score = np.r_[np.zeros(1000), rng.uniform(0.3, 0.9, 4000), rng.uniform(0.97, 1.0, 35000)]
    prob = np.where(score < 0.95, score**2, 0.995)
    label = (rng.random(len(score)) < prob).astype(float)
    mapped = apply_isotonic(score, *isotonic_fit(score, label))
    for lo, hi in ((0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.97, 1.0)):
        part = (score >= lo) & (score < hi)
        assert abs(mapped[part].mean() - label[part].mean()) < 0.03
