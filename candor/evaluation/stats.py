"""Statistics for per-scene results: bootstrap CIs, paired tests, ratios, wins.

Ratios are always *ratios of means* over the same scenes (never a mean of
per-scene or per-baseline ratios, which a single outlier dominates), with a
paired (scene-resampling) bootstrap CI, and are reported next to the paired
difference, a Wilcoxon signed-rank test and the win count.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.stats import wilcoxon

NAN = float("nan")


def _clean(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(a, dtype=np.float64) for a in arrays)
    ok = np.all([np.isfinite(a) for a in arrays], axis=0)
    return tuple(a[ok] for a in arrays)


@lru_cache(maxsize=16)
def _resamples(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) scene indices drawn with replacement; a report uses the same draws for every metric."""
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    idx.flags.writeable = False
    return idx


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, lower, upper) percentile bootstrap CI over finite values."""
    (v,) = _clean(values)
    if len(v) == 0:
        return NAN, NAN, NAN
    if len(v) == 1:
        return float(v.mean()), NAN, NAN
    boots = v[_resamples(len(v), n_boot, seed)].mean(axis=1)
    return float(v.mean()), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def paired_comparison(a: np.ndarray, b: np.ndarray, lower_is_better: bool, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Compare method A against B on the same scenes (pairs with a NaN are dropped)."""
    a, b = _clean(a, b)
    n = len(a)
    out = {"n_scenes": n}
    if n == 0:
        return {
            **out,
            "mean_a": NAN,
            "mean_b": NAN,
            "diff": NAN,
            "diff_lo": NAN,
            "diff_hi": NAN,
            "ratio_of_means": NAN,
            "ratio_lo": NAN,
            "ratio_hi": NAN,
            "wins_a": 0,
            "ties": 0,
            "wilcoxon_p": NAN,
        }
    idx = _resamples(n, n_boot, seed)
    diff_boot = (a[idx] - b[idx]).mean(axis=1)
    mb = b[idx].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_boot = a[idx].mean(axis=1) / mb
    ratio_boot = ratio_boot[np.isfinite(ratio_boot)]
    better = a < b if lower_is_better else a > b
    ties = np.isclose(a, b)
    diff = a - b
    try:
        p = float(wilcoxon(diff).pvalue) if n >= 2 and np.any(diff != 0) else NAN
    except ValueError:
        p = NAN
    return {
        **out,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(diff.mean()),
        "diff_lo": float(np.quantile(diff_boot, 0.025)),
        "diff_hi": float(np.quantile(diff_boot, 0.975)),
        "ratio_of_means": float(a.mean() / b.mean()) if b.mean() != 0 else NAN,
        "ratio_lo": float(np.quantile(ratio_boot, 0.025)) if len(ratio_boot) else NAN,
        "ratio_hi": float(np.quantile(ratio_boot, 0.975)) if len(ratio_boot) else NAN,
        "wins_a": int((better & ~ties).sum()),
        "ties": int(ties.sum()),
        "wilcoxon_p": p,
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (NaNs are passed through)."""
    items = [(k, p) for k, p in pvalues.items() if np.isfinite(p)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {k: NAN for k in pvalues}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[k] = running
    return adjusted
