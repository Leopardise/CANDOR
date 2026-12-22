"""Paper figures from evaluated scenes (``candor figures``); matplotlib is optional.

risk_coverage_<dataset>.pdf     mean risk (1 - accurate, area-weighted) of the faces kept
                                when keeping the most confident ones first, for the
                                certificate and every alternative estimator on M_v
ablation_<dataset>.pdf          the same for the certificate with one term removed
grasp_outcomes_<dataset>.pdf    GT outcome of the grasps each policy would execute (first grasp per
                                object where objects are labelled, otherwise the top-k of the scene)

Identity is carried by line style as well as colour, and every plotted number is
in summary.csv.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .datasets.scene import Scene
from .io import ensure_dir, load_json
from .report import PRETTY, PRETTY_CONF

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#7a5cd6", "#8a5a3c", "#7f7f7f")
DASHES = (
    "-",
    (0, (5, 2)),
    (0, (1, 1.5)),
    (0, (6, 2, 1, 2)),
    (0, (3, 1, 1, 1, 1, 1)),
    (0, (8, 3)),
    (0, (2, 1)),
    (0, (4, 1, 1, 1)),
    (0, (1, 3)),
)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MAIN = (
    "certificate",
    "view_count",
    "support_only",
    "cloud_distance",
    "poisson_density",
    "bootstrap_poisson",
    "bayesrays",
    "vggt",
    "random",
)
ABLATION = (
    "certificate",
    "cert_without_support",
    "cert_without_density",
    "cert_without_normal",
    "cert_without_freespace",
    "cert_without_gate",
)
OUTCOMES = (
    ("success", "#257de0"),
    ("collision", "#f47230"),
    ("no_contact", "#00b894"),
    ("no_force_closure", "#f2a600"),
)


def _policy_label(policy: str) -> str:
    mesh, conf = policy.split("|")
    if mesh == "candor/M_v":
        return "CANDOR" if conf == "certificate" else "Classical (no certificate)"
    name = PRETTY.get(mesh, mesh)
    return f"{name} + certificate" if conf == "certificate" else name


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _mean_curves(scenes: list[Scene], mesh: str = "candor") -> dict[str, dict[str, np.ndarray]]:
    """dataset -> estimator -> (coverage grid, mean risk over scenes)."""
    acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    grids: dict[str, np.ndarray] = {}
    for scene in scenes:
        path = scene.work_dir / "eval" / "metrics.json"
        if not path.is_file():
            continue
        res = load_json(path)
        for conf, m in res.get("confidence", {}).get(mesh, {}).items():
            acc[res.get("dataset") or "unknown"][conf].append(m["curve"]["risk"])
            grids[res.get("dataset") or "unknown"] = np.asarray(m["curve"]["coverage"])
    return {ds: {c: (grids[ds], np.mean(np.asarray(v), axis=0)) for c, v in by.items()} for ds, by in acc.items()}


def _curve_plot(curves: dict, names: tuple[str, ...], title: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.4, 3.3), layout="constrained")
    for i, name in enumerate(n for n in names if n in curves):
        cov, risk = curves[name]
        ax.plot(
            cov,
            risk,
            color=SERIES[i % len(SERIES)],
            linestyle=DASHES[i % len(DASHES)],
            linewidth=2.0 if name == "certificate" else 1.4,
            label=PRETTY_CONF.get(name, name),
        )
    ax.set_xlabel("coverage (area fraction kept)")
    ax.set_ylabel("risk (inaccurate area fraction)")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=9, color=INK)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, labelcolor=INK, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.savefig(path)
    plt.close(fig)


def _outcome_plot(summary: list[dict], dataset: str, path: Path) -> bool:
    import matplotlib.pyplot as plt

    vals: dict[str, dict[str, float]] = defaultdict(dict)
    has_objects = any(s["dataset"] == dataset and s["section"] == "object_grasp" for s in summary)
    section = "object_grasp" if has_objects else "grasp"
    for s in summary:
        if s["dataset"] == dataset and s["section"] == section and s["role"] != "negative_control":
            vals[s["entry"]][s["metric"]] = s["mean"]
    policies = [
        p for p in sorted(vals) if p.split("|")[1] in ("quality", "certificate") and not vals[p].get("abstain", 0) >= 1
    ]
    if not policies:
        return False
    fig, ax = plt.subplots(figsize=(3.4, 0.3 * len(policies) + 1.3), layout="constrained")
    left = np.zeros(len(policies))
    for name, color in OUTCOMES:
        if name == "success":
            width = np.array([1 - sum(vals[p].get(f"frac_{o}", 0) or 0 for o, _ in OUTCOMES[1:]) for p in policies])
        else:
            width = np.array([vals[p].get(f"frac_{name}", 0) or 0 for p in policies])
        ax.barh(
            range(len(policies)),
            width,
            left=left,
            color=color,
            edgecolor="white",
            linewidth=1.0,
            height=0.6,
            label=name.replace("_", " "),
        )
        left += width
    ax.set_yticks(range(len(policies)), [_policy_label(p) for p in policies], fontsize=7, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of executed grasps")
    _style(ax)
    ax.grid(False, axis="y")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), labelcolor=INK)
    fig.savefig(path)
    plt.close(fig)
    return True


def make_figures(scenes: list[Scene], summary_csv: str | Path, out_dir: str | Path) -> list[Path]:
    import csv

    import matplotlib

    matplotlib.use("Agg")
    out_dir = ensure_dir(out_dir)
    written = []
    for dataset, curves in _mean_curves(scenes).items():
        for names, stem, title in ((MAIN, "risk_coverage", "confidence estimators"), (ABLATION, "ablation", "terms")):
            path = out_dir / f"{stem}_{dataset}.pdf"
            _curve_plot(curves, names, f"{dataset}: {title}", path)
            written.append(path)
    with open(summary_csv) as f:
        summary = [{**r, "mean": float(r["mean"])} for r in csv.DictReader(f)]
    for dataset in sorted({s["dataset"] for s in summary}):
        path = out_dir / f"grasp_outcomes_{dataset}.pdf"
        if _outcome_plot(summary, dataset, path):
            written.append(path)
    return written
