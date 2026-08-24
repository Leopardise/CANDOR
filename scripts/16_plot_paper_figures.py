#!/usr/bin/env python3
"""Generate paper figures from already-computed results (no GPU / no re-run).

Figure A -- Chamfer vs. support-angle scatter, per scene per method, parsed
directly from `outputs/baselines_compare/compare/TABLE.md`. Visualizes the
central claim: CANDOR (ours) occupies the bottom-left (low Chamfer, low
support angle) on ScanNet/Replica, while baselines trade one for the other.

Figure B -- Certificate precision/recall/F1 vs. threshold, averaged over the
6 synthetic shapes, from cached `cert_arrays.npz` (score + gt_observed) --
pure re-evaluation, no geometry recomputation.

Figure C -- Certificate component-ablation bar chart from
`outputs/contact_cert/paper/ablation/ablation_components.json`.

Usage:
    python scripts/16_plot_paper_figures.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLE_MD = ROOT / "outputs" / "baselines_compare" / "compare" / "TABLE.md"
SYNTH_ROOT = ROOT / "outputs" / "contact_cert" / "paper" / "synth_gt"
ABLATION_JSON = ROOT / "outputs" / "contact_cert" / "paper" / "ablation" / "ablation_components.json"
FIG_DIR = ROOT / "experiments" / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METHOD_LABEL = {
    "ours_contact_cert": "CANDOR (ours)",
    "2dgs": "2DGS",
    "sugar": "SuGaR",
    "triposr_generative": "TripoSR",
}
METHOD_COLOR = {
    "ours_contact_cert": "#1b9e77",
    "2dgs": "#7570b3",
    "sugar": "#d95f02",
    "triposr_generative": "#e7298a",
}
METHOD_MARKER = {
    "ours_contact_cert": "o",
    "2dgs": "^",
    "sugar": "s",
    "triposr_generative": "D",
}


def dataset_of(scene: str) -> str:
    if scene.startswith("eth3d_"):
        return "ETH3D"
    if scene.startswith("scannet_"):
        return "ScanNet"
    if scene.startswith("replica_"):
        return "Replica"
    return "other"


def parse_table(path: Path) -> list[dict]:
    rows = []
    row_re = re.compile(
        r"^\|\s*([\w.]+)\s*\|\s*([\w.]+)\s*\|\s*([YN])\s*\|\s*([\-\d.]+)\s*\|\s*([\-\d.]+)\s*\|\s*([\-\d.]+)\s*\|\s*$"
    )
    for line in path.read_text().splitlines():
        m = row_re.match(line.strip())
        if not m:
            continue
        scene, method, has_mesh, chamfer, support, tilt = m.groups()
        if has_mesh != "Y":
            continue
        try:
            rows.append(
                {
                    "scene": scene,
                    "method": method,
                    "dataset": dataset_of(scene),
                    "chamfer": float(chamfer),
                    "support_ang": float(support),
                    "tilt": float(tilt),
                }
            )
        except ValueError:
            continue
    return rows


def fig_a_scatter(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    datasets = ["ScanNet", "Replica", "ETH3D"]
    for ax, ds in zip(axes, datasets):
        sub = [r for r in rows if r["dataset"] == ds]
        for method in METHOD_LABEL:
            pts = [r for r in sub if r["method"] == method]
            if not pts:
                continue
            xs = [p["chamfer"] for p in pts]
            ys = [p["support_ang"] for p in pts]
            ax.scatter(
                xs, ys,
                s=26, alpha=0.75,
                c=METHOD_COLOR[method],
                marker=METHOD_MARKER[method],
                label=METHOD_LABEL[method],
                edgecolors="none",
            )
        ax.set_title(ds, fontsize=11)
        ax.set_xlabel("Visual Chamfer $\\downarrow$", fontsize=9)
        ax.set_xscale("log")
        ax.grid(alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("Support angle error (deg) $\\downarrow$", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.06), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIG_DIR / "chamfer_vs_support.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {out}")


def fig_b_threshold_curve() -> None:
    thresholds = np.linspace(0.05, 0.95, 37)
    shapes = [p.name for p in sorted(SYNTH_ROOT.iterdir()) if (p / "cert_arrays.npz").exists()]
    prec_all, rec_all, f1_all = [], [], []
    for shape in shapes:
        d = np.load(SYNTH_ROOT / shape / "cert_arrays.npz")
        score, gt = d["score"], d["gt_observed"].astype(bool)
        prec, rec, f1 = [], [], []
        for thr in thresholds:
            pred = score >= thr
            tp = float((pred & gt).sum())
            fp = float((pred & ~gt).sum())
            fn = float((~pred & gt).sum())
            p = tp / (tp + fp + 1e-9)
            r = tp / (tp + fn + 1e-9)
            prec.append(p)
            rec.append(r)
            f1.append(2 * p * r / (p + r + 1e-9))
        prec_all.append(prec)
        rec_all.append(rec)
        f1_all.append(f1)
    prec_m, rec_m, f1_m = np.mean(prec_all, axis=0), np.mean(rec_all, axis=0), np.mean(f1_all, axis=0)

    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(thresholds, prec_m, label="Precision", color="#1b9e77", lw=2)
    ax.plot(thresholds, rec_m, label="Recall", color="#d95f02", lw=2)
    ax.plot(thresholds, f1_m, label="F1", color="#7570b3", lw=2, linestyle="--")
    ax.axvline(0.45, color="gray", lw=1, linestyle=":")
    ax.text(0.46, 0.05, r"$\tau=0.45$", fontsize=8, color="gray")
    ax.set_xlabel("Certificate threshold $\\tau$", fontsize=9)
    ax.set_ylabel("Score", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    out = FIG_DIR / "cert_threshold_curve.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {out}")


def fig_c_ablation_bar() -> None:
    if not ABLATION_JSON.exists():
        print(f"[skip] {ABLATION_JSON} missing; run scripts/15_cert_ablation_synth.py first")
        return
    results = json.loads(ABLATION_JSON.read_text())
    names = ["support_only", "density_only", "normal_only", "freespace_only", "no_freespace", "full"]
    nice = {
        "support_only": "Support\nonly",
        "density_only": "Density\nonly",
        "normal_only": "Normal\nonly",
        "freespace_only": "Free-space\nonly",
        "no_freespace": "No\nfree-space",
        "full": "Full\n(ours)",
    }
    ap_means = [np.mean([r["ablations"][n]["ap"] for r in results]) for n in names]
    f1_means = [np.mean([r["ablations"][n]["best_f1"] for r in results]) for n in names]

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.bar(x - w / 2, ap_means, width=w, label="AP", color="#1b9e77")
    ax.bar(x + w / 2, f1_means, width=w, label="Best F1", color="#7570b3")
    ax.set_xticks(x)
    ax.set_xticklabels([nice[n] for n in names], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, linewidth=0.5, axis="y")
    fig.tight_layout()
    out = FIG_DIR / "cert_ablation_bar.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {out}")


def main() -> None:
    rows = parse_table(TABLE_MD)
    print(f"[info] parsed {len(rows)} mesh=Y rows from {TABLE_MD}")
    fig_a_scatter(rows)
    fig_b_threshold_curve()
    fig_c_ablation_bar()


if __name__ == "__main__":
    main()
