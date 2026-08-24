#!/usr/bin/env python3
"""Aggregate the view-count sweep (n_cameras ablation) into a table + figure.

Reads outputs/contact_cert/paper/ablation/view_sweep/n{6,10,14,24}/table.json
plus the canonical n=18 run at outputs/contact_cert/paper/synth_gt/table.json,
and produces:
  outputs/contact_cert/paper/ablation/view_sweep_summary.md
  experiments/paper/figures/cert_view_sweep.pdf (+ .png)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ABLATION_DIR = ROOT / "outputs" / "contact_cert" / "paper" / "ablation"
VIEW_SWEEP = ABLATION_DIR / "view_sweep"
CANONICAL = ROOT / "outputs" / "contact_cert" / "paper" / "synth_gt" / "table.json"
FIG_DIR = ROOT / "experiments" / "paper" / "figures"


def load_table(path: Path) -> list[dict]:
    return json.loads(path.read_text())["rows"]


def main() -> None:
    n_to_rows: dict[int, list[dict]] = {}
    n_to_rows[18] = load_table(CANONICAL)
    for d in sorted(VIEW_SWEEP.iterdir()):
        if not d.is_dir() or not (d / "table.json").exists():
            continue
        n = int(d.name.lstrip("n"))
        n_to_rows[n] = load_table(d / "table.json")

    ns = sorted(n_to_rows)
    ap_mean, ap_std, f1_mean, cf_mean = [], [], [], []
    for n in ns:
        rows = n_to_rows[n]
        aps = [r["ap"] for r in rows]
        f1s = [r["best_f1"] for r in rows]
        cfs = [r["certified_frac"] for r in rows]
        ap_mean.append(np.mean(aps))
        ap_std.append(np.std(aps))
        f1_mean.append(np.mean(f1s))
        cf_mean.append(np.mean(cfs))

    # Markdown table
    lines = [
        "# Certificate robustness to view count (synthetic GT, mean over 6 shapes)",
        "",
        "Fewer orbit cameras -> less multi-view support evidence; certificate AP "
        "degrades gracefully rather than collapsing, and the certified fraction "
        "shrinks (more of the surface is honestly flagged uncertified) as views "
        "drop, which is the intended honest-abstention behavior.",
        "",
        "| n_cameras | mean AP | mean best-F1 | mean certified frac |",
        "|---:|---:|---:|---:|",
    ]
    for i, n in enumerate(ns):
        lines.append(f"| {n} | {ap_mean[i]:.3f} | {f1_mean[i]:.3f} | {cf_mean[i]:.3f} |")
    (ABLATION_DIR / "view_sweep_summary.md").write_text("\n".join(lines) + "\n")

    # Figure
    fig, ax1 = plt.subplots(figsize=(4.6, 3.2))
    ax1.errorbar(ns, ap_mean, yerr=ap_std, marker="o", color="#1b9e77",
                 label="Certificate AP", capsize=3, lw=2)
    ax1.plot(ns, f1_mean, marker="s", color="#7570b3", label="Best F1", lw=2, linestyle="--")
    ax1.set_xlabel("Number of orbit cameras", fontsize=9)
    ax1.set_ylabel("Score", fontsize=9)
    ax1.set_ylim(0.9, 1.02)
    ax2 = ax1.twinx()
    ax2.plot(ns, cf_mean, marker="^", color="#d95f02", label="Certified fraction", lw=2, linestyle=":")
    ax2.set_ylabel("Certified fraction", fontsize=9, color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    ax2.set_ylim(0.7, 1.02)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.5, frameon=False, loc="lower right")
    ax1.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    out = FIG_DIR / "cert_view_sweep.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {ABLATION_DIR / 'view_sweep_summary.md'}")
    print(f"[ok] wrote {out}")


if __name__ == "__main__":
    main()
