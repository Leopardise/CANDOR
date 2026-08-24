#!/usr/bin/env python3
"""Compact supplementary contact-sheet: one row per scene, full-scene view only,
columns = [GT, CANDOR, 2DGS, SuGaR, TripoSR]. Reuses the honest color policy
from scripts/19_render_mesh_gallery.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module

gallery = import_module("19_render_mesh_gallery")

FIG_DIR = ROOT / "experiments" / "paper" / "figures" / "qualitative"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--out_name", default="contact_sheet")
    args = ap.parse_args()

    n_rows = len(args.scenes)
    n_cols = len(gallery.METHOD_ORDER)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.05 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r, scene in enumerate(args.scenes):
        metrics = {}
        for m in gallery.METHOD_ORDER:
            if m == "gt":
                continue
            mp = gallery.METHODS_DIR / m / scene / "metrics_vs_gt.json"
            import json
            metrics[m] = json.loads(mp.read_text()) if mp.exists() else {}

        for c, m in enumerate(gallery.METHOD_ORDER):
            mesh, albedo, _note = gallery.load_colored(m, scene)
            bbox = mesh.get_axis_aligned_bounding_box()
            img = gallery.render_offscreen(mesh, albedo, bbox, width=340, height=260)
            ax = axes[r, c]
            ax.imshow(img)
            ax.axis("off")
            if r == 0:
                is_ours = m == "ours_contact_cert"
                ax.set_title(gallery.METHOD_LABELS[m], fontsize=10, fontweight="bold",
                              color="#0a6b4f" if is_ours else "black")
            if c == 0:
                ax.text(-0.10, 0.5, scene.replace("_", "\n"), transform=ax.transAxes,
                         rotation=0, va="center", ha="right", fontsize=7.5)
            if m != "gt" and metrics.get(m):
                mm = metrics[m]
                is_ours = m == "ours_contact_cert"
                ax.text(0.5, -0.06,
                         f"C={mm['visual_chamfer']:.3f}  S={mm['all_support_ang']:.0f}$^\\circ$",
                         transform=ax.transAxes, ha="center", va="top", fontsize=7,
                         color="#0a6b4f" if is_ours else "black")
        print(f"[contact-sheet] row done: {scene}")

    plt.subplots_adjust(wspace=0.03, hspace=0.25, left=0.09)
    out_png = FIG_DIR / f"{args.out_name}.png"
    out_pdf = FIG_DIR / f"{args.out_name}.pdf"
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.15, dpi=170)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.15, dpi=170)
    plt.close(fig)
    print(f"[contact-sheet] wrote {out_png}")


if __name__ == "__main__":
    main()
