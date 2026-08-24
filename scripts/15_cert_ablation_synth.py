#!/usr/bin/env python3
"""Certificate component ablation on the synthetic ground-truth benchmark.

Reuses already-computed geometry (pred_mesh.ply, visible_cloud.ply,
cameras.json, cert_arrays.npz) from `outputs/contact_cert/paper/synth_gt/`.
Computes the four certificate components ONCE per shape (classical CPU
geometry, no GPU / no training), then reweights them into five ablated
scoring functions and evaluates AP / best-F1 against the cached ground-truth
visibility mask (`gt_observed`).

Ablations:
  support_only    -- w=(1,0,0,0)
  density_only    -- w=(0,1,0,0)
  normal_only     -- w=(0,0,1,0)
  freespace_only  -- w=(0,0,0,1)  (score = -penalty, clipped; expected weak)
  no_freespace    -- full model with w_freespace=0 (isolates the subtracted term's contribution)
  full            -- default weights (0.45, 0.35, 0.15, 0.20)

Usage:
    python scripts/15_cert_ablation_synth.py
    python scripts/15_cert_ablation_synth.py --objects sphere box
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contact_cert.cameras import cameras_from_dict
from contact_cert.certificates import CertificateConfig, compute_face_certificates
from contact_cert.contact_metrics import certificate_quality_vs_gt
from contact_cert.io_utils import load_cloud, load_json, load_mesh

DEFAULT_OBJECTS = ["sphere", "box", "cylinder", "cone", "torus", "icosahedron"]
SYNTH_ROOT = ROOT / "outputs" / "contact_cert" / "paper" / "synth_gt"

# (w_support, w_density, w_normal, w_freespace)
ABLATIONS: dict[str, tuple[float, float, float, float]] = {
    "support_only": (1.0, 0.0, 0.0, 0.0),
    "density_only": (0.0, 1.0, 0.0, 0.0),
    "normal_only": (0.0, 0.0, 1.0, 0.0),
    "freespace_only": (0.0, 0.0, 0.0, 1.0),
    "no_freespace": (0.45, 0.35, 0.15, 0.0),
    "full": (0.45, 0.35, 0.15, 0.20),
}


def score_from_components(comp: dict[str, np.ndarray], w: tuple[float, float, float, float]) -> np.ndarray:
    ws, wd, wn, wf = w
    if wf > 0 and ws == 0 and wd == 0 and wn == 0:
        # freespace_only: penalty-only score, higher = more free space (bad),
        # so certificate should be *low* free-space => score = 1 - penalty.
        raw = wf * (1.0 - comp["freespace_penalty"])
    else:
        raw = (
            ws * comp["support"]
            + wd * comp["density"]
            + wn * comp["normal_agree"]
            - wf * comp["freespace_penalty"]
        )
    return np.clip(raw, 0.0, 1.0)


def run_shape(shape: str) -> dict:
    scene_dir = SYNTH_ROOT / shape
    t0 = time.time()
    mesh = load_mesh(scene_dir / "pred_mesh.ply")
    cloud = load_cloud(scene_dir / "visible_cloud.ply")
    cameras = cameras_from_dict(load_json(scene_dir / "cameras.json"))
    gt_obs = np.load(scene_dir / "cert_arrays.npz")["gt_observed"]

    # One expensive geometry pass; components don't depend on weights.
    cert = compute_face_certificates(mesh, cameras, cloud, cfg=CertificateConfig())
    comp = cert["components"]

    # Sanity check: reweighting with default weights reproduces cached score.
    full_check = score_from_components(comp, ABLATIONS["full"])
    max_diff = float(np.max(np.abs(full_check - cert["score"])))

    rows = {}
    for name, w in ABLATIONS.items():
        score = score_from_components(comp, w)
        q = certificate_quality_vs_gt(score, gt_obs)
        rows[name] = {
            "ap": q["ap"],
            "best_f1": q["best"]["f1"],
            "best_thr": q["best"]["thr"],
            "best_precision": q["best"]["precision"],
            "best_recall": q["best"]["recall"],
            "certified_frac_at_best": q["best"]["cert_frac"],
        }
    elapsed = time.time() - t0
    print(f"[ok] {shape}: n_faces={len(cert['score'])} full_reproduce_diff={max_diff:.2e} "
          f"({elapsed:.1f}s)", flush=True)
    return {"shape": shape, "n_faces": int(len(cert["score"])), "reproduce_diff": max_diff, "ablations": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objects", nargs="+", default=DEFAULT_OBJECTS)
    ap.add_argument(
        "--out_dir", type=Path, default=ROOT / "outputs" / "contact_cert" / "paper" / "ablation"
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for shape in args.objects:
        scene_dir = SYNTH_ROOT / shape
        if not (scene_dir / "pred_mesh.ply").exists():
            print(f"[skip] {shape}: missing pred_mesh.ply at {scene_dir}", flush=True)
            continue
        results.append(run_shape(shape))

    (args.out_dir / "ablation_components.json").write_text(json.dumps(results, indent=2))

    # Markdown table: mean +/- std over shapes, per ablation.
    names = list(ABLATIONS.keys())
    lines = [
        "# Certificate component ablation (synthetic GT, mean over 6 shapes)",
        "",
        "Component arrays computed once per shape from cached "
        "`pred_mesh.ply` / `visible_cloud.ply` / `cameras.json` "
        "(no GPU, no retraining); only the linear combination weights change.",
        "",
        "| Ablation | mean AP | mean best-F1 | mean thr* |",
        "|---|---:|---:|---:|",
    ]
    for name in names:
        aps = [r["ablations"][name]["ap"] for r in results]
        f1s = [r["ablations"][name]["best_f1"] for r in results]
        thrs = [r["ablations"][name]["best_thr"] for r in results]
        lines.append(
            f"| {name} | {np.mean(aps):.3f} | {np.mean(f1s):.3f} | {np.mean(thrs):.2f} |"
        )
    lines.append("")
    lines.append("## Per-shape detail")
    lines.append("")
    lines.append("| shape | " + " | ".join(f"{n} (AP)" for n in names) + " |")
    lines.append("|---|" + "---:|" * len(names))
    for r in results:
        row = [r["shape"]] + [f"{r['ablations'][n]['ap']:.3f}" for n in names]
        lines.append("| " + " | ".join(row) + " |")

    (args.out_dir / "ablation_components.md").write_text("\n".join(lines) + "\n")
    print(f"\n[done] wrote {args.out_dir / 'ablation_components.md'}")


if __name__ == "__main__":
    main()
