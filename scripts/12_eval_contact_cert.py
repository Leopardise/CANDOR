#!/usr/bin/env python3
"""Evaluate contact-ready metrics (with optional GT mesh)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.contact_metrics import ContactEvalConfig, evaluate_contact_ready
from contact_cert.io_utils import dump_json, load_mesh


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred_mesh", type=Path, required=True)
    ap.add_argument("--gt_mesh", type=Path, default=None)
    ap.add_argument("--cert_npz", type=Path, default=None)
    ap.add_argument("--out_json", type=Path, required=True)
    ap.add_argument("--up", type=float, nargs=3, default=[0, 0, 1])
    args = ap.parse_args()

    pred = load_mesh(args.pred_mesh)
    gt = load_mesh(args.gt_mesh) if args.gt_mesh else None
    cert = None
    if args.cert_npz and args.cert_npz.is_file():
        data = np.load(args.cert_npz)
        cert = data["certified"].astype(bool) if "certified" in data.files else None
        if cert is None and "score" in data.files:
            cert = data["score"] >= 0.45

    metrics = evaluate_contact_ready(
        pred,
        gt_mesh=gt,
        pred_cert=cert,
        up=np.asarray(args.up, dtype=float),
        cfg=ContactEvalConfig(),
    )
    dump_json(args.out_json, metrics)
    print(f"[eval] wrote {args.out_json}", flush=True)
    if "visual_chamfer" in metrics:
        print(f"  visual_chamfer={metrics['visual_chamfer']:.4f}", flush=True)
    if "all_support_ang" in metrics:
        print(
            f"  support_ang all/cert/uncert="
            f"{metrics.get('all_support_ang')}/"
            f"{metrics.get('cert_support_ang')}/"
            f"{metrics.get('uncert_support_ang')}",
            flush=True,
        )
    print(f"  resting={metrics.get('resting')}", flush=True)


if __name__ == "__main__":
    main()
