#!/usr/bin/env python3
"""Build contact-ready visual/collision assets from certificate scores."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.contact_refine import RefineConfig, build_contact_ready_assets
from contact_cert.io_utils import load_mesh


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--cert_npz", type=Path, required=True, help="certificates.npz from step 10")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--collision_depth", type=int, default=8)
    args = ap.parse_args()

    mesh = load_mesh(args.mesh)
    data = np.load(args.cert_npz)
    score = data["score"]
    certified = data["certified"].astype(bool) if "certified" in data.files else None
    cfg = RefineConfig(certify_threshold=args.threshold, collision_poisson_depth=args.collision_depth)
    assets = build_contact_ready_assets(mesh, score, args.out_dir, cfg=cfg, certified=certified)
    print(f"[assets] collision method={assets['meta']['method_collision']}", flush=True)
    print(f"[assets] certified_frac={assets['meta']['certified_frac']:.3f}", flush=True)
    print(f"[assets] wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
