#!/usr/bin/env python3
"""Generate synthetic GT benchmark for the paper experiments."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.synth_gt import DEFAULT_OBJECTS, SynthConfig, generate_benchmark
from contact_cert.viz import save_metrics_bars


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=ROOT / "outputs" / "contact_cert" / "synth_gt",
    )
    ap.add_argument("--objects", nargs="+", default=DEFAULT_OBJECTS)
    ap.add_argument("--n_cameras", type=int, default=18)
    ap.add_argument("--yaw_span_deg", type=float, default=220.0)
    ap.add_argument("--poisson_depth", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = SynthConfig(
        seed=args.seed,
        n_cameras=args.n_cameras,
        yaw_span_deg=args.yaw_span_deg,
        poisson_depth=args.poisson_depth,
    )
    table = generate_benchmark(args.out_dir, objects=args.objects, cfg=cfg)
    save_metrics_bars(table["rows"], args.out_dir / "support_ang_bars.png")
    print(f"[synth] table -> {args.out_dir / 'table.md'}", flush=True)


if __name__ == "__main__":
    main()
