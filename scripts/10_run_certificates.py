#!/usr/bin/env python3
"""Compute honest observation certificates on a reconstructed mesh."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.cameras import load_colmap_cameras
from contact_cert.certificates import CertificateConfig, compute_face_certificates
from contact_cert.io_utils import dump_json, ensure_dir, load_cloud, load_mesh, save_npz
from contact_cert.viz import save_certificate_figure, save_contact_band_mesh


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--sparse", type=Path, required=True, help="COLMAP sparse model dir")
    ap.add_argument("--cloud", type=Path, default=None, help="MVS fused.ply")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--max_faces", type=int, default=200_000)
    ap.add_argument("--up", type=float, nargs=3, default=[0, 0, 1])
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    print(f"[cert] loading mesh {args.mesh}", flush=True)
    mesh = load_mesh(args.mesh)
    print(f"  faces={len(mesh.triangles)} verts={len(mesh.vertices)}", flush=True)
    print(f"[cert] loading COLMAP cameras {args.sparse}", flush=True)
    cameras = load_colmap_cameras(args.sparse)
    print(f"  cameras={len(cameras)}", flush=True)
    cloud = load_cloud(args.cloud) if args.cloud else None
    if cloud is not None:
        print(f"  cloud points={len(cloud.points)}", flush=True)

    cfg = CertificateConfig(certify_threshold=args.threshold, max_faces=args.max_faces)
    cert = compute_face_certificates(mesh, cameras, cloud, cfg=cfg)
    print(
        f"[cert] certified_frac={cert['meta']['certified_frac']:.3f} "
        f"thr={args.threshold} stride={cert['meta']['stride']}",
        flush=True,
    )

    save_npz(
        out / "certificates.npz",
        score=cert["score"],
        certified=cert["certified"].astype(np.uint8),
        support=cert["components"]["support"],
        density=cert["components"]["density"],
        normal_agree=cert["components"]["normal_agree"],
        freespace_penalty=cert["components"]["freespace_penalty"],
        support_count=cert["components"]["support_count"],
    )
    dump_json(out / "certificate_meta.json", cert["meta"])
    save_certificate_figure(mesh, cert["score"], out / "certificate_hist.png")
    save_contact_band_mesh(mesh, out / "contact_bands.ply", up=np.asarray(args.up, dtype=float))
    print(f"[cert] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
