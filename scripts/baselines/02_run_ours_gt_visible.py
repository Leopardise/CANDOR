#!/usr/bin/env python3
"""Observation-grounded ours on GT-mesh-rendered scenes (ScanNet / Replica).

Usage:
  python 02_run_ours_gt_visible.py --scene_dir ... --out_dir ...
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contact_cert.cameras import load_colmap_cameras
from contact_cert.certificates import CertificateConfig, compute_face_certificates
from contact_cert.contact_metrics import evaluate_contact_ready
from contact_cert.contact_refine import RefineConfig, build_contact_ready_assets
from contact_cert.io_utils import dump_json, ensure_dir, load_mesh, save_cloud, save_mesh
from contact_cert.synth_gt import raycast_depth, reconstruct_from_visible, visible_surface_cloud
from contact_cert.viz import save_certificate_figure


def run_one(scene_dir: Path, out_dir: Path) -> None:
    scene_dir = Path(scene_dir)
    out = ensure_dir(out_dir)
    gt = load_mesh(scene_dir / "gt/gt_mesh.ply")
    cameras = load_colmap_cameras(scene_dir / "sparse/0")
    name = scene_dir.name
    print(f"[gt-ours] {name} cams={len(cameras)} gt_faces={len(gt.triangles)}", flush=True)

    depth_maps = {}
    ddir = ensure_dir(out / "depth_gt_raycast")
    for cam in cameras:
        d = raycast_depth(gt, cam)
        depth_maps[cam.name] = d
        np.save(ddir / f"{cam.name}.npy", d)

    rng = np.random.default_rng(0)
    cloud = visible_surface_cloud(
        gt, cameras, depth_maps, samples_per_view=3000, noise_std_rel=0.0015, rng=rng
    )
    save_cloud(out / "fused.ply", cloud)
    mesh = reconstruct_from_visible(cloud, depth=9)
    save_mesh(out / "ours_poisson_mesh.ply", mesh)
    save_mesh(out / "mesh.ply", mesh)

    cert = compute_face_certificates(mesh, cameras, cloud, CertificateConfig(max_faces=150_000))
    np.savez_compressed(
        out / "certificates.npz",
        score=cert["score"],
        certified=cert["certified"].astype(np.uint8),
    )
    dump_json(out / "certificate_meta.json", cert["meta"])
    save_certificate_figure(mesh, cert["score"], out / "certificate_hist.png")
    build_contact_ready_assets(
        mesh, cert["score"], out / "assets", RefineConfig(), certified=cert["certified"]
    )
    shutil.copy2(out / "assets/collision_mesh.ply", out / "collision_mesh.ply")
    shutil.copy2(out / "assets/certificate_colored.ply", out / "certificate_colored.ply")

    metrics = evaluate_contact_ready(
        mesh, gt_mesh=gt, pred_cert=cert["certified"], up=np.array([0, 0, 1.0])
    )
    dump_json(out / "metrics_vs_gt.json", metrics)
    dump_json(
        out / "summary.json",
        {
            "method": "ours_contact_cert",
            "scene": name,
            "reconstruction": "visible_only_raycast_samples + Poisson",
            "certified_frac": cert["meta"]["certified_frac"],
            "n_cameras": len(cameras),
            "n_visible_points": len(cloud.points),
            "metrics_vs_gt": metrics,
        },
    )
    print(
        f"[gt-ours] {name} certified={cert['meta']['certified_frac']:.3f} "
        f"chamfer={metrics.get('visual_chamfer')}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()
    run_one(args.scene_dir, args.out_dir)


if __name__ == "__main__":
    main()
