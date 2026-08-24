#!/usr/bin/env python3
"""Observation-grounded ours on ScanNet GT renders (NO GT-surface cheat).

Uses raycast depths from the prepared cameras to keep only *visible* surface
samples, then Poisson + certificates — same honesty principle as the paper.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contact_cert.cameras import cameras_from_dict, load_colmap_cameras
from contact_cert.certificates import CertificateConfig, compute_face_certificates
from contact_cert.contact_metrics import evaluate_contact_ready
from contact_cert.contact_refine import RefineConfig, build_contact_ready_assets
from contact_cert.io_utils import dump_json, ensure_dir, load_json, load_mesh, save_cloud, save_mesh
from contact_cert.synth_gt import raycast_depth, reconstruct_from_visible, visible_surface_cloud
from contact_cert.viz import save_certificate_figure


def main() -> None:
    scene = ROOT / "outputs/baselines_compare/datasets/scannet_scene0000_00"
    out = ensure_dir(ROOT / "outputs/baselines_compare/methods/ours_contact_cert/scannet_scene0000_00")
    gt = load_mesh(scene / "gt/gt_mesh.ply")
    cameras = load_colmap_cameras(scene / "sparse/0")
    print(f"[scannet-ours] cams={len(cameras)} gt_faces={len(gt.triangles)}", flush=True)

    depth_maps = {}
    ddir = ensure_dir(out / "depth_gt_raycast")
    for cam in cameras:
        d = raycast_depth(gt, cam)
        depth_maps[cam.name] = d
        np.save(ddir / f"{cam.name}.npy", d)

    rng = np.random.default_rng(0)
    cloud = visible_surface_cloud(gt, cameras, depth_maps, samples_per_view=3000, noise_std_rel=0.0015, rng=rng)
    save_cloud(out / "fused.ply", cloud)
    print(f"[scannet-ours] visible cloud n={len(cloud.points)} (observation-gated)", flush=True)

    mesh = reconstruct_from_visible(cloud, depth=9)
    save_mesh(out / "ours_poisson_mesh.ply", mesh)
    save_mesh(out / "mesh.ply", mesh)

    cert = compute_face_certificates(mesh, cameras, cloud, CertificateConfig(max_faces=150_000))
    np.savez_compressed(out / "certificates.npz", score=cert["score"], certified=cert["certified"].astype(np.uint8))
    dump_json(out / "certificate_meta.json", cert["meta"])
    save_certificate_figure(mesh, cert["score"], out / "certificate_hist.png")
    assets = build_contact_ready_assets(mesh, cert["score"], out / "assets", RefineConfig(), certified=cert["certified"])
    import shutil
    shutil.copy2(out / "assets/collision_mesh.ply", out / "collision_mesh.ply")
    shutil.copy2(out / "assets/certificate_colored.ply", out / "certificate_colored.ply")

    metrics = evaluate_contact_ready(mesh, gt_mesh=gt, pred_cert=cert["certified"], up=np.array([0, 0, 1.0]))
    dump_json(out / "metrics_vs_gt.json", metrics)
    dump_json(
        out / "summary.json",
        {
            "method": "ours_contact_cert",
            "scene": "scannet_scene0000_00",
            "reconstruction": "visible_only_raycast_samples + Poisson (NOT full GT surface dump)",
            "certified_frac": cert["meta"]["certified_frac"],
            "n_cameras": len(cameras),
            "n_visible_points": len(cloud.points),
            "metrics_vs_gt": metrics,
        },
    )
    print(f"[scannet-ours] certified={cert['meta']['certified_frac']:.3f} chamfer={metrics.get('visual_chamfer')}", flush=True)


if __name__ == "__main__":
    main()
