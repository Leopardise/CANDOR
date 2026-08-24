#!/usr/bin/env python3
"""ScanNet GT stress-test: partial views on a real scene mesh.

Uses ScanNet cleaned mesh as GT geometry, synthesizes a partial orbit, and
runs the same observation-grounded reconstruct → certify → contact-eval loop.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.cameras import make_orbit_cameras, cameras_to_dict
from contact_cert.certificates import CertificateConfig, compute_face_certificates, gt_visibility_labels
from contact_cert.contact_metrics import certificate_quality_vs_gt, evaluate_contact_ready
from contact_cert.contact_refine import RefineConfig, build_contact_ready_assets
from contact_cert.io_utils import dump_json, ensure_dir, save_cloud, save_mesh
from contact_cert.scannet_gt import load_scannet_gt_mesh, list_scannet_scenes
from contact_cert.synth_gt import raycast_depth, reconstruct_from_visible, visible_surface_cloud
from contact_cert.viz import save_certificate_figure


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", type=str, default="scene0000_00")
    ap.add_argument("--scannet_root", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "outputs" / "contact_cert" / "scannet")
    ap.add_argument("--max_triangles", type=int, default=120_000)
    ap.add_argument("--n_cameras", type=int, default=16)
    ap.add_argument("--yaw_span_deg", type=float, default=180.0)
    ap.add_argument("--poisson_depth", type=int, default=8)
    args = ap.parse_args()

    if args.scannet_root is None:
        gt = load_scannet_gt_mesh(args.scene, max_triangles=args.max_triangles)
    else:
        gt = load_scannet_gt_mesh(
            args.scene, root=args.scannet_root, max_triangles=args.max_triangles
        )

    out = ensure_dir(args.out_dir / args.scene)
    save_mesh(out / "gt_mesh.ply", gt)
    print(f"[scannet] scenes available hint: {len(list_scannet_scenes())}", flush=True)
    print(f"[scannet] GT faces={len(gt.triangles)}", flush=True)

    aabb = gt.get_axis_aligned_bounding_box()
    center = aabb.get_center()
    radius = 1.6 * float(np.linalg.norm(aabb.get_extent()))
    cameras = make_orbit_cameras(
        center=np.asarray(center),
        radius=radius,
        up=np.array([0.0, 0.0, 1.0]),
        n=args.n_cameras,
        yaw_span_deg=args.yaw_span_deg,
        pitch_deg=10.0,
        seed_name=f"{args.scene}_cam",
    )
    dump_json(out / "cameras.json", cameras_to_dict(cameras))

    depth_maps = {}
    depth_dir = ensure_dir(out / "depth")
    for cam in cameras:
        d = raycast_depth(gt, cam)
        depth_maps[cam.name] = d
        np.save(depth_dir / f"{cam.name}.npy", d)

    rng = np.random.default_rng(0)
    cloud = visible_surface_cloud(gt, cameras, depth_maps, 2500, 0.0015, rng)
    save_cloud(out / "visible_cloud.ply", cloud)
    pred = reconstruct_from_visible(cloud, args.poisson_depth)
    save_mesh(out / "pred_mesh.ply", pred)

    cert = compute_face_certificates(pred, cameras, cloud, CertificateConfig())
    gt_obs = gt_visibility_labels(pred, cameras, depth_maps, min_views=1)
    quality = certificate_quality_vs_gt(cert["score"], gt_obs)
    assets = build_contact_ready_assets(
        pred, cert["score"], out / "assets", RefineConfig(), certified=cert["certified"]
    )
    metrics = evaluate_contact_ready(
        pred, gt_mesh=gt, pred_cert=cert["certified"], up=np.array([0, 0, 1.0])
    )
    save_certificate_figure(pred, cert["score"], out / "certificate_hist.png")
    summary = {
        "scene": args.scene,
        "certificate_quality": quality,
        "metrics": metrics,
        "assets_meta": assets["meta"],
        "certified_frac": cert["meta"]["certified_frac"],
    }
    dump_json(out / "summary.json", summary)
    print(f"[scannet] AP={quality['ap']:.3f} bestF1={quality['best']['f1']:.3f}", flush=True)
    print(f"[scannet] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
