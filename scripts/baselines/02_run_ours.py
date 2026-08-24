#!/usr/bin/env python3
"""Run our COLMAP/Poisson+certificates pipeline on a prepared COLMAP scene."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.cameras import load_colmap_cameras
from contact_cert.certificates import CertificateConfig, compute_face_certificates
from contact_cert.contact_metrics import evaluate_contact_ready
from contact_cert.contact_refine import RefineConfig, build_contact_ready_assets
from contact_cert.io_utils import dump_json, ensure_dir, load_mesh, save_mesh
from contact_cert.viz import save_certificate_figure


def run_mvs_poisson(scene_dir: Path, out_dir: Path, poisson_depth: int = 9) -> Path:
    """Undistort is skipped for already-pinhole datasets; run PatchMatch if possible.

    For scannet synthetic (known poses, no stereo depths), build cloud by
    unprojecting is expensive; instead sample mesh from multi-view depth via
    Open3D TSDF if depth available, else Poisson from COLMAP points3D + image
    backprojection proxy: use sparse points densified by rendering depth from
    a quick estimate — fallback: COLMAP point cloud only + Poisson.
    """
    ensure_dir(out_dir)
    sparse = scene_dir / "sparse" / "0"
    # Prefer existing fused if present
    fused = out_dir / "fused.ply"
    dense_dir = ensure_dir(out_dir / "dense")

    # Try COLMAP image undistortion + PatchMatch (works for eth3d after SfM)
    images = scene_dir / "images"
    try:
        subprocess.check_call(
            [
                "colmap",
                "image_undistorter",
                "--image_path",
                str(images),
                "--input_path",
                str(sparse),
                "--output_path",
                str(dense_dir),
                "--output_type",
                "COLMAP",
            ]
        )
        subprocess.check_call(
            [
                "colmap",
                "patch_match_stereo",
                "--workspace_path",
                str(dense_dir),
                "--workspace_format",
                "COLMAP",
                "--PatchMatchStereo.geom_consistency",
                "true",
                "--PatchMatchStereo.max_image_size",
                "800",
            ]
        )
        subprocess.check_call(
            [
                "colmap",
                "stereo_fusion",
                "--workspace_path",
                str(dense_dir),
                "--workspace_format",
                "COLMAP",
                "--input_type",
                "geometric",
                "--output_path",
                str(fused),
            ]
        )
    except subprocess.CalledProcessError as e:
        print(f"[warn] MVS failed ({e}); falling back to sparse points", flush=True)
        fused_ok = False
    else:
        fused_ok = fused.is_file() and fused.stat().st_size > 200

    if not fused_ok:
        import pycolmap

        recon = pycolmap.Reconstruction(str(sparse))
        pts = np.asarray([p.xyz for p in recon.points3D.values()])
        cols = (
            np.asarray([p.color for p in recon.points3D.values()]) / 255.0
            if len(recon.points3D)
            else np.zeros((0, 3))
        )
        print(f"[fallback] sparse points3D n={len(pts)}", flush=True)
        if len(pts) < 100:
            raise RuntimeError("Too few sparse points for Poisson")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        if len(cols):
            pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
        o3d.io.write_point_cloud(str(fused), pcd)

    # Poisson
    pcd = o3d.io.read_point_cloud(str(fused))
    if len(pcd.points) < 100:
        import pycolmap

        print("[fallback] fused cloud empty/small — using sparse points3D", flush=True)
        recon = pycolmap.Reconstruction(str(sparse))
        pts = np.asarray([p.xyz for p in recon.points3D.values()])
        if len(pts) < 100:
            raise RuntimeError("Too few points for Poisson")
        cols = np.asarray([p.color for p in recon.points3D.values()]) / 255.0
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
        o3d.io.write_point_cloud(str(fused), pcd)
    pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(0.05, 30))
    pcd.orient_normals_consistent_tangent_plane(40)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth, scale=1.1
    )
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.02))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.compute_vertex_normals()
    mesh_path = out_dir / "ours_poisson_mesh.ply"
    save_mesh(mesh_path, mesh)
    o3d.io.write_point_cloud(str(out_dir / "fused.ply"), pcd)
    return mesh_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--poisson_depth", type=int, default=9)
    ap.add_argument("--skip_mvs", action="store_true", help="Reuse existing mesh/cloud")
    args = ap.parse_args()

    out = ensure_dir(args.out_dir)
    scene = args.scene_dir
    sparse = scene / "sparse" / "0"
    mesh_path = out / "ours_poisson_mesh.ply"
    cloud_path = out / "fused.ply"

    if not args.skip_mvs or not mesh_path.is_file():
        mesh_path = run_mvs_poisson(scene, out, args.poisson_depth)
    mesh = load_mesh(mesh_path)
    cameras = load_colmap_cameras(sparse)
    cloud = o3d.io.read_point_cloud(str(cloud_path)) if cloud_path.is_file() else None

    cert = compute_face_certificates(
        mesh, cameras, cloud, CertificateConfig(max_faces=150_000)
    )
    np.savez_compressed(
        out / "certificates.npz",
        score=cert["score"],
        certified=cert["certified"].astype(np.uint8),
    )
    dump_json(out / "certificate_meta.json", cert["meta"])
    save_certificate_figure(mesh, cert["score"], out / "certificate_hist.png")

    assets = build_contact_ready_assets(
        mesh,
        cert["score"],
        out / "assets",
        RefineConfig(),
        certified=cert["certified"],
    )

    # Copy key PLYs to method root for easy compare
    shutil.copy2(mesh_path, out / "mesh.ply")
    shutil.copy2(out / "assets" / "collision_mesh.ply", out / "collision_mesh.ply")
    shutil.copy2(out / "assets" / "certificate_colored.ply", out / "certificate_colored.ply")

    gt_mesh = scene / "gt" / "gt_mesh.ply"
    metrics = {}
    if gt_mesh.is_file():
        metrics = evaluate_contact_ready(
            mesh,
            gt_mesh=load_mesh(gt_mesh),
            pred_cert=cert["certified"],
            up=np.array([0, 0, 1.0]),
        )
        dump_json(out / "metrics_vs_gt.json", metrics)
    dump_json(
        out / "summary.json",
        {
            "method": "ours_contact_cert",
            "scene": scene.name,
            "certified_frac": cert["meta"]["certified_frac"],
            "n_cameras": len(cameras),
            "metrics_vs_gt": metrics if metrics else None,
            "assets": assets["meta"]["outputs"],
        },
    )
    print(f"[ours] done {out}", flush=True)


if __name__ == "__main__":
    main()
