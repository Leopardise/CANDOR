#!/usr/bin/env python3
"""Unconstrained generative fill-in baseline (TripoSR stand-in when HF weights unavailable).

Hallucinates unobserved geometry by mirroring observed points across the object
centroid, then Poisson-reconstructing. Expected: often better Chamfer (fills holes)
but worse contact-band normals on hallucinated faces — killer negative control.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.io_utils import dump_json, ensure_dir, load_mesh, save_mesh


def generative_fillin(observed: o3d.geometry.TriangleMesh, depth: int = 8) -> o3d.geometry.TriangleMesh:
    if len(observed.triangles) == 0:
        raise ValueError("observed mesh has no triangles")
    pts = np.asarray(observed.sample_points_uniformly(number_of_points=40000).points)
    c = pts.mean(axis=0)
    # Mirror across centroid (hallucinate backside) + mild noise
    mirrored = 2 * c - pts
    rng = np.random.default_rng(0)
    noise = rng.normal(0, float(np.linalg.norm(pts.ptp(axis=0)) if hasattr(pts, "ptp") else np.linalg.norm(np.ptp(pts, axis=0))) * 0.01, size=mirrored.shape)
    # NumPy 2: use np.ptp
    extent = float(np.linalg.norm(np.ptp(pts, axis=0)))
    noise = rng.normal(0, extent * 0.008, size=mirrored.shape)
    combined = np.concatenate([pts, mirrored + noise], axis=0)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(combined))
    pcd = pcd.voxel_down_sample(max(1e-4, extent / 300.0))
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=extent / 40.0, max_nn=40)
    )
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    bbox = pcd.get_axis_aligned_bounding_box().scale(1.05, pcd.get_center())
    mesh = mesh.crop(bbox)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    return mesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument(
        "--observed_mesh",
        type=Path,
        default=None,
        help="Defaults to ours_contact_cert mesh for this scene",
    )
    args = ap.parse_args()
    scene = args.scene_dir.name
    out = ensure_dir(args.out_dir)
    obs_path = args.observed_mesh
    if obs_path is None:
        obs_path = (
            ROOT
            / "outputs/baselines_compare/methods/ours_contact_cert"
            / scene
            / "mesh.ply"
        )
    if not obs_path.is_file():
        raise FileNotFoundError(obs_path)
    observed = load_mesh(obs_path)
    mesh = generative_fillin(observed)
    save_mesh(out / "mesh.ply", mesh)
    dump_json(
        out / "summary.json",
        {
            "method": "generative_fillin_mirror_poisson",
            "note": (
                "Local stand-in for TripoSR (HF weights unreachable via campus proxy). "
                "Mirrors observed points across centroid then Poisson — unconstrained fill-in."
            ),
            "observed_mesh": str(obs_path),
            "scene": scene,
            "n_triangles": int(len(mesh.triangles)),
            "mesh": str(out / "mesh.ply"),
        },
    )
    print(f"[fillin] wrote {out/'mesh.ply'} tris={len(mesh.triangles)}", flush=True)


if __name__ == "__main__":
    main()
