#!/usr/bin/env python3
"""Poisson surface reconstruction + cleanup from COLMAP fused.ply."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--depth", type=int, default=10, help="Poisson octree depth")
    ap.add_argument("--trim_quantile", type=float, default=0.01)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[4/5] Loading point cloud {args.cloud}")
    pcd = o3d.io.read_point_cloud(str(args.cloud))
    print(f"  points: {len(pcd.points)}")
    if len(pcd.points) < 1000:
        raise SystemExit("Too few points — SfM/MVS likely failed.")

    # Statistical outlier removal
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    print(f"  after SOR: {len(pcd.points)}")

    # Keep largest cluster (object vs background)
    labels = np.array(pcd.cluster_dbscan(eps=0.05, min_points=30, print_progress=True))
    if labels.max() >= 0:
        counts = np.bincount(labels[labels >= 0])
        keep = labels == int(np.argmax(counts))
        pcd = pcd.select_by_index(np.where(keep)[0])
        print(f"  after largest-cluster: {len(pcd.points)}")

    # Estimate normals for Poisson
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(50)

    print(f"[4/5] Poisson reconstruction depth={args.depth}")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=args.depth, width=0, scale=1.1, linear_fit=False
    )
    densities = np.asarray(densities)
    thr = np.quantile(densities, args.trim_quantile)
    mesh.remove_vertices_by_mask(densities < thr)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    # Optional: transfer vertex colors from cloud
    if pcd.has_colors():
        pcd_tree = o3d.geometry.KDTreeFlann(pcd)
        colors = []
        for v in np.asarray(mesh.vertices):
            _, idx, _ = pcd_tree.search_knn_vector_3d(v, 1)
            colors.append(np.asarray(pcd.colors)[idx[0]])
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors))

    ply = args.out_dir / "object_mesh.ply"
    obj = args.out_dir / "object_mesh.obj"
    o3d.io.write_triangle_mesh(str(ply), mesh, write_vertex_colors=True)
    o3d.io.write_triangle_mesh(str(obj), mesh, write_vertex_colors=True)
    print(f"  triangles: {len(mesh.triangles)}")
    print(f"  wrote {ply} and {obj}")


if __name__ == "__main__":
    main()
