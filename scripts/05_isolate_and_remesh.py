#!/usr/bin/env python3
"""Isolate Buddha from COLMAP fused cloud and remesh (same COLMAP+MVS+Poisson route).

v2: asymmetric height bounds from sparse points so the head/base are not clipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import pycolmap


def camera_centers(recon: pycolmap.Reconstruction) -> np.ndarray:
    centers = []
    for im in recon.images.values():
        pose = im.cam_from_world()
        R = pose.rotation.matrix()
        t = pose.translation
        centers.append(-R.T @ t)
    return np.asarray(centers, dtype=np.float64)


def sparse_xyz(recon: pycolmap.Reconstruction) -> np.ndarray:
    return np.asarray([p.xyz for p in recon.points3D.values()], dtype=np.float64)


def color_keep_buddhaish(pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
    """Soft prior: drop bright white blinds; keep earthy tones (mild)."""
    if not pcd.has_colors():
        return pcd
    c = np.asarray(pcd.colors)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    mx = c.max(axis=1)
    mn = c.min(axis=1)
    sat = np.where(mx > 1e-6, (mx - mn) / mx, 0.0)
    # only drop very bright near-white (blinds / overexposed walls)
    whiteish = (mx > 0.82) & (sat < 0.12)
    keep = ~whiteish
    print(f"  color prior kept {keep.sum()}/{len(keep)} ({100 * keep.mean():.1f}%)", flush=True)
    return pcd.select_by_index(np.where(keep)[0])


def orient_up_for_object(mesh: o3d.geometry.TriangleMesh, up: np.ndarray) -> np.ndarray:
    """Flip orbit-up so the narrower tip (statue head) is +up, not the wide base."""
    up = np.asarray(up, dtype=float)
    up = up / (np.linalg.norm(up) + 1e-12)
    pts = np.asarray(mesh.vertices)
    if len(pts) == 0:
        return up
    center = pts.mean(axis=0)
    h = (pts - center) @ up

    def mean_radius(mask: np.ndarray) -> float:
        S = pts[mask]
        if len(S) < 20:
            return 0.0
        c = S.mean(axis=0)
        return float(np.linalg.norm(S - c, axis=1).mean())

    r_hi = mean_radius(h > np.percentile(h, 92))
    r_lo = mean_radius(h < np.percentile(h, 8))
    # Wide end is usually the base; put the narrow tip (head) at +up.
    if r_hi > r_lo * 1.15:
        up = -up
    return up


def render_previews(
    mesh: o3d.geometry.TriangleMesh,
    out_dir: Path,
    up: np.ndarray,
    prefix: str = "view_",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh.compute_vertex_normals()
    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = float(np.linalg.norm(bbox.get_extent()))
    radius = max(extent * 1.35, 0.3)

    up = orient_up_for_object(mesh, up)
    fwd0 = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(fwd0, up)) > 0.9:
        fwd0 = np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd0, up)
    right /= np.linalg.norm(right) + 1e-12
    forward = np.cross(up, right)
    forward /= np.linalg.norm(forward) + 1e-12

    views = {
        "front": center - forward * radius + up * (0.08 * radius),
        "right": center + right * radius + up * (0.08 * radius),
        "back": center + forward * radius + up * (0.08 * radius),
        "top": center + up * radius * 1.05 + forward * (0.02 * radius),
    }

    renderer = o3d.visualization.rendering.OffscreenRenderer(1280, 960)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    renderer.scene.set_background([0.95, 0.95, 0.96, 1])
    renderer.scene.add_geometry("mesh", mesh, mat)
    renderer.scene.scene.set_sun_light([-0.35, -0.75, -0.35], [1, 1, 1], 100000)
    renderer.scene.scene.enable_sun_light(True)

    for name, eye in views.items():
        renderer.setup_camera(48.0, center, eye, up)
        img = renderer.render_to_image()
        path = out_dir / f"{prefix}{name}.png"
        o3d.io.write_image(str(path), img)
        print(f"  wrote {path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fused", type=Path, required=True)
    ap.add_argument("--sparse", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--rho_pad", type=float, default=1.15, help="Multiply sparse rho p95")
    ap.add_argument("--h_pad", type=float, default=1.25, help="Pad sparse height percentiles")
    ap.add_argument("--poisson_depth", type=int, default=11)
    ap.add_argument("--trim_quantile", type=float, default=0.02)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.renders.mkdir(parents=True, exist_ok=True)
    viz = args.out_dir.parent / "viz"
    viz.mkdir(parents=True, exist_ok=True)

    print("[isolate] Loading sparse model…", flush=True)
    recon = pycolmap.Reconstruction(str(args.sparse))
    cams = camera_centers(recon)
    cam_mean = cams.mean(axis=0)
    cam_rad = float(np.median(np.linalg.norm(cams - cam_mean, axis=1)))
    _, _, vh = np.linalg.svd(cams - cam_mean, full_matrices=False)
    up = vh[-1]
    if up[1] < 0:
        up = -up
    print(f"  cam_mean={cam_mean}, cam_rad={cam_rad:.3f}, up={up}", flush=True)

    sp = sparse_xyz(recon)
    h_sp = (sp - cam_mean) @ up
    rho_sp = np.linalg.norm((sp - cam_mean) - np.outer(h_sp, up), axis=1)
    # near-orbit sparse points ≈ object + nearby clutter
    near = rho_sp < np.percentile(rho_sp, 55)
    if near.sum() < 100:
        near = rho_sp < np.percentile(rho_sp, 70)
    h_near = h_sp[near]
    rho_near = rho_sp[near]

    # Object center: shift along up to median of near sparse points (not camera ring mean)
    obj = cam_mean + float(np.median(h_near)) * up
    h_obj = (sp - obj) @ up
    rho_obj = np.linalg.norm((sp - obj) - np.outer(h_obj, up), axis=1)
    near2 = rho_obj < np.percentile(rho_obj, 55)
    h_lo = float(np.percentile(h_obj[near2], 2))
    h_hi = float(np.percentile(h_obj[near2], 98))
    # pad so head/base survive densification noise
    h_span = max(h_hi - h_lo, 0.5)
    h_lo -= args.h_pad * 0.15 * h_span
    h_hi += args.h_pad * 0.25 * h_span  # extra headroom (head was clipped before)
    rho_thr = float(np.percentile(rho_obj[near2], 92)) * args.rho_pad

    print(
        f"  asymmetric cylinder: rho<{rho_thr:.3f}, h in [{h_lo:.3f}, {h_hi:.3f}] "
        f"(obj={obj})",
        flush=True,
    )

    print("[isolate] Loading fused cloud…", flush=True)
    pcd = o3d.io.read_point_cloud(str(args.fused))
    pts = np.asarray(pcd.points)
    print(f"  input points={len(pts)}", flush=True)

    rel = pts - obj
    h = rel @ up
    rho = np.linalg.norm(rel - np.outer(h, up), axis=1)
    keep = (rho < rho_thr) & (h > h_lo) & (h < h_hi)
    print(f"  cylinder kept {keep.sum()} ({100 * keep.mean():.1f}%)", flush=True)
    pcd = pcd.select_by_index(np.where(keep)[0])

    pcd = color_keep_buddhaish(pcd)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=24, std_ratio=1.6)
    print(f"  after SOR: {len(pcd.points)}", flush=True)
    pcd, _ = pcd.remove_radius_outlier(nb_points=12, radius=0.035 * cam_rad)
    print(f"  after radius outlier: {len(pcd.points)}", flush=True)

    voxel = max(0.01, 0.014 * cam_rad)
    pcd_ds = pcd.voxel_down_sample(voxel)
    print(f"  voxel={voxel:.4f} downsampled={len(pcd_ds.points)}", flush=True)
    eps = max(2.2 * voxel, 0.028 * cam_rad)
    labels = np.array(pcd_ds.cluster_dbscan(eps=eps, min_points=20, print_progress=False))
    if labels.max() >= 0:
        counts = np.bincount(labels[labels >= 0])
        core = pcd_ds.select_by_index(np.where(labels == int(np.argmax(counts)))[0])
        dists = np.asarray(pcd.compute_point_cloud_distance(core))
        pcd = pcd.select_by_index(np.where(dists < 3.5 * voxel)[0])
        print(f"  after largest cluster: {len(pcd.points)}", flush=True)

    if len(pcd.points) < 5000:
        raise SystemExit("Isolated cloud too small")

    isolated_ply = args.out_dir / "fused_buddha_isolated.ply"
    o3d.io.write_point_cloud(str(isolated_ply), pcd)
    print(f"  wrote {isolated_ply}", flush=True)

    print(f"[remesh] Poisson depth={args.poisson_depth}", flush=True)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05 * cam_rad, max_nn=40)
    )
    pcd.orient_normals_consistent_tangent_plane(80)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=args.poisson_depth, width=0, scale=1.05, linear_fit=False
    )
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, args.trim_quantile))

    tri_clusters, cluster_n, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n = np.asarray(cluster_n)
    mesh.remove_triangles_by_mask(tri_clusters != int(np.argmax(cluster_n)))
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()

    if pcd.has_colors():
        tree = o3d.geometry.KDTreeFlann(pcd)
        cols = []
        for v in np.asarray(mesh.vertices):
            _, idx, _ = tree.search_knn_vector_3d(v, 1)
            cols.append(np.asarray(pcd.colors)[idx[0]])
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.asarray(cols))

    for name in ("object_mesh.ply", "object_mesh_isolated.ply"):
        o3d.io.write_triangle_mesh(str(args.out_dir / name), mesh, write_vertex_colors=True)
    o3d.io.write_triangle_mesh(str(args.out_dir / "object_mesh.obj"), mesh, write_vertex_colors=True)
    print(f"  triangles={len(mesh.triangles)} verts={len(mesh.vertices)}", flush=True)

    print("[renders]…", flush=True)
    render_previews(mesh, args.renders, up, prefix="view_")
    render_previews(mesh, viz, up, prefix="mesh_isolated_")
    for name in ("front", "right", "back", "top"):
        src = viz / f"view_{name}.png"
        dst = viz / f"mesh_isolated_{name}.png"
        if src.exists():
            src.replace(dst)

    # log bounds for PDF/docs
    log = args.out_dir / "isolate_bounds.txt"
    log.write_text(
        f"obj={obj}\nup={up}\nrho_thr={rho_thr}\nh_lo={h_lo}\nh_hi={h_hi}\n"
        f"points={len(pcd.points)}\ntris={len(mesh.triangles)}\n"
        f"note=asymmetric sparse-derived cylinder; extra headroom to avoid head clip\n"
    )
    print("=== ISOLATE+REMESH DONE (head-safe v2) ===", flush=True)


if __name__ == "__main__":
    main()
