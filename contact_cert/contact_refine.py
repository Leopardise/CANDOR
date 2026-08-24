"""Build contact-ready simulation assets from certified meshes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from .io_utils import (
    colorize_mesh_by_score,
    ensure_dir,
    face_centers_normals,
    save_cloud,
    save_mesh,
    dump_json,
)


@dataclass
class RefineConfig:
    certify_threshold: float = 0.45
    collision_poisson_depth: int = 8
    collision_density_quantile: float = 0.05
    min_certified_faces: int = 200
    convex_fallback: bool = True
    contact_dilate_hops: int = 1


def _faces_to_pointcloud(
    mesh: o3d.geometry.TriangleMesh,
    face_mask: np.ndarray,
    samples_per_face: int = 3,
    max_points: int = 400_000,
) -> o3d.geometry.PointCloud:
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    keep_idx = np.where(face_mask)[0]
    if len(keep_idx) == 0:
        return o3d.geometry.PointCloud()
    # Subsample faces on huge meshes to keep assets manageable.
    if len(keep_idx) * max(samples_per_face, 1) > max_points:
        n_keep = max(max_points // max(samples_per_face + 1, 1), 1)
        rng = np.random.default_rng(0)
        keep_idx = rng.choice(keep_idx, size=min(n_keep, len(keep_idx)), replace=False)
    keep = faces[keep_idx]
    pts = []
    nrms = []
    tri = verts[keep]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    n = np.cross(e1, e2)
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    for _ in range(samples_per_face):
        a = np.random.rand(len(keep), 1)
        b = np.random.rand(len(keep), 1)
        mask = (a + b) > 1.0
        a[mask] = 1.0 - a[mask]
        b[mask] = 1.0 - b[mask]
        c = 1.0 - a - b
        p = a * tri[:, 0] + b * tri[:, 1] + c * tri[:, 2]
        pts.append(p)
        nrms.append(n)
    # Also include face centers.
    pts.append(tri.mean(axis=1))
    nrms.append(n)
    xyz = np.concatenate(pts, axis=0)
    nn = np.concatenate(nrms, axis=0)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.normals = o3d.utility.Vector3dVector(nn)
    if mesh.has_vertex_colors():
        pcd.paint_uniform_color([0.7, 0.7, 0.7])
    return pcd


def _dilate_face_mask(mesh: o3d.geometry.TriangleMesh, mask: np.ndarray, hops: int) -> np.ndarray:
    if hops <= 0:
        return mask
    faces = np.asarray(mesh.triangles)
    n_f = len(faces)
    # Vertex -> faces
    from collections import defaultdict

    v2f: dict[int, list[int]] = defaultdict(list)
    for fi, f in enumerate(faces):
        for v in f:
            v2f[int(v)].append(fi)
    cur = mask.astype(bool).copy()
    for _ in range(hops):
        grow = cur.copy()
        seeds = np.where(cur)[0]
        for fi in seeds:
            for v in faces[fi]:
                for fj in v2f[int(v)]:
                    grow[fj] = True
        cur = grow
    return cur


def poisson_from_cloud(
    cloud: o3d.geometry.PointCloud,
    depth: int,
    trim_q: float,
) -> o3d.geometry.TriangleMesh:
    if len(cloud.points) < 50:
        return o3d.geometry.TriangleMesh()
    if not cloud.has_normals():
        cloud.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
        )
        cloud.orient_normals_consistent_tangent_plane(30)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=depth, scale=1.1, linear_fit=False
    )
    dens = np.asarray(dens)
    if len(dens):
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, trim_q))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    return mesh


def build_contact_ready_assets(
    mesh: o3d.geometry.TriangleMesh,
    face_score: np.ndarray,
    out_dir: Path | str,
    cfg: RefineConfig | None = None,
    certified: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write visual mesh, certified collision mesh, and metadata.

    Policy for sim:
      - visual_mesh: full appearance mesh (may include uncertified regions)
      - collision_mesh: remeshed from certified faces only (honest contacts)
      - do_not_contact_mask: uncertified faces — planner must avoid
    """
    cfg = cfg or RefineConfig()
    out_dir = ensure_dir(out_dir)

    if certified is None:
        certified = face_score >= cfg.certify_threshold
    certified = _dilate_face_mask(mesh, certified, cfg.contact_dilate_hops)

    visual = o3d.geometry.TriangleMesh(mesh)
    visual.compute_vertex_normals()
    save_mesh(out_dir / "visual_mesh.ply", visual)

    cert_vis = colorize_mesh_by_score(mesh, face_score)
    save_mesh(out_dir / "certificate_colored.ply", cert_vis)

    # Certified-only face subset as mesh (may be non-watertight — honest).
    faces = np.asarray(mesh.triangles)
    cert_mesh = o3d.geometry.TriangleMesh(mesh)
    if np.any(certified):
        cert_mesh.triangles = o3d.utility.Vector3iVector(faces[certified])
        cert_mesh.remove_unreferenced_vertices()
        cert_mesh.compute_vertex_normals()
    save_mesh(out_dir / "certified_surface.ply", cert_mesh)

    # Collision asset: Poisson on certified samples, else convex hull fallback.
    collision = o3d.geometry.TriangleMesh()
    method = "empty"
    cert_cloud = _faces_to_pointcloud(mesh, certified)
    save_cloud(out_dir / "certified_cloud.ply", cert_cloud)

    if len(cert_cloud.points) >= cfg.min_certified_faces:
        collision = poisson_from_cloud(
            cert_cloud, cfg.collision_poisson_depth, cfg.collision_density_quantile
        )
        method = "certified_poisson"
        if len(collision.triangles) < 10 and cfg.convex_fallback:
            collision, _ = cert_cloud.compute_convex_hull()
            collision.compute_vertex_normals()
            method = "certified_convex_hull"
    elif cfg.convex_fallback and len(np.asarray(mesh.vertices)) > 0:
        # Last resort: hull of certified vertices only if any, else full (flagged).
        verts = np.asarray(mesh.vertices)
        if np.any(certified):
            v_keep = np.unique(faces[certified].reshape(-1))
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(verts[v_keep]))
        else:
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(verts))
            method = "full_convex_UNSAFE"
        collision, _ = pc.compute_convex_hull()
        collision.compute_vertex_normals()
        if method == "empty":
            method = "certified_convex_hull"

    save_mesh(out_dir / "collision_mesh.ply", collision)

    # Uncertified "do not contact" cloud for viz / planning cost.
    uncert = ~certified
    uncert_cloud = _faces_to_pointcloud(mesh, uncert, samples_per_face=1)
    if len(uncert_cloud.points) > 0:
        save_cloud(out_dir / "do_not_contact_cloud.ply", uncert_cloud)
    else:
        # Honest: nothing uncertified — write empty marker json instead of invalid PLY.
        dump_json(out_dir / "do_not_contact_cloud.empty.json", {"n_points": 0})

    centers, _ = face_centers_normals(mesh)
    meta = {
        "method_collision": method,
        "n_faces": int(len(faces)),
        "n_certified": int(certified.sum()),
        "certified_frac": float(certified.mean()) if len(certified) else 0.0,
        "n_collision_tris": int(len(collision.triangles)),
        "n_visual_tris": int(len(visual.triangles)),
        "cfg": asdict(cfg),
        "outputs": {
            "visual_mesh": str(out_dir / "visual_mesh.ply"),
            "collision_mesh": str(out_dir / "collision_mesh.ply"),
            "certified_surface": str(out_dir / "certified_surface.ply"),
            "certificate_colored": str(out_dir / "certificate_colored.ply"),
            "do_not_contact_cloud": str(out_dir / "do_not_contact_cloud.ply"),
        },
        "thesis": "Real2Sim should not look good — it should contact correctly, and admit what it did not see.",
    }
    dump_json(out_dir / "assets_meta.json", meta)

    # Save mask for eval.
    np.save(out_dir / "certified_mask.npy", certified.astype(bool))
    np.save(out_dir / "face_score.npy", face_score.astype(np.float32))

    return {
        "visual_mesh": visual,
        "collision_mesh": collision,
        "certified_mesh": cert_mesh,
        "certified": certified,
        "meta": meta,
    }
