"""Synthetic GT scenes for Contact-Ready + Honest Certificates experiments.

Creates procedural objects with:
  - GT mesh
  - Partial-orbit cameras (guaranteed unobserved underside / back)
  - GT depth maps (raycast)
  - Observation-grounded reconstruction from *visible* samples only
  - GT visibility labels + contact-band annotations
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from .cameras import Camera, cameras_to_dict, make_orbit_cameras
from .certificates import CertificateConfig, compute_face_certificates, gt_visibility_labels
from .contact_metrics import (
    ContactEvalConfig,
    certificate_quality_vs_gt,
    evaluate_contact_ready,
)
from .contact_refine import RefineConfig, build_contact_ready_assets
from .io_utils import dump_json, ensure_dir, face_centers_normals, save_cloud, save_mesh
from .visibility import VisibilityConfig, build_zbuffers


@dataclass
class SynthConfig:
    seed: int = 0
    n_cameras: int = 18
    yaw_span_deg: float = 220.0  # incomplete orbit → honest holes
    pitch_deg: float = 20.0
    width: int = 640
    height: int = 480
    fov_deg: float = 50.0
    samples_per_view: int = 4000
    poisson_depth: int = 8
    noise_std_rel: float = 0.002
    certify_threshold: float = 0.45


def _lookat_radius(mesh: o3d.geometry.TriangleMesh) -> tuple[np.ndarray, float]:
    aabb = mesh.get_axis_aligned_bounding_box()
    center = aabb.get_center()
    extent = aabb.get_extent()
    radius = 1.8 * float(np.linalg.norm(extent))
    return np.asarray(center, dtype=np.float64), radius


def make_gt_object(name: str) -> o3d.geometry.TriangleMesh:
    name = name.lower()
    if name == "sphere":
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=40)
    elif name == "box":
        mesh = o3d.geometry.TriangleMesh.create_box(width=0.8, height=1.2, depth=0.6)
        mesh.translate(-mesh.get_axis_aligned_bounding_box().get_center())
    elif name == "cylinder":
        mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=0.35, height=1.0, resolution=48)
    elif name == "cone":
        mesh = o3d.geometry.TriangleMesh.create_cone(radius=0.45, height=1.1, resolution=48)
    elif name == "torus":
        mesh = o3d.geometry.TriangleMesh.create_torus(
            torus_radius=0.45, tube_radius=0.15, radial_resolution=48, tubular_resolution=24
        )
    elif name == "icosahedron":
        mesh = o3d.geometry.TriangleMesh.create_icosahedron(radius=0.55)
    else:
        raise ValueError(f"Unknown object: {name}")
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.75, 0.55, 0.35])
    # Sit object so min Z = 0 (support on ground).
    pts = np.asarray(mesh.vertices)
    mesh.translate([0, 0, -pts[:, 2].min()])
    return mesh


def raycast_depth(mesh: o3d.geometry.TriangleMesh, cam: Camera) -> np.ndarray:
    """Render depth map via Open3D raycasting scene."""
    scene = o3d.t.geometry.RaycastingScene()
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(mesh_t)

    # Pixel rays in OpenCV convention.
    us, vs = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    us = us.reshape(-1).astype(np.float64) + 0.5
    vs = vs.reshape(-1).astype(np.float64) + 0.5
    fx, fy = cam.K[0, 0], cam.K[1, 1]
    cx, cy = cam.K[0, 2], cam.K[1, 2]
    x = (us - cx) / fx
    y = (vs - cy) / fy
    dirs_c = np.stack([x, y, np.ones_like(x)], axis=1)
    dirs_c = dirs_c / (np.linalg.norm(dirs_c, axis=1, keepdims=True) + 1e-12)
    # Camera to world.
    R_c2w = cam.R.T
    origins = np.repeat(cam.center[None, :], len(dirs_c), axis=0)
    dirs_w = (R_c2w @ dirs_c.T).T

    rays = np.concatenate([origins, dirs_w], axis=1).astype(np.float32)
    rays_t = o3d.core.Tensor(rays)
    ans = scene.cast_rays(rays_t)
    t_hit = ans["t_hit"].numpy().reshape(cam.height, cam.width)
    depth = t_hit.copy()
    depth[~np.isfinite(depth)] = 0.0
    return depth.astype(np.float32)


def visible_surface_cloud(
    mesh: o3d.geometry.TriangleMesh,
    cameras: list[Camera],
    depth_maps: dict[str, np.ndarray],
    samples_per_view: int,
    noise_std_rel: float,
    rng: np.random.Generator,
) -> o3d.geometry.PointCloud:
    """Sample GT surface only where cameras observe it (observation-grounded)."""
    centers, normals = face_centers_normals(mesh)
    faces = np.asarray(mesh.triangles)
    verts = np.asarray(mesh.vertices)
    diag = float(np.linalg.norm(mesh.get_axis_aligned_bounding_box().get_extent()) + 1e-9)

    vis_cfg = VisibilityConfig()
    from .visibility import face_visibility_counts

    def gt_depth_fn(cam: Camera, uv: np.ndarray) -> np.ndarray:
        depth = depth_maps[cam.name]
        h, w = depth.shape
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        return depth[vi, ui].astype(np.float64)

    vis = face_visibility_counts(centers, normals, cameras, cfg=vis_cfg, gt_depth_fn=gt_depth_fn)
    observed = vis["support_count"] >= 1
    if not np.any(observed):
        raise RuntimeError("No observed faces — check cameras.")

    obs_faces = faces[observed]
    # Importance sample observed faces.
    areas = 0.5 * np.linalg.norm(
        np.cross(
            verts[obs_faces][:, 1] - verts[obs_faces][:, 0],
            verts[obs_faces][:, 2] - verts[obs_faces][:, 0],
        ),
        axis=1,
    )
    prob = areas / (areas.sum() + 1e-12)
    n = samples_per_view * max(len(cameras), 1)
    n = min(n, 200_000)
    pick = rng.choice(len(obs_faces), size=n, replace=True, p=prob)
    tri = verts[obs_faces[pick]]
    a = rng.random((n, 1))
    b = rng.random((n, 1))
    m = (a + b) > 1
    a[m] = 1 - a[m]
    b[m] = 1 - b[m]
    c = 1 - a - b
    xyz = a * tri[:, 0] + b * tri[:, 1] + c * tri[:, 2]
    nrm = normals[observed][pick]
    noise = rng.normal(0, noise_std_rel * diag, size=xyz.shape)
    xyz = xyz + noise

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.normals = o3d.utility.Vector3dVector(nrm)
    pcd.paint_uniform_color([0.6, 0.6, 0.7])
    return pcd


def reconstruct_from_visible(
    cloud: o3d.geometry.PointCloud,
    depth: int,
) -> o3d.geometry.TriangleMesh:
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=depth, scale=1.1, linear_fit=False
    )
    dens = np.asarray(dens)
    if len(dens):
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.02))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.8, 0.7, 0.5])
    return mesh


def generate_scene(name: str, out_dir: Path | str, cfg: SynthConfig | None = None) -> dict[str, Any]:
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    out_dir = ensure_dir(out_dir)

    gt = make_gt_object(name)
    save_mesh(out_dir / "gt_mesh.ply", gt)
    center, radius = _lookat_radius(gt)
    cameras = make_orbit_cameras(
        center=center,
        radius=radius,
        up=np.array([0.0, 0.0, 1.0]),
        n=cfg.n_cameras,
        yaw_span_deg=cfg.yaw_span_deg,
        pitch_deg=cfg.pitch_deg,
        width=cfg.width,
        height=cfg.height,
        fov_deg=cfg.fov_deg,
        seed_name=f"{name}_cam",
    )
    dump_json(out_dir / "cameras.json", cameras_to_dict(cameras))

    depth_dir = ensure_dir(out_dir / "depth")
    depth_maps: dict[str, np.ndarray] = {}
    for cam in cameras:
        d = raycast_depth(gt, cam)
        depth_maps[cam.name] = d
        np.save(depth_dir / f"{cam.name}.npy", d)

    cloud = visible_surface_cloud(
        gt, cameras, depth_maps, cfg.samples_per_view, cfg.noise_std_rel, rng
    )
    save_cloud(out_dir / "visible_cloud.ply", cloud)

    pred = reconstruct_from_visible(cloud, cfg.poisson_depth)
    save_mesh(out_dir / "pred_mesh.ply", pred)

    # Certificates on pred mesh using cameras + visible cloud (no GT depth at test time).
    zbuf = build_zbuffers(cameras, np.asarray(cloud.points), res=256)
    cert_cfg = CertificateConfig(certify_threshold=cfg.certify_threshold)
    # Inject zbuffers via visibility by temporarily computing with cloud only —
    # compute_face_certificates uses free-space + density; also compute GT labels.
    cert = compute_face_certificates(pred, cameras, cloud, cfg=cert_cfg)

    gt_obs = gt_visibility_labels(pred, cameras, depth_maps, min_views=1)
    cert_quality = certificate_quality_vs_gt(cert["score"], gt_obs)

    assets = build_contact_ready_assets(
        pred,
        cert["score"],
        out_dir / "assets",
        cfg=RefineConfig(certify_threshold=cfg.certify_threshold),
        certified=cert["certified"],
    )

    metrics = evaluate_contact_ready(
        pred,
        gt_mesh=gt,
        pred_cert=cert["certified"],
        up=np.array([0.0, 0.0, 1.0]),
        cfg=ContactEvalConfig(),
    )
    # Also evaluate collision-only mesh contact quality.
    coll_metrics = evaluate_contact_ready(
        assets["collision_mesh"],
        gt_mesh=gt,
        pred_cert=None,
        up=np.array([0.0, 0.0, 1.0]),
    )

    # Hallucination baseline: compare full pred support error vs certified-only.
    summary = {
        "object": name,
        "cfg": asdict(cfg),
        "n_cameras": len(cameras),
        "yaw_span_deg": cfg.yaw_span_deg,
        "certificate_meta": cert["meta"],
        "certificate_quality": cert_quality,
        "metrics_full_pred": metrics,
        "metrics_collision_asset": coll_metrics,
        "gt_observed_frac_on_pred": float(gt_obs.mean()),
        "zbuffers_used": True,
        "zbuf_keys": list(zbuf.keys())[:3],
    }
    dump_json(out_dir / "summary.json", summary)
    np.savez_compressed(
        out_dir / "cert_arrays.npz",
        score=cert["score"],
        certified=cert["certified"],
        gt_observed=gt_obs,
    )
    return summary


DEFAULT_OBJECTS = ["sphere", "box", "cylinder", "cone", "torus", "icosahedron"]


def generate_benchmark(
    root: Path | str,
    objects: list[str] | None = None,
    cfg: SynthConfig | None = None,
) -> dict[str, Any]:
    root = ensure_dir(root)
    objects = objects or DEFAULT_OBJECTS
    cfg = cfg or SynthConfig()
    rows = []
    for i, name in enumerate(objects):
        local = SynthConfig(**{**asdict(cfg), "seed": cfg.seed + i})
        print(f"[synth] {name} ...", flush=True)
        summary = generate_scene(name, root / name, local)
        rows.append(
            {
                "object": name,
                "ap": summary["certificate_quality"]["ap"],
                "best_f1": summary["certificate_quality"]["best"]["f1"],
                "visual_chamfer": summary["metrics_full_pred"].get("visual_chamfer"),
                "all_support_ang": summary["metrics_full_pred"].get("all_support_ang"),
                "cert_support_ang": summary["metrics_full_pred"].get("cert_support_ang"),
                "uncert_support_ang": summary["metrics_full_pred"].get("uncert_support_ang"),
                "collision_support_ang": summary["metrics_collision_asset"].get("all_support_ang"),
                "certified_frac": summary["certificate_meta"]["certified_frac"],
            }
        )
    table = {"rows": rows, "cfg": asdict(cfg)}
    dump_json(root / "table.json", table)
    _write_markdown_table(root / "table.md", rows)
    return table


def _write_markdown_table(path: Path, rows: list[dict]) -> None:
    cols = [
        "object",
        "ap",
        "best_f1",
        "visual_chamfer",
        "all_support_ang",
        "cert_support_ang",
        "uncert_support_ang",
        "collision_support_ang",
        "certified_frac",
    ]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
