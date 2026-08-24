#!/usr/bin/env python3
"""Build ETH3D GT mesh from depth maps + COLMAP poses (scale-aligned).

Depth is metric; COLMAP is arbitrary scale. Scale s is estimated as
median(z_colmap / d_gt) from COLMAP points3D projected into views with GT depth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pycolmap
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.eth3d_gt import DEFAULT_ETH3D_ROOT, load_eth3d_depth_png
from contact_cert.io_utils import dump_json, ensure_dir, save_mesh

ETH3D_ROOT = DEFAULT_ETH3D_ROOT


def _source_rgb_files(seq: str, max_frames: int) -> list[Path]:
    src = ETH3D_ROOT / seq / "rgb"
    files = sorted(src.glob("*.png"))
    if len(files) > max_frames:
        idx = np.linspace(0, len(files) - 1, max_frames).astype(int)
        files = [files[i] for i in idx]
    return files


def _depth_for_rgb(seq: str, rgb_path: Path) -> Path | None:
    depth = ETH3D_ROOT / seq / "depth" / rgb_path.name
    if depth.is_file():
        return depth
    cand = list((ETH3D_ROOT / seq / "depth").glob(rgb_path.stem + ".*"))
    return cand[0] if cand else None


def _sparse_dirs(scene_dir: Path) -> tuple[Path, Path]:
    sparse = scene_dir / "undistorted" / "sparse" / "0"
    if sparse.is_dir():
        return sparse, scene_dir / "undistorted" / "images"
    sparse = scene_dir / "sparse" / "0"
    return sparse, scene_dir / "images"


def estimate_colmap_to_metric_scale(
    recon: pycolmap.Reconstruction,
    seq: str,
    sources: list[Path],
) -> float:
    """s such that metric_depth * s ≈ COLMAP_camera_z."""
    ratios: list[float] = []
    name_to_idx = {f"{i:04d}.jpg": i for i in range(len(sources))}
    name_to_idx.update({f"{i:04d}.png": i for i in range(len(sources))})

    # Map image name -> depth array (resized lazily)
    depth_cache: dict[str, np.ndarray] = {}

    for im in recon.images.values():
        idx = name_to_idx.get(im.name)
        if idx is None:
            continue
        dpath = _depth_for_rgb(seq, sources[idx])
        if dpath is None:
            continue
        if im.name not in depth_cache:
            depth = load_eth3d_depth_png(dpath)
            cam = recon.cameras[im.camera_id]
            depth_cache[im.name] = np.array(
                Image.fromarray(depth).resize(
                    (int(cam.width), int(cam.height)), resample=Image.NEAREST
                )
            )
        depth_r = depth_cache[im.name]
        h, w = depth_r.shape
        pose = im.cam_from_world()
        R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
        t = np.asarray(pose.translation, dtype=np.float64).reshape(3)

        # pycolmap point2D → point3D
        for p2d in im.points2D:
            if not p2d.has_point3D():
                continue
            u, v = float(p2d.xy[0]), float(p2d.xy[1])
            ui, vi = int(round(u)), int(round(v))
            if ui < 0 or vi < 0 or ui >= w or vi >= h:
                continue
            d = float(depth_r[vi, ui])
            if d < 0.05:
                continue
            X = np.asarray(recon.points3D[p2d.point3D_id].xyz, dtype=np.float64)
            z_c = float((R @ X + t)[2])
            if z_c < 1e-4:
                continue
            ratios.append(z_c / d)
            if len(ratios) > 20000:
                break
        if len(ratios) > 20000:
            break

    if len(ratios) < 50:
        print(f"[eth3d_gt] warn: only {len(ratios)} scale samples; default s=1", flush=True)
        return 1.0
    s = float(np.median(ratios))
    print(f"[eth3d_gt] scale samples={len(ratios)} median s={s:.6f}", flush=True)
    return s


def fuse_gt_mesh(
    scene_dir: Path,
    seq: str,
    max_frames: int = 36,
    stride: int = 1,
    max_points: int = 500_000,
    poisson_depth: int = 8,
) -> o3d.geometry.TriangleMesh:
    sparse, _ = _sparse_dirs(scene_dir)
    recon = pycolmap.Reconstruction(str(sparse))
    sources = _source_rgb_files(seq, max_frames)
    s = estimate_colmap_to_metric_scale(recon, seq, sources)

    name_to_idx = {f"{i:04d}.jpg": i for i in range(len(sources))}
    name_to_idx.update({f"{i:04d}.png": i for i in range(len(sources))})

    clouds: list[np.ndarray] = []
    for im in recon.images.values():
        idx = name_to_idx.get(im.name)
        if idx is None or idx % stride != 0:
            continue
        dpath = _depth_for_rgb(seq, sources[idx])
        if dpath is None:
            continue
        cam = recon.cameras[im.camera_id]
        depth = load_eth3d_depth_png(dpath)
        w, h = int(cam.width), int(cam.height)
        depth_r = np.array(
            Image.fromarray(depth).resize((w, h), resample=Image.NEAREST)
        )
        if hasattr(cam, "calibration_matrix"):
            K = np.asarray(cam.calibration_matrix(), dtype=np.float64)
        else:
            params = np.asarray(cam.params, dtype=np.float64)
            if cam.model.name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            else:
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        ys, xs = np.where(depth_r > 0.05)
        if len(xs) < 50:
            continue
        sel = np.linspace(0, len(xs) - 1, min(12000, len(xs))).astype(int)
        xs, ys = xs[sel], ys[sel]
        z_m = depth_r[ys, xs]
        z = z_m * s  # COLMAP units
        x = (xs - cx) * z / fx
        y = (ys - cy) * z / fy
        Xc = np.stack([x, y, z], axis=1)
        pose = im.cam_from_world()
        R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
        t = np.asarray(pose.translation, dtype=np.float64).reshape(3)
        Xw = (R.T @ (Xc - t).T).T
        clouds.append(Xw)

    if not clouds:
        raise RuntimeError(f"No depth fused for {seq} under {scene_dir}")

    pts = np.concatenate(clouds, axis=0)
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    extent = float(np.linalg.norm(np.ptp(pts, axis=0)))
    pcd = pcd.voxel_down_sample(max(1e-4, extent / 500.0))
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=extent / 50.0, max_nn=30)
    )
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=poisson_depth
    )
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox.scale(1.05, bbox.get_center()))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    return mesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", type=Path, required=True)
    ap.add_argument("--seq", type=str, required=True)
    ap.add_argument("--max_frames", type=int, default=36)
    args = ap.parse_args()
    mesh = fuse_gt_mesh(args.scene_dir, args.seq, args.max_frames)
    gt_dir = ensure_dir(args.scene_dir / "gt")
    out = gt_dir / "gt_mesh.ply"
    save_mesh(out, mesh)
    meta_path = args.scene_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta["has_gt_mesh"] = True
    meta["gt_mesh"] = str(out)
    meta["gt_source"] = "eth3d_depth_fused_colmap_scale_aligned"
    dump_json(meta_path, meta)
    print(f"[ok] {out} tris={len(mesh.triangles)} verts={len(mesh.vertices)}", flush=True)


if __name__ == "__main__":
    main()
