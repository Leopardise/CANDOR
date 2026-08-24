#!/usr/bin/env python3
"""Prepare COLMAP-format scenes by rendering RGB from GT meshes.

Supports:
  - ScanNet: <scannet_root>/<id>/<id>_vh_clean_2.ply
  - Replica: <replica_root>/<room>/mesh.ply

Output: <out_root>/<prefix>_<id>/{images,sparse/0,gt/gt_mesh.ply}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from contact_cert.cameras import make_orbit_cameras
from contact_cert.io_utils import ensure_dir, load_mesh, save_mesh


def _get_writers():
    import importlib.util

    path = ROOT / "scripts/baselines/00_prepare_datasets.py"
    spec = importlib.util.spec_from_file_location("prep_ds", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.write_colmap_txt, mod.txt_to_bin


def load_mesh_robust(mesh_path: Path) -> o3d.geometry.TriangleMesh:
    """Open3D fails on some Replica PLYs (quads); trimesh is reliable."""
    mesh_path = Path(mesh_path)
    try:
        import trimesh

        tm = trimesh.load(str(mesh_path), force="mesh", process=False)
        if not isinstance(tm, trimesh.Trimesh):
            raise TypeError(type(tm))
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(tm.vertices)
        mesh.triangles = o3d.utility.Vector3iVector(tm.faces)
        if tm.visual is not None and hasattr(tm.visual, "vertex_colors") and tm.visual.vertex_colors is not None:
            cols = tm.visual.vertex_colors[:, :3].astype(float) / 255.0
            if len(cols) == len(tm.vertices):
                mesh.vertex_colors = o3d.utility.Vector3dVector(cols)
        mesh.compute_vertex_normals()
        if len(mesh.triangles) > 0:
            return mesh
    except Exception as e:
        print(f"[warn] trimesh load failed ({e}); falling back to open3d", flush=True)
    return load_mesh(mesh_path)


def render_from_mesh(
    mesh_path: Path,
    out_dir: Path,
    scene_name: str,
    n_cameras: int = 24,
    max_triangles: int = 120_000,
    width: int = 640,
    height: int = 480,
    yaw_span_deg: float = 200.0,
    force: bool = False,
) -> None:
    write_colmap_txt, txt_to_bin = _get_writers()

    out_dir = ensure_dir(out_dir)
    img_dir = out_dir / "images"
    sparse_bin = out_dir / "sparse" / "0" / "images.bin"
    gt_mesh = out_dir / "gt" / "gt_mesh.ply"
    if (
        not force
        and img_dir.is_dir()
        and sparse_bin.is_file()
        and gt_mesh.is_file()
    ):
        n_img = len(list(img_dir.glob("*")))
        # reject under-triangulated GT (Replica Open3D partial load)
        try:
            gt = o3d.io.read_triangle_mesh(str(gt_mesh))
            if n_img >= max(8, n_cameras // 2) and len(gt.triangles) >= 5000:
                print(f"[skip] already prepared {out_dir} n_img={n_img} tris={len(gt.triangles)}", flush=True)
                return
            print(f"[reprep] weak GT tris={len(gt.triangles)} for {out_dir}", flush=True)
        except Exception:
            pass

    mesh = load_mesh_robust(mesh_path)
    print(f"[mesh] {mesh_path.name} v={len(mesh.vertices)} t={len(mesh.triangles)}", flush=True)
    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_triangles)
        mesh.compute_vertex_normals()
        print(f"[mesh] decimated -> t={len(mesh.triangles)}", flush=True)

    img_dir = ensure_dir(out_dir / "images")
    gt_dir = ensure_dir(out_dir / "gt")
    save_mesh(gt_dir / "gt_mesh.ply", mesh)

    aabb = mesh.get_axis_aligned_bounding_box()
    center = np.asarray(aabb.get_center())
    extent = float(np.linalg.norm(aabb.get_extent()))
    radius = 1.7 * max(extent, 1e-3)
    cameras = make_orbit_cameras(
        center=center,
        radius=radius,
        up=np.array([0.0, 0.0, 1.0]),
        n=n_cameras,
        yaw_span_deg=yaw_span_deg,
        pitch_deg=12.0,
        width=width,
        height=height,
        seed_name=scene_name,
    )

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    renderer.scene.add_geometry("mesh", mesh, mat)
    renderer.scene.set_background([1, 1, 1, 1])

    names = []
    for i, cam in enumerate(cameras):
        name = f"{i:04d}.png"
        names.append(name)
        eye = cam.center
        forward = cam.R.T @ np.array([0.0, 0.0, 1.0])
        up = -cam.R.T @ np.array([0.0, 1.0, 0.0])
        center_pt = eye + forward
        renderer.setup_camera(cam.K, np.eye(4), width, height)
        renderer.scene.camera.look_at(center_pt, eye, up)
        img = renderer.render_to_image()
        o3d.io.write_image(str(img_dir / name), img)
    del renderer

    n_pts = min(20000, max(len(mesh.triangles), 1000))
    pcd = mesh.sample_points_uniformly(number_of_points=n_pts)
    xyz = np.asarray(pcd.points)
    rgb = (
        (np.asarray(pcd.colors) * 255).astype(np.uint8)
        if pcd.has_colors()
        else np.full((len(xyz), 3), 180, dtype=np.uint8)
    )
    sparse = ensure_dir(out_dir / "sparse" / "0")
    write_colmap_txt(sparse, cameras, names, points_xyz=xyz, points_rgb=rgb)
    try:
        txt_to_bin(sparse)
    except Exception as e:
        print(f"[warn] model_converter failed: {e}", flush=True)

    meta = {
        "scene": scene_name,
        "source_mesh": str(mesh_path),
        "n_images": len(names),
        "yaw_span_deg": yaw_span_deg,
        "has_gt_mesh": True,
        "gt_mesh": str(gt_dir / "gt_mesh.ply"),
        "protocol": "gt_mesh_orbit_renders",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ok] {scene_name} -> {out_dir} n={len(names)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=Path, default=ROOT / "outputs/baselines_compare/datasets")
    ap.add_argument(
        "--scannet_root",
        type=Path,
        default=Path("~/scratch/dataset_negroni/scannet/scans").expanduser(),
    )
    ap.add_argument(
        "--replica_root",
        type=Path,
        default=Path("~/scratch/datasets/replica").expanduser(),
    )
    ap.add_argument("--scannet", action="store_true")
    ap.add_argument("--replica", action="store_true")
    ap.add_argument("--scannet_limit", type=int, default=30)
    ap.add_argument("--n_cams", type=int, default=24)
    ap.add_argument("--ids", nargs="*", default=None)
    args = ap.parse_args()

    if args.scannet:
        scenes = sorted(p for p in args.scannet_root.iterdir() if p.is_dir())
        if args.ids:
            scenes = [args.scannet_root / s for s in args.ids]
        scenes = scenes[: args.scannet_limit]
        for p in scenes:
            mesh = p / f"{p.name}_vh_clean_2.ply"
            if not mesh.is_file():
                mesh = p / f"{p.name}_vh_clean.ply"
            if not mesh.is_file():
                print(f"[skip] no mesh {p.name}", flush=True)
                continue
            render_from_mesh(
                mesh,
                args.out_root / f"scannet_{p.name}",
                f"scannet_{p.name}",
                n_cameras=args.n_cams,
            )

    if args.replica:
        rooms = sorted(p for p in args.replica_root.iterdir() if p.is_dir())
        if args.ids:
            rooms = [args.replica_root / s for s in args.ids]
        for p in rooms:
            mesh = p / "mesh.ply"
            if not mesh.is_file():
                print(f"[skip] no mesh.ply {p.name}", flush=True)
                continue
            render_from_mesh(
                mesh,
                args.out_root / f"replica_{p.name}",
                f"replica_{p.name}",
                n_cameras=args.n_cams,
            )


if __name__ == "__main__":
    main()
