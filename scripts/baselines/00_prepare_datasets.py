#!/usr/bin/env python3
"""Prepare COLMAP-format scenes for baseline comparison.

Scenes:
  - scannet_scene0000_00: render RGB from GT mesh with known poses (fair multi-view)
  - eth3d_<seq>: subsample real RGB and run COLMAP SfM (external)

Outputs under outputs/baselines_compare/datasets/<scene>/
  images/
  sparse/0/{cameras.bin,images.bin,points3D.bin}  (or .txt)
  gt/gt_mesh.ply (when available)
  meta.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.cameras import Camera, make_orbit_cameras
from contact_cert.io_utils import ensure_dir, load_mesh, save_mesh
from contact_cert.scannet_gt import load_scannet_gt_mesh

ETH3D_ROOT = Path("~/scratch/dataset_negroni/eth_3d/test").expanduser()


def write_colmap_txt(
    out_sparse: Path,
    cameras: list[Camera],
    image_names: list[str],
    points_xyz: np.ndarray | None = None,
    points_rgb: np.ndarray | None = None,
) -> None:
    """Write COLMAP text model (PINHOLE) + optional sparse points."""
    ensure_dir(out_sparse)
    c0 = cameras[0]
    fx, fy, cx, cy = c0.K[0, 0], c0.K[1, 1], c0.K[0, 2], c0.K[1, 2]
    lines = [
        "# Camera list with one line of data per camera:",
        "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"1 PINHOLE {c0.width} {c0.height} {fx} {fy} {cx} {cy}",
    ]
    (out_sparse / "cameras.txt").write_text("\n".join(lines) + "\n")

    img_lines = [
        "# Image list with two lines of data per image:",
        "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "# POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for i, (cam, name) in enumerate(zip(cameras, image_names), start=1):
        R = cam.R
        tr = np.trace(R)
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        else:
            if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
                qw = (R[2, 1] - R[1, 2]) / s
                qx = 0.25 * s
                qy = (R[0, 1] + R[1, 0]) / s
                qz = (R[0, 2] + R[2, 0]) / s
            elif R[1, 1] > R[2, 2]:
                s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
                qw = (R[0, 2] - R[2, 0]) / s
                qx = (R[0, 1] + R[1, 0]) / s
                qy = 0.25 * s
                qz = (R[1, 2] + R[2, 1]) / s
            else:
                s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
                qw = (R[1, 0] - R[0, 1]) / s
                qx = (R[0, 2] + R[2, 0]) / s
                qy = (R[1, 2] + R[2, 1]) / s
                qz = 0.25 * s
        t = cam.t
        img_lines.append(
            f"{i} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 {name}"
        )
        img_lines.append("")
    (out_sparse / "images.txt").write_text("\n".join(img_lines) + "\n")

    p_lines = [
        "# 3D point list with one line of data per point:",
        "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ]
    if points_xyz is not None and len(points_xyz):
        if points_rgb is None:
            points_rgb = np.full((len(points_xyz), 3), 128, dtype=np.uint8)
        for pid, (xyz, rgb) in enumerate(zip(points_xyz, points_rgb), start=1):
            p_lines.append(
                f"{pid} {xyz[0]} {xyz[1]} {xyz[2]} {int(rgb[0])} {int(rgb[1])} {int(rgb[2])} 1.0"
            )
    (out_sparse / "points3D.txt").write_text("\n".join(p_lines) + "\n")


def txt_to_bin(sparse_txt: Path) -> None:
    """Convert text model to binary via COLMAP (preferred by 3DGS/2DGS)."""
    cmd = [
        "colmap",
        "model_converter",
        "--input_path",
        str(sparse_txt),
        "--output_path",
        str(sparse_txt),
        "--output_type",
        "BIN",
    ]
    subprocess.check_call(cmd)


def render_scannet_scene(
    out_dir: Path,
    max_triangles: int = 80000,
    n_cameras: int = 24,
    yaw_span_deg: float = 200.0,
    width: int = 640,
    height: int = 480,
) -> None:
    out_dir = ensure_dir(out_dir)
    img_dir = ensure_dir(out_dir / "images")
    gt_dir = ensure_dir(out_dir / "gt")

    mesh = load_scannet_gt_mesh("scene0000_00", max_triangles=max_triangles)
    save_mesh(gt_dir / "gt_mesh.ply", mesh)

    aabb = mesh.get_axis_aligned_bounding_box()
    center = np.asarray(aabb.get_center())
    radius = 1.7 * float(np.linalg.norm(aabb.get_extent()))
    cameras = make_orbit_cameras(
        center=center,
        radius=radius,
        up=np.array([0.0, 0.0, 1.0]),
        n=n_cameras,
        yaw_span_deg=yaw_span_deg,
        pitch_deg=12.0,
        width=width,
        height=height,
        seed_name="scannet",
    )

    # Open3D offscreen renderer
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
        up = -cam.R.T @ np.array([0.0, 1.0, 0.0])  # OpenCV y-down -> world up
        center_pt = eye + forward
        renderer.setup_camera(cam.K, np.eye(4), width, height)
        # Use look_at API
        renderer.scene.camera.look_at(center_pt, eye, up)
        img = renderer.render_to_image()
        o3d.io.write_image(str(img_dir / name), img)
    del renderer

    # Seed sparse points from GT mesh (needed by 3DGS/2DGS/SuGaR init).
    n_pts = min(20000, max(len(mesh.triangles), 1000))
    pcd = mesh.sample_points_uniformly(number_of_points=n_pts)
    xyz = np.asarray(pcd.points)
    if pcd.has_colors():
        rgb = (np.asarray(pcd.colors) * 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)

    sparse = ensure_dir(out_dir / "sparse" / "0")
    write_colmap_txt(sparse, cameras, names, points_xyz=xyz, points_rgb=rgb)
    try:
        txt_to_bin(sparse)
    except Exception as e:
        print(f"[warn] model_converter failed: {e}", flush=True)

    meta = {
        "scene": "scannet_scene0000_00",
        "source": "scannet_gt_mesh_renders",
        "n_images": len(names),
        "yaw_span_deg": yaw_span_deg,
        "has_gt_mesh": True,
        "gt_mesh": str(gt_dir / "gt_mesh.ply"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ok] wrote {out_dir}", flush=True)


def prepare_eth3d_images(seq: str, out_dir: Path, max_frames: int = 40) -> None:
    """Copy subsampled RGB; COLMAP run is separate shell step."""
    src = ETH3D_ROOT / seq / "rgb"
    if not src.is_dir():
        raise FileNotFoundError(src)
    out_dir = ensure_dir(out_dir)
    img_dir = ensure_dir(out_dir / "images")
    files = sorted(src.glob("*.png"))
    if len(files) > max_frames:
        idx = np.linspace(0, len(files) - 1, max_frames).astype(int)
        files = [files[i] for i in idx]
    for i, f in enumerate(files):
        # resize long side to 1280 for COLMAP robustness (was 800; too aggressive)
        im = Image.open(f)
        w, h = im.size
        scale = 1280 / max(w, h)
        if scale < 1:
            im = im.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
        im.convert("RGB").save(img_dir / f"{i:04d}.jpg", quality=90)
    meta = {
        "scene": f"eth3d_{seq}",
        "source": str(src),
        "n_images": len(files),
        "has_gt_mesh": False,
        "has_gt_depth": True,
        "depth_dir": str(ETH3D_ROOT / seq / "depth"),
        "note": "Run COLMAP via scripts/baselines/00b_colmap_eth3d.sh",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ok] eth3d images {out_dir} n={len(files)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out_root",
        type=Path,
        default=ROOT / "outputs" / "baselines_compare" / "datasets",
    )
    ap.add_argument("--scannet", action="store_true")
    ap.add_argument("--eth3d", nargs="*", default=None, help="seqs e.g. dino boxes")
    ap.add_argument("--max_eth3d_frames", type=int, default=40)
    ap.add_argument("--n_scannet_cams", type=int, default=24)
    args = ap.parse_args()

    if args.scannet:
        render_scannet_scene(
            args.out_root / "scannet_scene0000_00",
            n_cameras=args.n_scannet_cams,
        )
    seqs = args.eth3d
    if seqs is not None:
        if len(seqs) == 0:
            seqs = ["dino", "boxes"]
        for s in seqs:
            prepare_eth3d_images(s, args.out_root / f"eth3d_{s}", args.max_eth3d_frames)


if __name__ == "__main__":
    main()
