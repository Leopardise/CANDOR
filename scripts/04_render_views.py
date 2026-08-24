#!/usr/bin/env python3
"""Render mesh from four canonical viewpoints for the submission."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def look_at(eye, center, up=np.array([0.0, 0.0, 1.0])):
    eye = np.asarray(eye, dtype=float)
    center = np.asarray(center, dtype=float)
    forward = center - eye
    forward /= np.linalg.norm(forward) + 1e-12
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-8:
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    # Open3D extrinsic: camera coords
    R = np.stack([right, -true_up, -forward], axis=0)
    t = -R @ eye
    ext = np.eye(4)
    ext[:3, :3] = R
    ext[:3, 3] = t
    return ext


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=960)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    mesh.compute_vertex_normals()
    bbox = mesh.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    extent = np.linalg.norm(bbox.get_extent())
    radius = max(extent * 1.2, 0.3)

    views = {
        "front": center + np.array([0.0, -radius, 0.15 * radius]),
        "right": center + np.array([radius, 0.0, 0.15 * radius]),
        "back": center + np.array([0.0, radius, 0.15 * radius]),
        "top": center + np.array([0.0, 0.01 * radius, radius]),
    }

    renderer = o3d.visualization.rendering.OffscreenRenderer(args.width, args.height)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    renderer.scene.set_background([1, 1, 1, 1])
    renderer.scene.add_geometry("mesh", mesh, mat)
    renderer.scene.scene.set_sun_light([0.5, -0.7, -0.5], [1, 1, 1], 75000)
    renderer.scene.scene.enable_sun_light(True)

    aspect = args.width / args.height
    for name, eye in views.items():
        ext = look_at(eye, center)
        renderer.setup_camera(60.0, center, eye, [0, 0, 1])
        # setup_camera already sets view; also set projection via intrinsic-ish FOV
        img = renderer.render_to_image()
        out = args.out_dir / f"view_{name}.png"
        o3d.io.write_image(str(out), img)
        print(f"wrote {out}")

    print("[5/5] Done rendering.")


if __name__ == "__main__":
    main()
