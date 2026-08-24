#!/usr/bin/env python3
"""Render a qualitative mesh comparison figure (ours vs. baselines) for one scene.

Uses Open3D's offscreen renderer (EGL headless) to shade each method's
mesh.ply from the E0 comparison outputs, producing:
  - a full-scene auto-fit render per method (reveals scale/floater issues)
  - a render cropped+camera-locked to CANDOR's own bounding box, i.e. the
    true room volume, so surface quality is compared apples-to-apples where
    it actually matters for contact.

Usage:
  python scripts/18_render_mesh_comparison.py --scene scannet_scene0011_00
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
METHODS_DIR = ROOT / "outputs" / "baselines_compare" / "methods"
FIG_DIR = ROOT / "experiments" / "paper" / "figures"

METHOD_LABELS = {
    "ours_contact_cert": "CANDOR (ours)",
    "2dgs": "2DGS",
    "sugar": "SuGaR",
    "triposr_generative": "TripoSR",
}
METHOD_ORDER = ["ours_contact_cert", "2dgs", "sugar", "triposr_generative"]


def load_mesh(path: Path) -> o3d.geometry.TriangleMesh:
    """Load a mesh for shape-only comparison.

    Per-vertex color is intentionally discarded and replaced with a single
    neutral gray for *every* method: some methods' mesh.ply carries real
    per-vertex photometric color (2DGS, TripoSR) while others carry a flat
    placeholder color (ours: a constant (0.8, 0.70, 0.50) baked in by the
    classical pipeline, which never tracks photometric appearance since the
    certificate/Chamfer/support-angle metrics are purely geometric) or no
    color at all (SuGaR). Rendering with each mesh's native color would make
    this an apples-to-oranges appearance comparison; forcing one neutral
    material for all four isolates the comparison to geometry, which is what
    the figure -- and the underlying metrics -- are actually about.
    """
    mesh = o3d.io.read_triangle_mesh(str(path))
    mesh.compute_vertex_normals()
    if mesh.has_vertex_colors():
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.zeros((0, 3)))
    mesh.paint_uniform_color([0.72, 0.72, 0.72])
    return mesh


def render_offscreen(mesh: o3d.geometry.TriangleMesh, bbox: o3d.geometry.AxisAlignedBoundingBox,
                      width: int = 640, height: int = 480, elev_deg: float = 28.0,
                      azim_deg: float = 35.0) -> np.ndarray:
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [1.0, 1.0, 1.0, 1.0]
    renderer.scene.add_geometry("mesh", mesh, mat)
    renderer.scene.scene.set_sun_light([-0.3, -0.5, -0.8], [1.0, 1.0, 1.0], 75000)
    renderer.scene.scene.enable_sun_light(True)
    renderer.scene.scene.set_indirect_light_intensity(45000)

    center = bbox.get_center()
    extent = bbox.get_extent()
    radius = max(np.linalg.norm(extent) * 0.72, 0.3)
    az = np.radians(azim_deg)
    el = np.radians(elev_deg)
    eye = center + radius * np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    )
    renderer.setup_camera(45.0, center.astype(np.float32), eye.astype(np.float32),
                           np.array([0.0, 0.0, 1.0], dtype=np.float32))
    img = renderer.render_to_image()
    arr = np.asarray(img)
    del renderer
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scannet_scene0011_00")
    ap.add_argument("--out_prefix", default="mesh_compare")
    args = ap.parse_args()

    metrics = {}
    meshes = {}
    for m in METHOD_ORDER:
        mesh_path = METHODS_DIR / m / args.scene / "mesh.ply"
        meshes[m] = load_mesh(mesh_path)
        metrics_path = METHODS_DIR / m / args.scene / "metrics_vs_gt.json"
        metrics[m] = json.loads(metrics_path.read_text())

    ours_bbox = meshes["ours_contact_cert"].get_axis_aligned_bounding_box()
    room_bbox = o3d.geometry.AxisAlignedBoundingBox(
        ours_bbox.min_bound - 0.15 * ours_bbox.get_extent(),
        ours_bbox.max_bound + 0.15 * ours_bbox.get_extent(),
    )

    full_imgs, room_imgs = [], []
    for m in METHOD_ORDER:
        own_bbox = meshes[m].get_axis_aligned_bounding_box()
        full_imgs.append(render_offscreen(meshes[m], own_bbox))
        room_imgs.append(render_offscreen(meshes[m], room_bbox))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    n = len(METHOD_ORDER)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, n, figsize=(2.55 * n, 4.75))
    for i, m in enumerate(METHOD_ORDER):
        mm = metrics[m]
        is_ours = m == "ours_contact_cert"
        title_color = "#0a6b4f" if is_ours else "black"
        axes[0, i].imshow(full_imgs[i])
        axes[0, i].set_title(METHOD_LABELS[m], fontsize=12, fontweight="bold",
                              color=title_color)
        axes[0, i].axis("off")
        axes[1, i].imshow(room_imgs[i])
        axes[1, i].axis("off")
        axes[1, i].text(
            0.5, -0.08,
            f"Chamfer={mm['visual_chamfer']:.3f}\nSupp. ang.={mm['all_support_ang']:.1f}$^\\circ$",
            transform=axes[1, i].transAxes, ha="center", va="top",
            fontsize=8.5, color=title_color, linespacing=1.4)

    axes[0, 0].text(-0.12, 0.5, "Full scene\n(own extent)", transform=axes[0, 0].transAxes,
                     rotation=90, va="center", ha="center", fontsize=9.5)
    axes[1, 0].text(-0.12, 0.5, "True room region\n(shared crop)", transform=axes[1, 0].transAxes,
                     rotation=90, va="center", ha="center", fontsize=9.5)

    plt.subplots_adjust(wspace=0.04, hspace=-0.35)
    out_pdf = FIG_DIR / f"{args.out_prefix}_{args.scene}.pdf"
    out_png = FIG_DIR / f"{args.out_prefix}_{args.scene}.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.25, dpi=220)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.25, dpi=220)
    plt.close(fig)
    print(f"[ok] wrote {out_pdf}")
    print(f"[ok] wrote {out_png}")

    for m in METHOD_ORDER:
        mm = metrics[m]
        print(f"{METHOD_LABELS[m]:16s} chamfer={mm['visual_chamfer']:.4f}  "
              f"support_ang={mm['all_support_ang']:.1f} deg")

    (FIG_DIR / f"{args.out_prefix}_{args.scene}_metrics.json").write_text(
        json.dumps({m: metrics[m] for m in METHOD_ORDER}, indent=2)
    )


if __name__ == "__main__":
    main()
