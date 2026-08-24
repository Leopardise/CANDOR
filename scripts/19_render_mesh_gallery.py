#!/usr/bin/env python3
"""Honest qualitative mesh gallery: GT + CANDOR + baselines, real color where it
genuinely exists, clearly-flagged neutral gray where it does not.

Color-authenticity policy (see NOTES.md written alongside outputs):
  - GT mesh: ScanNet/Replica GT meshes carry real scanned RGB -> kept.
    ETH3D GT is a laser-scan mesh with no photometric channel -> neutral gray.
  - ours_contact_cert: on ETH3D, "ours" runs real COLMAP+MVS on real photos,
    so mesh.ply vertex color is real -> kept. On ScanNet/Replica, "ours" is a
    purely geometric observation-grounded raycast reconstruction (see
    contact_cert/synth_gt.py: visible_surface_cloud/reconstruct_from_visible
    both call paint_uniform_color with a hardcoded flat color) -- it never
    estimates appearance, so this is *not* a bug, but the color is not real
    and is shown as neutral gray with an explicit disclaimer.
  - 2dgs / triposr_generative: mesh.ply already carries real, non-degenerate
    per-vertex color from their own pipelines -> kept as-is.
  - sugar: the mesh.ply used for metrics was exported by 04_run_sugar.sh via
    a bare geometry copy of the official sugarfine_*.obj, which silently
    drops the UV texture (the obj+mtl+png with real texture still exist
    under baselines/sugar/output/refined_mesh/scene_<name>/). This script
    recovers and renders that real texture directly. If not found, falls
    back to neutral gray (flagged).

Usage:
  python scripts/19_render_mesh_gallery.py --scenes scannet_scene0011_00 replica_apartment_2
  python scripts/19_render_mesh_gallery.py --all_scannet_replica
  python scripts/19_render_mesh_gallery.py --scenes eth3d_scale_change eth3d_table_1 eth3d_foreground_occlusion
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
DATASETS_DIR = ROOT / "outputs" / "baselines_compare" / "datasets"
SUGAR_RAW = ROOT / "baselines" / "sugar" / "output"
FIG_DIR = ROOT / "experiments" / "paper" / "figures" / "qualitative"

METHOD_LABELS = {
    "gt": "Ground truth",
    "ours_contact_cert": "CANDOR (ours)",
    "2dgs": "2DGS",
    "sugar": "SuGaR",
    "triposr_generative": "TripoSR",
}
METHOD_ORDER = ["gt", "ours_contact_cert", "2dgs", "sugar", "triposr_generative"]


def _is_flat(colors: np.ndarray, atol: float = 1e-3) -> bool:
    return bool(np.all(np.isclose(colors, colors[0], atol=atol)))


def find_sugar_textured_obj(scene: str) -> tuple[Path, Path] | None:
    for stage in ["refined_mesh", "coarse_mesh"]:
        d = SUGAR_RAW / stage / f"scene_{scene}"
        if not d.is_dir():
            continue
        objs = sorted(d.glob("*.obj"))
        for obj in objs:
            png = obj.with_suffix(".png")
            if png.exists():
                return obj, png
    return None


def load_colored(method: str, scene: str) -> tuple[o3d.geometry.TriangleMesh, o3d.geometry.Image | None, str]:
    """Returns (mesh, albedo_img_or_None, authenticity_note)."""
    is_eth3d = scene.startswith("eth3d_")

    if method == "gt":
        path = DATASETS_DIR / scene / "gt" / "gt_mesh.ply"
        mesh = o3d.io.read_triangle_mesh(str(path))
        mesh.compute_vertex_normals()
        if mesh.has_vertex_colors():
            c = np.asarray(mesh.vertex_colors)
            if not _is_flat(c):
                return mesh, None, "real scanned color"
        mesh.paint_uniform_color([0.72, 0.72, 0.72])
        return mesh, None, "no photometric GT (laser scan) -> neutral gray"

    if method == "sugar":
        found = find_sugar_textured_obj(scene)
        if found is not None:
            obj_path, png_path = found
            mesh = o3d.io.read_triangle_mesh(str(obj_path), enable_post_processing=True)
            mesh.compute_vertex_normals()
            tex = o3d.io.read_image(str(png_path))
            return mesh, tex, "real texture (recovered from sugarfine_*.obj+.png)"
        path = METHODS_DIR / method / scene / "mesh.ply"
        mesh = o3d.io.read_triangle_mesh(str(path))
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.72, 0.72, 0.72])
        return mesh, None, "no textured .obj found -> neutral gray"

    # ours_contact_cert, 2dgs, triposr_generative
    path = METHODS_DIR / method / scene / "mesh.ply"
    mesh = o3d.io.read_triangle_mesh(str(path))
    mesh.compute_vertex_normals()
    if mesh.has_vertex_colors():
        c = np.asarray(mesh.vertex_colors)
        if not _is_flat(c):
            note = "real color"
            if method == "ours_contact_cert" and is_eth3d:
                note = "real color (COLMAP MVS on real photos)"
            elif method == "ours_contact_cert":
                note = "real color"
            return mesh, None, note
    if method == "ours_contact_cert" and not is_eth3d:
        note = "no appearance estimated by design (geometry-only observation-grounded reconstruction) -> neutral gray"
    else:
        note = "no real color available -> neutral gray"
    mesh.paint_uniform_color([0.72, 0.72, 0.72])
    return mesh, None, note


def render_offscreen(mesh: o3d.geometry.TriangleMesh, albedo: o3d.geometry.Image | None,
                      bbox: o3d.geometry.AxisAlignedBoundingBox,
                      width: int = 520, height: int = 400,
                      elev_deg: float = 28.0, azim_deg: float = 35.0) -> np.ndarray:
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [1.0, 1.0, 1.0, 1.0]
    if albedo is not None:
        mat.albedo_img = albedo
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


def render_scene(scene: str, out_dir: Path) -> dict:
    loaded = {}
    for m in METHOD_ORDER:
        mesh, albedo, note = load_colored(m, scene)
        loaded[m] = (mesh, albedo, note)

    metrics = {}
    for m in METHOD_ORDER:
        if m == "gt":
            continue
        mp = METHODS_DIR / m / scene / "metrics_vs_gt.json"
        metrics[m] = json.loads(mp.read_text()) if mp.exists() else {}

    gt_mesh = loaded["gt"][0]
    gt_bbox = gt_mesh.get_axis_aligned_bounding_box()
    room_bbox = o3d.geometry.AxisAlignedBoundingBox(
        gt_bbox.min_bound - 0.15 * gt_bbox.get_extent(),
        gt_bbox.max_bound + 0.15 * gt_bbox.get_extent(),
    )

    full_imgs, room_imgs = {}, {}
    for m in METHOD_ORDER:
        mesh, albedo, _ = loaded[m]
        own_bbox = mesh.get_axis_aligned_bounding_box()
        full_imgs[m] = render_offscreen(mesh, albedo, own_bbox)
        room_imgs[m] = render_offscreen(mesh, albedo, room_bbox)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(METHOD_ORDER)
    fig, axes = plt.subplots(2, n, figsize=(2.35 * n, 4.5))
    for i, m in enumerate(METHOD_ORDER):
        is_ours = m == "ours_contact_cert"
        title_color = "#0a6b4f" if is_ours else "black"
        axes[0, i].imshow(full_imgs[m])
        axes[0, i].set_title(METHOD_LABELS[m], fontsize=11, fontweight="bold", color=title_color)
        axes[0, i].axis("off")
        axes[1, i].imshow(room_imgs[m])
        axes[1, i].axis("off")
        if m != "gt":
            mm = metrics.get(m, {})
            if mm:
                axes[1, i].text(
                    0.5, -0.08,
                    f"Chamfer={mm['visual_chamfer']:.3f}\nSupp. ang.={mm['all_support_ang']:.1f}$^\\circ$",
                    transform=axes[1, i].transAxes, ha="center", va="top",
                    fontsize=8, color=title_color, linespacing=1.35)

    axes[0, 0].text(-0.15, 0.5, "Full scene\n(own extent)", transform=axes[0, 0].transAxes,
                     rotation=90, va="center", ha="center", fontsize=9)
    axes[1, 0].text(-0.15, 0.5, "True room region\n(shared crop)", transform=axes[1, 0].transAxes,
                     rotation=90, va="center", ha="center", fontsize=9)
    fig.suptitle(scene, fontsize=10, y=1.02, color="gray")

    plt.subplots_adjust(wspace=0.04, hspace=-0.30)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"mesh_gallery_{scene}.png"
    out_pdf = out_dir / f"mesh_gallery_{scene}.pdf"
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.2, dpi=170)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.2, dpi=170)
    plt.close(fig)

    notes = {m: loaded[m][2] for m in METHOD_ORDER}
    record = {"scene": scene, "color_notes": notes, "metrics": metrics}
    (out_dir / f"mesh_gallery_{scene}_meta.json").write_text(json.dumps(record, indent=2))
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="*", default=None)
    ap.add_argument("--all_scannet_replica", action="store_true")
    ap.add_argument("--out_dir", type=Path, default=FIG_DIR)
    args = ap.parse_args()

    scenes = args.scenes or []
    if args.all_scannet_replica:
        for d in sorted((METHODS_DIR / "ours_contact_cert").iterdir()):
            if d.is_dir() and (d.name.startswith("scannet_") or d.name.startswith("replica_")):
                if all((METHODS_DIR / m / d.name / "metrics_vs_gt.json").exists()
                       for m in ["ours_contact_cert", "2dgs", "sugar", "triposr_generative"]):
                    scenes.append(d.name)

    print(f"[gallery] rendering {len(scenes)} scenes -> {args.out_dir}")
    all_notes = {}
    for s in scenes:
        try:
            rec = render_scene(s, args.out_dir)
            all_notes[s] = rec["color_notes"]
            print(f"[gallery] {s}: ok")
        except Exception as e:
            print(f"[gallery] {s}: FAILED ({e})")
    (args.out_dir / "_color_authenticity_summary.json").write_text(json.dumps(all_notes, indent=2))
    print(f"[gallery] done, wrote {len(scenes)} scene galleries")


if __name__ == "__main__":
    main()
