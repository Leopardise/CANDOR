"""Optional ScanNet GT mesh loader for real-scene contact proxies.

ScanNet provides watertight/cleaned meshes (`*_vh_clean_2.ply`). RGB-D poses
live in `.sens` (heavy); for paper tables we use the mesh as GT geometry and
synthetic partial views for certificate stress-tests, or Buddha COLMAP poses
for the real capture experiment.
"""
from __future__ import annotations

from pathlib import Path

import open3d as o3d

from .io_utils import load_mesh


DEFAULT_SCANNET_ROOT = Path("~/scratch/dataset_negroni/scannet/scans").expanduser()


def list_scannet_scenes(root: Path | str = DEFAULT_SCANNET_ROOT) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    scenes = []
    for p in sorted(root.iterdir()):
        mesh = p / f"{p.name}_vh_clean_2.ply"
        if mesh.is_file():
            scenes.append(mesh)
    return scenes


def load_scannet_gt_mesh(
    scene: str = "scene0000_00",
    root: Path | str = DEFAULT_SCANNET_ROOT,
    max_triangles: int = 200_000,
) -> o3d.geometry.TriangleMesh:
    root = Path(root)
    path = root / scene / f"{scene}_vh_clean_2.ply"
    if not path.is_file():
        # fallback to vh_clean
        path = root / scene / f"{scene}_vh_clean.ply"
    mesh = load_mesh(path)
    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_triangles)
        mesh.compute_vertex_normals()
    return mesh
