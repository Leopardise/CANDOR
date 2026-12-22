"""File I/O: meshes, point clouds, JSON, images and COLMAP dense depth maps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .geometry import TriMesh


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- meshes


def load_mesh(path: str | Path) -> TriMesh:
    """Load a mesh as triangles: PLY with trimesh, other formats with Open3D, falling back to trimesh.

    Open3D is not used for PLY because on polygons it cannot split (Replica has quads)
    it returns the part read so far instead of failing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    mesh = None
    if path.suffix.lower() != ".ply":
        import open3d as o3d

        m = o3d.io.read_triangle_mesh(str(path))
        if len(m.triangles) > 0:
            colors = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
            mesh = TriMesh(np.asarray(m.vertices), np.asarray(m.triangles), colors)
    if mesh is None:
        import trimesh

        tm = trimesh.load(str(path), force="mesh", process=False)
        colors = None
        visual = getattr(tm, "visual", None)
        if visual is not None and getattr(visual, "kind", None) == "vertex":
            colors = np.asarray(visual.vertex_colors)[:, :3] / 255.0
        mesh = TriMesh(np.asarray(tm.vertices), np.asarray(tm.faces), colors)
    if mesh.is_empty:
        raise ValueError(f"mesh has no triangles: {path}")
    return mesh


def save_mesh(path: str | Path, mesh: TriMesh) -> None:
    import open3d as o3d

    path = Path(path)
    ensure_dir(path.parent)
    m = to_o3d_mesh(mesh)
    if not o3d.io.write_triangle_mesh(str(path), m, write_vertex_colors=mesh.vertex_colors is not None):
        raise OSError(f"failed to write mesh {path}")


def to_o3d_mesh(mesh: TriMesh):
    import open3d as o3d

    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces.astype(np.int32))
    )
    if mesh.vertex_colors is not None:
        m.vertex_colors = o3d.utility.Vector3dVector(np.clip(mesh.vertex_colors, 0, 1))
    m.compute_vertex_normals()
    return m


def from_o3d_mesh(m) -> TriMesh:
    colors = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
    return TriMesh(np.asarray(m.vertices), np.asarray(m.triangles), colors)


# --------------------------------------------------------------------------- point clouds


def load_cloud(path: str | Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Returns (points, normals or None, colors or None)."""
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(path))
    if len(pcd.points) == 0:
        raise ValueError(f"empty or unreadable point cloud: {path}")
    normals = np.asarray(pcd.normals) if pcd.has_normals() else None
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None
    return np.asarray(pcd.points), normals, colors


def save_cloud(
    path: str | Path, points: np.ndarray, normals: np.ndarray | None = None, colors: np.ndarray | None = None
) -> None:
    import open3d as o3d

    path = Path(path)
    ensure_dir(path.parent)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64)))
    if normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(normals, dtype=np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(colors, dtype=np.float64), 0, 1))
    if not o3d.io.write_point_cloud(str(path), pcd):
        raise OSError(f"failed to write point cloud {path}")


# --------------------------------------------------------------------------- json / images


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def dump_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, default=_json_default, allow_nan=True) + "\n")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def save_image(path: str | Path, rgb: np.ndarray) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    kwargs = {"quality": 95} if path.suffix.lower() in (".jpg", ".jpeg") else {}
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path, **kwargs)


def load_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


# --------------------------------------------------------------------------- COLMAP dense arrays


def read_colmap_array(path: str | Path) -> np.ndarray:
    """Read a COLMAP dense ``*.bin`` array (depth or normal map).

    Format: ASCII header ``width&height&channels&`` followed by float32 data
    stored column-major.
    """
    with open(path, "rb") as f:
        header = b""
        n_amp = 0
        while n_amp < 3:
            c = f.read(1)
            if not c:
                raise ValueError(f"truncated COLMAP array header: {path}")
            header += c
            n_amp += c == b"&"
        width, height, channels = (int(x) for x in header.decode().strip("&").split("&"))
        data = np.fromfile(f, dtype=np.float32)
    arr = data.reshape((width, height, channels), order="F").transpose(1, 0, 2)
    return arr[:, :, 0] if channels == 1 else arr


def write_colmap_array(path: str | Path, arr: np.ndarray) -> None:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape
    with open(path, "wb") as f:
        f.write(f"{w}&{h}&{c}&".encode())
        arr.transpose(1, 0, 2).reshape(-1, order="F").tofile(f)


def load_depth_maps(dense_dir: str | Path, kind: str = "geometric") -> dict[str, np.ndarray]:
    """Load COLMAP PatchMatch depth maps keyed by image name."""
    depth_dir = Path(dense_dir) / "stereo" / "depth_maps"
    suffix = f".{kind}.bin"
    out = {}
    for p in sorted(depth_dir.glob(f"*{suffix}")):
        out[p.name[: -len(suffix)]] = read_colmap_array(p)
    return out
