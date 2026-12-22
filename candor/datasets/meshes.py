"""Room-scale scenes with a ground-truth mesh: ScanNet and Replica.

Two ways to obtain the RGB inputs:

``real``      the dataset's own captured frames and poses (ScanNet SensReader
              export; Replica in the widely used NICE-SLAM layout). The GT mesh
              comes from a different sensor (depth fusion / laser scan), so
              this is the harder, more realistic protocol.
``rendered``  frames rendered from the GT mesh's vertex colours along an
              inside-out trajectory (any GT mesh; exact photometric
              consistency, useful when real frames are unavailable).

Either way the GT mesh is written to ``gt/`` and never shown to a method.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..camera import Camera, intrinsics_from_fov, look_at
from ..geometry import TriMesh, unit
from ..io import load_image, load_mesh
from ..raycast import RayCaster
from ..render import Shading, render_rgb
from .scene import Scene, write_scene

ROOM_EVAL_THRESHOLD = 0.05  # 5 cm, the usual F-score threshold for room-scale scans


def estimate_up(mesh: TriMesh, max_angle_deg: float = 20.0) -> np.ndarray:
    """Gravity-up axis of a room mesh (one of +-x, +-y, +-z).

    For each candidate direction d, sum the area of faces whose normal is
    within ``max_angle_deg`` of d *and* that lie in the lower half of the
    room along d (floors face up and sit at the bottom; ceilings face down
    and sit at the top). The direction with the largest such area wins.
    """
    normals, areas, centers = mesh.face_normals(), mesh.face_areas(), mesh.face_centers()
    cos = np.cos(np.deg2rad(max_angle_deg))
    best, best_area = np.array([0.0, 0.0, 1.0]), -1.0
    for axis in range(3):
        for sign in (1.0, -1.0):
            d = np.zeros(3)
            d[axis] = sign
            h = centers @ d
            lo, hi = h.min(), h.max()
            sel = (normals @ d >= cos) & (h <= lo + 0.5 * (hi - lo))
            area = float(areas[sel].sum())
            if area > best_area:
                best, best_area = d, area
    return best


def _parse_up(up: str | None, mesh: TriMesh) -> np.ndarray:
    if up is None or up == "auto":
        return estimate_up(mesh)
    axes = {"x": 0, "y": 1, "z": 2}
    v = np.zeros(3)
    v[axes[up[-1]]] = -1.0 if up.startswith("-") else 1.0
    return v


def camera_from_c2w(name: str, K: np.ndarray, c2w: np.ndarray, width: int, height: int) -> Camera:
    R = c2w[:3, :3].T
    return Camera(name, K, R, -R @ c2w[:3, 3], width, height)


# --------------------------------------------------------------------------- real frames


def scannet_frames(src: Path, frame_step: int, max_frames: int):
    """Frames from a ScanNet SensReader export: color/, pose/, intrinsic/intrinsic_color.txt."""
    K = np.loadtxt(src / "intrinsic" / "intrinsic_color.txt")[:3, :3]
    colors = sorted((src / "color").glob("*.jpg"), key=lambda p: int(p.stem))
    used = 0
    for path in colors[::frame_step]:
        c2w = np.loadtxt(src / "pose" / f"{path.stem}.txt")
        if not np.all(np.isfinite(c2w)):
            continue  # ScanNet marks tracking failures with -inf poses
        rgb = load_image(path)
        yield camera_from_c2w(path.name, K, c2w, rgb.shape[1], rgb.shape[0]), rgb
        used += 1
        if max_frames and used >= max_frames:
            return


def replica_frames(src: Path, frame_step: int, max_frames: int, K: np.ndarray):
    """Frames in the NICE-SLAM Replica layout: results/frame*.jpg and traj.txt (c2w per line)."""
    poses = np.loadtxt(src / "traj.txt").reshape(-1, 4, 4)
    colors = sorted((src / "results").glob("frame*.jpg"))
    if len(colors) != len(poses):
        raise ValueError(f"{len(colors)} frames but {len(poses)} poses in {src}")
    used = 0
    for path, c2w in list(zip(colors, poses))[::frame_step]:
        rgb = load_image(path)
        yield camera_from_c2w(path.name, K, c2w, rgb.shape[1], rgb.shape[0]), rgb
        used += 1
        if max_frames and used >= max_frames:
            return


REPLICA_K = np.array([[600.0, 0.0, 599.5], [0.0, 600.0, 339.5], [0.0, 0.0, 1.0]])


def prepare_real(
    dataset: str,
    src: str | Path,
    gt_mesh_path: str | Path,
    out: str | Path,
    name: str,
    frame_step: int = 10,
    max_frames: int = 300,
    max_side: int = 640,
    up: str | None = None,
) -> Scene:
    src = Path(src)
    gt = load_mesh(gt_mesh_path)
    if dataset == "scannet":
        frames = scannet_frames(src, frame_step, max_frames)
    elif dataset == "replica":
        frames = replica_frames(src, frame_step, max_frames, REPLICA_K)
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    return write_scene(
        out,
        name,
        dataset,
        frames,
        gt,
        _parse_up(up, gt),
        ROOM_EVAL_THRESHOLD,
        source="real",
        max_side=max_side,
        image_ext=".jpg",
        extra={"frame_step": frame_step},
    )


# --------------------------------------------------------------------------- rendered frames


def inside_out_cameras(
    mesh: TriMesh,
    up: np.ndarray,
    n: int,
    width: int,
    height: int,
    fov_deg: float,
    eye_height: float = 1.4,
    seed: int = 0,
) -> list[Camera]:
    """Cameras on a loop inside the room, looking outwards and slightly down."""
    rng = np.random.default_rng(seed)
    up = unit(up)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = unit(np.cross(up, ref))
    e2 = np.cross(up, e1)
    v = mesh.vertices
    a, b, h = v @ e1, v @ e2, v @ up
    lo_a, hi_a = np.quantile(a, [0.05, 0.95])
    lo_b, hi_b = np.quantile(b, [0.05, 0.95])
    ca, cb = (lo_a + hi_a) / 2, (lo_b + hi_b) / 2
    ra, rb = 0.3 * (hi_a - lo_a), 0.3 * (hi_b - lo_b)
    floor = np.quantile(h, 0.02)
    K = intrinsics_from_fov(width, height, fov_deg)
    cams = []
    for i in range(n):
        phi = 2 * np.pi * i / n
        eye = (ca + ra * np.cos(phi)) * e1 + (cb + rb * np.sin(phi)) * e2 + (floor + eye_height) * up
        yaw = phi + rng.uniform(-0.6, 0.6)
        target_dir = np.cos(yaw) * e1 + np.sin(yaw) * e2 - np.tan(np.deg2rad(rng.uniform(10, 30))) * up
        R, t = look_at(eye, eye + target_dir, up)
        cams.append(Camera(f"view_{i:04d}.png", K.copy(), R, t, width, height))
    return cams


def prepare_rendered(
    dataset: str,
    gt_mesh_path: str | Path,
    out: str | Path,
    name: str,
    n_views: int = 200,
    width: int = 640,
    height: int = 480,
    fov_deg: float = 70.0,
    up: str | None = None,
    seed: int = 0,
) -> Scene:
    gt = load_mesh(gt_mesh_path)
    if gt.vertex_colors is None:
        raise ValueError("rendered room scenes need a GT mesh with vertex colours")
    up_vec = _parse_up(up, gt)
    cams = inside_out_cameras(gt, up_vec, n_views, width, height, fov_deg, seed=seed)
    caster = RayCaster(gt)
    shading = Shading(ambient=0.6)
    rng = np.random.default_rng(seed)

    def frames():
        for cam in cams:
            yield cam, render_rgb(caster, cam, shading=shading, supersample=2, noise_std=2.0, rng=rng)

    return write_scene(
        out, name, dataset, frames(), gt, up_vec, ROOM_EVAL_THRESHOLD, source="rendered", extra={"seed": seed}
    )
