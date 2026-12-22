"""Room-scale scenes with a ground-truth mesh: ScanNet and Replica.

Two ways to obtain the RGB inputs:

``real``      the dataset's own captured frames and poses (ScanNet SensReader
              export; Replica in the widely used NICE-SLAM layout). The GT mesh
              comes from a different sensor (depth fusion / laser scan), so
              this is the harder, more realistic protocol.
``rendered``  frames rendered from the GT mesh's vertex colours along an
              inside-out capture (any GT mesh; exact photometric
              consistency, useful when real frames are unavailable).

Either way the GT mesh is written to ``gt/`` and never shown to a method.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np

from ..camera import Camera, intrinsics_from_fov, look_at
from ..geometry import unit
from ..io import load_image, load_mesh
from ..raycast import RayCaster
from ..render import Shading, render_rgb
from .scene import Scene, write_scene

ROOM_EVAL_THRESHOLD = 0.05  # 5 cm, the usual F-score threshold for room-scale scans


def _parse_up(up: str | None) -> np.ndarray:
    """Axis name ("+z", "-y", ...) -> unit vector. ScanNet and Replica meshes are gravity-aligned with +z up."""
    up = up or "+z"
    v = np.zeros(3)
    v["xyz".index(up[-1])] = -1.0 if up.startswith("-") else 1.0
    return v


def camera_from_c2w(name: str, K: np.ndarray, c2w: np.ndarray, width: int, height: int) -> Camera:
    R = c2w[:3, :3].T
    return Camera(name, K, R, -R @ c2w[:3, 3], width, height)


# --------------------------------------------------------------------------- real frames


def _read_sens(path: Path, frame_step: int):
    """(name, K, c2w, encoded colour image) of every ``frame_step``-th frame of a ScanNet .sens file (version 4)."""
    with open(path, "rb") as f:

        def read(fmt: str):
            fmt = "<" + fmt
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

        if read("I")[0] != 4:
            raise ValueError(f"{path}: not a version 4 .sens file")
        f.seek(read("Q")[0], 1)  # sensor name
        K = np.array(read("16f")).reshape(4, 4)[:3, :3]
        f.seek(3 * 64, 1)  # colour extrinsics, depth intrinsics and extrinsics
        color_codec = read("ii")[0]
        if color_codec not in (1, 2):
            raise ValueError(f"{path}: colour is not stored as PNG or JPEG (codec {color_codec})")
        read("4If")  # image sizes, depth shift
        for i in range(read("Q")[0]):
            c2w = np.array(read("16f")).reshape(4, 4)
            _, _, n_color, n_depth = read("4Q")
            if i % frame_step == 0:
                yield f"{i}.jpg", K, c2w, io.BytesIO(f.read(n_color))
                f.seek(n_depth, 1)
            else:
                f.seek(n_color + n_depth, 1)


def _read_export(src: Path, frame_step: int):
    """The same from a SensReader export: color/, pose/, intrinsic/intrinsic_color.txt."""
    K = np.loadtxt(src / "intrinsic" / "intrinsic_color.txt")[:3, :3]
    for path in sorted((src / "color").glob("*.jpg"), key=lambda p: int(p.stem))[::frame_step]:
        yield path.name, K, np.loadtxt(src / "pose" / f"{path.stem}.txt"), path


def scannet_frames(src: Path, frame_step: int, max_frames: int):
    """RGB frames and poses of a ScanNet scan, from its .sens file or a SensReader export of it."""
    used = 0
    for name, K, c2w, image in (_read_sens if src.is_file() else _read_export)(src, frame_step):
        if not np.all(np.isfinite(c2w)):
            continue  # ScanNet marks tracking failures with -inf poses
        rgb = load_image(image)
        yield camera_from_c2w(name, K, c2w, rgb.shape[1], rgb.shape[0]), rgb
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
        _parse_up(up),
        ROOM_EVAL_THRESHOLD,
        source="real",
        max_side=max_side,
        image_ext=".jpg",
        extra={"frame_step": frame_step},
    )


# --------------------------------------------------------------------------- rendered frames


def free_viewpoints(
    caster: RayCaster, up: np.ndarray, eye_height: float = 1.4, clearance: float = 0.4, spacing: float = 0.15
) -> np.ndarray:
    """Grid of eye positions standing on the floor in open space, i.e. where a person could hold a camera.

    A position is kept if nothing is within ``clearance``, the floor is ``eye_height``
    below it (not a table top), and rays in all directions almost always hit the
    front of a surface (it is inside the room, not in a wall or outside the scan).
    """
    v = caster.mesh.vertices
    e1 = unit(np.cross(up, [0.0, 1.0, 0.0] if abs(up[1]) < 0.9 else [1.0, 0.0, 0.0]))
    e2 = np.cross(up, e1)
    a, b, h = v @ e1, v @ e2, v @ up
    ga, gb = np.meshgrid(np.arange(a.min(), a.max(), spacing), np.arange(b.min(), b.max(), spacing))
    eyes = ga.reshape(-1, 1) * e1 + gb.reshape(-1, 1) * e2 + (np.quantile(h, 0.02) + eye_height) * up
    eyes = eyes[caster.distance(eyes) >= clearance]
    down = caster.cast(eyes, np.broadcast_to(-up, eyes.shape))
    eyes = eyes[np.abs(down["t"] - eye_height) <= 0.15]
    az, el = np.meshgrid(np.arange(0, 2 * np.pi, np.pi / 8), np.deg2rad([-40.0, -10.0, 20.0]))
    az, el = az.reshape(-1, 1), el.reshape(-1, 1)
    dirs = np.cos(el) * (np.cos(az) * e1 + np.sin(az) * e2) + np.sin(el) * up
    r = caster.cast(np.repeat(eyes, len(dirs), axis=0), np.tile(dirs, (len(eyes), 1)))
    front = r["hit"] & (np.sum(r["normal"] * np.tile(dirs, (len(eyes), 1)), axis=1) < 0)
    return eyes[front.reshape(len(eyes), len(dirs)).mean(axis=1) >= 0.9]


def inside_out_cameras(
    caster: RayCaster, up: np.ndarray, n: int, width: int, height: int, fov_deg: float, seed: int = 0
) -> list[Camera]:
    """Inside-out views: stations spread over the free space, each looking around in eight directions.

    The views of a station are taken up to 0.3 m apart, so that neighbouring
    views have a baseline, and look 5 to 30 degrees down.
    """
    rng = np.random.default_rng(seed)
    up = unit(up)
    eyes = free_viewpoints(caster, up)
    if len(eyes) == 0:
        raise ValueError("no free viewpoint in this mesh; check the up axis")
    stations = [int(rng.integers(len(eyes)))]  # farthest-point sampling
    dist = np.linalg.norm(eyes - eyes[stations[0]], axis=1)
    for _ in range(max(1, n // 8) - 1):
        stations.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(eyes - eyes[stations[-1]], axis=1))
    e1 = unit(np.cross(up, [0.0, 1.0, 0.0] if abs(up[1]) < 0.9 else [1.0, 0.0, 0.0]))
    e2 = np.cross(up, e1)
    K = intrinsics_from_fov(width, height, fov_deg)
    cams = []
    for i in range(n):
        station = stations[(i // 8) % len(stations)]
        near = np.flatnonzero(np.linalg.norm(eyes - eyes[station], axis=1) <= 0.3)
        eye = eyes[rng.choice(near)]
        yaw = 2 * np.pi * (i % 8) / 8 + rng.uniform(-0.2, 0.2)
        direction = np.cos(yaw) * e1 + np.sin(yaw) * e2 - np.tan(np.deg2rad(rng.uniform(5, 30))) * up
        R, t = look_at(eye, eye + direction, up)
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
    up_vec = _parse_up(up)
    caster = RayCaster(gt)
    cams = inside_out_cameras(caster, up_vec, n_views, width, height, fov_deg, seed=seed)
    shading = Shading(ambient=0.6)
    rng = np.random.default_rng(seed)

    def frames():
        for cam in cams:
            yield cam, render_rgb(caster, cam, shading=shading, supersample=2, noise_std=2.0, rng=rng)

    return write_scene(
        out, name, dataset, frames(), gt, up_vec, ROOM_EVAL_THRESHOLD, source="rendered", extra={"seed": seed}
    )
