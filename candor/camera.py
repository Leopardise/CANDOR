"""Pinhole cameras, COLMAP model I/O (text + binary) and camera trajectories.

Convention: OpenCV / COLMAP. ``R, t`` map world to camera (``x_c = R x_w + t``),
+z looks forward, +y points down in the image.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import unit

# COLMAP camera model id -> (name, number of params)
COLMAP_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
}
_MODEL_IDS = {name: mid for mid, (name, _) in COLMAP_MODELS.items()}
_PINHOLE_MODELS = {"SIMPLE_PINHOLE", "PINHOLE"}


@dataclass
class Camera:
    name: str
    K: np.ndarray  # (3, 3)
    R: np.ndarray  # (3, 3) world -> camera
    t: np.ndarray  # (3,)
    width: int
    height: int
    distortion: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def forward(self) -> np.ndarray:
        return self.R[2]

    @property
    def has_distortion(self) -> bool:
        return any(abs(d) > 0 for d in self.distortion)

    def world_to_cam(self, X: np.ndarray) -> np.ndarray:
        return X @ self.R.T + self.t

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points. Returns (uv pixel coords, z depth); uv is nan if z <= 0."""
        Xc = self.world_to_cam(np.asarray(X, dtype=np.float64))
        z = Xc[:, 2]
        uv = np.full((len(Xc), 2), np.nan)
        ok = z > 1e-9
        uv[ok, 0] = self.K[0, 0] * Xc[ok, 0] / z[ok] + self.K[0, 2]
        uv[ok, 1] = self.K[1, 1] * Xc[ok, 1] / z[ok] + self.K[1, 2]
        return uv, z

    def pixel_rays(self, step: int = 1) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        """Unit world-space ray directions through pixel centres on a strided grid.

        Returns (directions (H*W, 3), z-component of the camera-frame unit
        direction (to convert ray length to z depth), (H, W)).
        """
        us = np.arange(step / 2.0, self.width, step)
        vs = np.arange(step / 2.0, self.height, step)
        uu, vv = np.meshgrid(us, vs)
        x = (uu.reshape(-1) - self.K[0, 2]) / self.K[0, 0]
        y = (vv.reshape(-1) - self.K[1, 2]) / self.K[1, 1]
        d_cam = unit(np.stack([x, y, np.ones_like(x)], axis=1))
        return d_cam @ self.R, d_cam[:, 2], (len(vs), len(us))

    def scaled(self, sx: float, sy: float | None = None) -> Camera:
        """Same pose with intrinsics for an image resized by (sx, sy)."""
        sy = sx if sy is None else sy
        K = self.K.copy()
        K[0] *= sx
        K[1] *= sy
        return Camera(self.name, K, self.R, self.t, round(self.width * sx), round(self.height * sy))


# --------------------------------------------------------------------------- poses


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera (R, t) for a camera at ``eye`` looking at ``target``."""
    eye = np.asarray(eye, dtype=np.float64)
    fwd = unit(np.asarray(target, dtype=np.float64) - eye)
    right = np.cross(fwd, unit(up))
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(fwd, [1.0, 0.0, 0.0] if abs(fwd[0]) < 0.9 else [0.0, 1.0, 0.0])
    right = unit(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ eye


def intrinsics_from_fov(width: int, height: int, fov_deg: float) -> np.ndarray:
    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def orbit_cameras(
    center: np.ndarray,
    radius: float,
    up: np.ndarray,
    n: int,
    width: int,
    height: int,
    fov_deg: float,
    yaw_span_deg: float = 360.0,
    pitch_deg: float | tuple[float, float] = 30.0,
    yaw_offset_deg: float = 0.0,
    prefix: str = "view",
) -> list[Camera]:
    """Cameras on a (partial) orbit around ``center`` looking at it.

    ``pitch_deg`` may be a (low, high) pair, in which case elevation alternates
    between the two rings for better coverage of horizontal surfaces.
    """
    up = unit(up)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = unit(np.cross(up, ref))
    e2 = np.cross(up, e1)
    K = intrinsics_from_fov(width, height, fov_deg)
    pitches = pitch_deg if isinstance(pitch_deg, tuple) else (pitch_deg,)
    span = np.deg2rad(yaw_span_deg)
    full = abs(yaw_span_deg - 360.0) < 1e-6
    cams = []
    for i in range(n):
        frac = i / n if full else i / max(n - 1, 1)
        yaw = np.deg2rad(yaw_offset_deg) + span * frac
        pitch = np.deg2rad(pitches[i % len(pitches)])
        direction = np.cos(pitch) * (np.cos(yaw) * e1 + np.sin(yaw) * e2) + np.sin(pitch) * up
        eye = center + radius * direction
        R, t = look_at(eye, center, up)
        cams.append(Camera(f"{prefix}_{i:04d}.png", K.copy(), R, t, width, height))
    return cams


# --------------------------------------------------------------------------- quaternions


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ]
    )


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix to COLMAP (w, x, y, z) quaternion with w >= 0."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R, dtype=np.float64).flat
    Kmat = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0, 0, 0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    vals, vecs = np.linalg.eigh(Kmat)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return -q if q[0] < 0 else q


# --------------------------------------------------------------------------- COLMAP I/O


def _intrinsics(model: str, width: int, height: int, params: np.ndarray) -> tuple[np.ndarray, tuple]:
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "FOV"):
        f, cx, cy = params[:3]
        fx = fy = f
        dist = tuple(params[3:])
    else:
        fx, fy, cx, cy = params[:4]
        dist = tuple(params[4:])
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return K, dist


@dataclass
class ColmapModel:
    """A COLMAP reconstruction: cameras by id, images by id, optional points."""

    cameras: dict[int, tuple[str, int, int, np.ndarray]]  # id -> (model, w, h, params)
    images: dict[int, tuple[str, int, np.ndarray, np.ndarray]]  # id -> (name, cam_id, qvec, tvec)
    points_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    points_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.uint8))

    def to_cameras(self, require_pinhole: bool = True) -> list[Camera]:
        cams = []
        for _, (name, cam_id, q, t) in sorted(self.images.items(), key=lambda kv: kv[1][0]):
            model, w, h, params = self.cameras[cam_id]
            if require_pinhole and model not in _PINHOLE_MODELS:
                raise ValueError(
                    f"camera model {model} has distortion; run COLMAP image_undistorter "
                    "and load the undistorted model instead"
                )
            K, dist = _intrinsics(model, w, h, params)
            cams.append(Camera(name, K, qvec_to_rotmat(q), t, w, h, dist))
        return cams


def read_model(path: str | Path) -> ColmapModel:
    """Read a COLMAP model directory (binary preferred, text fallback)."""
    path = Path(path)
    if (path / "cameras.bin").is_file() and (path / "images.bin").is_file():
        return _read_model_bin(path)
    if (path / "cameras.txt").is_file() and (path / "images.txt").is_file():
        return _read_model_txt(path)
    raise FileNotFoundError(f"no COLMAP model (cameras/images .bin or .txt) in {path}")


def _read_model_txt(path: Path) -> ColmapModel:
    cameras = {}
    for line in (path / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tok = line.split()
        cameras[int(tok[0])] = (tok[1], int(tok[2]), int(tok[3]), np.array(tok[4:], dtype=np.float64))
    images = {}
    with open(path / "images.txt") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tok = line.split()
            q = np.array(tok[1:5], dtype=np.float64)
            t = np.array(tok[5:8], dtype=np.float64)
            images[int(tok[0])] = (" ".join(tok[9:]), int(tok[8]), q, t)
            f.readline()  # POINTS2D line (may be empty)
    xyz, rgb = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)
    pts_file = path / "points3D.txt"
    if pts_file.is_file():
        rows = [ln.split() for ln in pts_file.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        if rows:
            xyz = np.array([r[1:4] for r in rows], dtype=np.float64)
            rgb = np.array([r[4:7] for r in rows], dtype=np.uint8)
    return ColmapModel(cameras, images, xyz, rgb)


def _read_model_bin(path: Path) -> ColmapModel:
    cameras = {}
    with open(path / "cameras.bin", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cam_id, model_id, w, h = struct.unpack("<iiQQ", f.read(24))
            name, n_params = COLMAP_MODELS[model_id]
            params = np.array(struct.unpack(f"<{n_params}d", f.read(8 * n_params)))
            cameras[cam_id] = (name, int(w), int(h), params)
    images = {}
    with open(path / "images.bin", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            vals = struct.unpack("<i7di", f.read(64))
            image_id, q, t, cam_id = vals[0], np.array(vals[1:5]), np.array(vals[5:8]), vals[8]
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (n_pts,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n_pts, 1)
            images[image_id] = (name.decode(), cam_id, q, t)
    xyz, rgb = np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)
    if (path / "points3D.bin").is_file():
        pts, cols = [], []
        with open(path / "points3D.bin", "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                vals = struct.unpack("<Q3d3Bd", f.read(43))
                pts.append(vals[1:4])
                cols.append(vals[4:7])
                (track_len,) = struct.unpack("<Q", f.read(8))
                f.seek(8 * track_len, 1)
        if pts:
            xyz, rgb = np.array(pts), np.array(cols, dtype=np.uint8)
    return ColmapModel(cameras, images, xyz, rgb)


def write_model_txt(model: ColmapModel, path: str | Path) -> None:
    """Write a COLMAP text model (points3D written without tracks)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    lines = ["# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for cid, (model_name, w, h, params) in sorted(model.cameras.items()):
        lines.append(f"{cid} {model_name} {w} {h} " + " ".join(f"{p:.10g}" for p in params))
    (path / "cameras.txt").write_text("\n".join(lines) + "\n")
    lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME", "# POINTS2D[] as (X, Y, POINT3D_ID)"]
    for iid, (name, cid, q, t) in sorted(model.images.items()):
        lines.append(f"{iid} " + " ".join(f"{v:.12g}" for v in (*q, *t)) + f" {cid} {name}")
        lines.append("")
    (path / "images.txt").write_text("\n".join(lines) + "\n")
    lines = ["# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for i, (p, c) in enumerate(zip(model.points_xyz, model.points_rgb), start=1):
        lines.append(f"{i} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g} {int(c[0])} {int(c[1])} {int(c[2])} 0")
    (path / "points3D.txt").write_text("\n".join(lines) + "\n")


def model_from_cameras(cameras: list[Camera], shared_intrinsics: bool = False) -> ColmapModel:
    """Build a PINHOLE COLMAP model (no points) from cameras."""
    cams: dict[int, tuple[str, int, int, np.ndarray]] = {}
    images = {}
    key_to_id: dict[tuple, int] = {}
    for i, cam in enumerate(cameras, start=1):
        params = np.array([cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]])
        key = (cam.width, cam.height, *np.round(params, 6)) if shared_intrinsics else (i,)
        if key not in key_to_id:
            key_to_id[key] = len(key_to_id) + 1
            cams[key_to_id[key]] = ("PINHOLE", cam.width, cam.height, params)
        images[i] = (cam.name, key_to_id[key], rotmat_to_qvec(cam.R), cam.t.copy())
    return ColmapModel(cams, images)


def load_cameras(model_dir: str | Path, require_pinhole: bool = True) -> list[Camera]:
    return read_model(model_dir).to_cameras(require_pinhole=require_pinhole)


def camera_to_dict(cam: Camera) -> dict:
    return {
        "name": cam.name,
        "K": cam.K.tolist(),
        "R": cam.R.tolist(),
        "t": cam.t.tolist(),
        "width": cam.width,
        "height": cam.height,
    }


def camera_from_dict(d: dict) -> Camera:
    return Camera(d["name"], np.array(d["K"]), np.array(d["R"]), np.array(d["t"]), int(d["width"]), int(d["height"]))


def model_name_to_id(name: str) -> int:
    return _MODEL_IDS[name]
