"""Camera loading from COLMAP / synthetic poses."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Camera:
    name: str
    K: np.ndarray  # 3x3
    R: np.ndarray  # world-to-camera 3x3
    t: np.ndarray  # world-to-camera 3
    width: int
    height: int

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def world_to_cam(self, X: np.ndarray) -> np.ndarray:
        return (self.R @ X.T).T + self.t

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (uv, depth, valid_front)."""
        Xc = self.world_to_cam(X)
        z = Xc[:, 2]
        front = z > 1e-6
        u = np.full(len(X), np.nan)
        v = np.full(len(X), np.nan)
        u[front] = self.K[0, 0] * (Xc[front, 0] / z[front]) + self.K[0, 2]
        v[front] = self.K[1, 1] * (Xc[front, 1] / z[front]) + self.K[1, 2]
        return np.stack([u, v], axis=1), z, front


def _qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """COLMAP quaternion (w,x,y,z) to rotation matrix."""
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def load_colmap_cameras_txt(sparse_dir: Path) -> list[Camera]:
    """Parse cameras.txt + images.txt (no pycolmap)."""
    cam_models: dict[int, tuple] = {}
    with open(sparse_dir / "cameras.txt") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            cid = int(toks[0])
            model = toks[1]
            width, height = int(toks[2]), int(toks[3])
            params = np.asarray(list(map(float, toks[4:])), dtype=np.float64)
            cam_models[cid] = (model, width, height, params)

    def K_from(model: str, width: int, height: int, params: np.ndarray) -> np.ndarray:
        if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
            f, cx, cy = params[0], params[1], params[2]
            return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
        if model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        f = float(params[0])
        return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], dtype=np.float64)

    cams: list[Camera] = []
    with open(sparse_dir / "images.txt") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    # images.txt: two lines per image
    i = 0
    while i < len(lines):
        toks = lines[i].split()
        if len(toks) < 10:
            i += 1
            continue
        qw, qx, qy, qz = map(float, toks[1:5])
        tx, ty, tz = map(float, toks[5:8])
        cam_id = int(toks[8])
        name = toks[9]
        model, width, height, params = cam_models[cam_id]
        R = _qvec_to_rotmat(np.array([qw, qx, qy, qz], dtype=np.float64))
        tvec = np.array([tx, ty, tz], dtype=np.float64)
        cams.append(
            Camera(
                name=name,
                K=K_from(model, width, height, params),
                R=R,
                t=tvec,
                width=width,
                height=height,
            )
        )
        i += 2  # skip points2D line
    if not cams:
        raise RuntimeError(f"no cameras parsed from {sparse_dir}/images.txt")
    return cams


def load_colmap_cameras(sparse_dir: Path | str) -> list[Camera]:
    sparse_dir = Path(sparse_dir)
    try:
        import pycolmap
    except ImportError:
        return load_colmap_cameras_txt(sparse_dir)

    recon = pycolmap.Reconstruction(str(sparse_dir))
    cams: list[Camera] = []
    for im in recon.images.values():
        cam = recon.cameras[im.camera_id]
        # Intrinsics as pinhole approx (COLMAP models vary).
        if hasattr(cam, "calibration_matrix"):
            K = np.asarray(cam.calibration_matrix(), dtype=np.float64)
        else:
            params = np.asarray(cam.params, dtype=np.float64)
            # SIMPLE_PINHOLE / SIMPLE_RADIAL: f, cx, cy, ...
            if cam.model.name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
                f, cx, cy = params[0], params[1], params[2]
                K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
            elif cam.model.name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            else:
                f = float(params[0])
                cx, cy = cam.width / 2.0, cam.height / 2.0
                K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)

        pose = im.cam_from_world()
        R = np.asarray(pose.rotation.matrix(), dtype=np.float64)
        t = np.asarray(pose.translation, dtype=np.float64).reshape(3)
        cams.append(
            Camera(
                name=im.name,
                K=K,
                R=R,
                t=t,
                width=int(cam.width),
                height=int(cam.height),
            )
        )
    return cams


def make_orbit_cameras(
    center: np.ndarray,
    radius: float,
    up: np.ndarray,
    n: int = 24,
    yaw_span_deg: float = 360.0,
    pitch_deg: float = 15.0,
    width: int = 640,
    height: int = 480,
    fov_deg: float = 50.0,
    seed_name: str = "cam",
) -> list[Camera]:
    """Synthetic look-at cameras on a partial/full orbit."""
    up = np.asarray(up, dtype=np.float64)
    up = up / (np.linalg.norm(up) + 1e-12)
    # Build orthonormal frame.
    tmp = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    right0 = np.cross(up, tmp)
    right0 /= np.linalg.norm(right0) + 1e-12
    fwd0 = np.cross(right0, up)
    fwd0 /= np.linalg.norm(fwd0) + 1e-12

    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) / 2.0)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
    pitch = np.deg2rad(pitch_deg)
    cams: list[Camera] = []
    for i in range(n):
        yaw = np.deg2rad(yaw_span_deg) * (i / max(n, 1))
        # Camera position relative to object center.
        dir_h = np.cos(yaw) * fwd0 + np.sin(yaw) * right0
        eye = center + radius * (np.cos(pitch) * dir_h + np.sin(pitch) * up)
        # World-to-camera: +Z forward toward center, +Y down-ish OpenCV.
        forward = center - eye
        forward /= np.linalg.norm(forward) + 1e-12
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-8:
            right = right0.copy()
        right /= np.linalg.norm(right) + 1e-12
        true_up = np.cross(right, forward)
        true_up /= np.linalg.norm(true_up) + 1e-12
        # OpenCV: x right, y down, z forward
        R = np.stack([right, -true_up, forward], axis=0)
        t = -R @ eye
        cams.append(
            Camera(
                name=f"{seed_name}_{i:03d}",
                K=K.copy(),
                R=R,
                t=t,
                width=width,
                height=height,
            )
        )
    return cams


def cameras_to_dict(cams: list[Camera]) -> list[dict]:
    return [
        {
            "name": c.name,
            "K": c.K.tolist(),
            "R": c.R.tolist(),
            "t": c.t.tolist(),
            "width": c.width,
            "height": c.height,
            "center": c.center.tolist(),
        }
        for c in cams
    ]


def cameras_from_dict(items: list[dict]) -> list[Camera]:
    out: list[Camera] = []
    for d in items:
        out.append(
            Camera(
                name=d["name"],
                K=np.asarray(d["K"], dtype=np.float64),
                R=np.asarray(d["R"], dtype=np.float64),
                t=np.asarray(d["t"], dtype=np.float64),
                width=int(d["width"]),
                height=int(d["height"]),
            )
        )
    return out
