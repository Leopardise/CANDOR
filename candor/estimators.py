"""Published confidence estimators, run through their official code on the shared inputs.

These answer "why not use an existing confidence?" with the same images, the
same poses and the same mesh faces as the certificate:

bayesrays  Bayes' Rays (Goli et al., CVPR 2024): post-hoc Laplace uncertainty of
           a NeRF (nerfacto) trained on the shared images and poses, read out at
           every face centre.
vggt       the per-pixel depth confidence of VGGT (Wang et al., CVPR 2025), a
           learned feed-forward reconstruction model, averaged over the views
           that see the face.

Each runs as ``scripts/baselines/run_<name>.sh DATA OUT`` in its own Python
environment and leaves plain arrays in ``OUT``; the functions below turn those
into one score per face. No estimator sees ground truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .camera import Camera
from .certificate import depth_lookup
from .config import CertificateConfig
from .geometry import TriMesh, unit
from .io import dump_json, ensure_dir
from .raycast import RayCaster

EXTERNAL = ("bayesrays", "vggt")
# Range of log10 uncertainty that Bayes' Rays itself uses for rendering (output_uncertainty.py).
BAYESRAYS_LOG_RANGE = (-3.0, 6.0)


# --------------------------------------------------------------------------- Bayes' Rays


def nerf_normalization(cameras: list[Camera]) -> tuple[np.ndarray, float]:
    """(offset, scale): x_nerf = (x - offset) * scale puts the cameras in [-1, 1]^3 (Nerfstudio's default)."""
    c = np.array([cam.center for cam in cameras])
    offset = c.mean(axis=0)
    return offset, float(1.0 / max(np.abs(c - offset).max(), 1e-9))


def write_nerfstudio_dataset(cameras: list[Camera], images_dir: Path, out: Path) -> Path:
    """``transforms.json`` with already normalised poses, so that Nerfstudio applies no further transform."""
    offset, scale = nerf_normalization(cameras)
    frames = []
    for cam in cameras:
        c2w = np.eye(4)
        c2w[:3, :3] = cam.R.T @ np.diag([1.0, -1.0, -1.0])  # OpenCV -> OpenGL camera axes
        c2w[:3, 3] = (cam.center - offset) * scale
        frames.append(
            {
                "file_path": str((Path(images_dir) / cam.name).resolve()),
                "transform_matrix": c2w.tolist(),
                "fl_x": cam.K[0, 0],
                "fl_y": cam.K[1, 1],
                "cx": cam.K[0, 2],
                "cy": cam.K[1, 2],
                "w": cam.width,
                "h": cam.height,
            }
        )
    path = ensure_dir(out) / "transforms.json"
    dump_json(path, {"camera_model": "OPENCV", "frames": frames})
    return path


def bayesrays_queries(mesh: TriMesh, cameras: list[Camera]) -> np.ndarray:
    offset, scale = nerf_normalization(cameras)
    return ((mesh.face_centers() - offset) * scale).astype(np.float32)


def bayesrays_scores(log_uncertainty: np.ndarray) -> np.ndarray:
    lo, hi = BAYESRAYS_LOG_RANGE
    return 1.0 - (np.clip(np.asarray(log_uncertainty, dtype=np.float64), lo, hi) - lo) / (hi - lo)


# --------------------------------------------------------------------------- VGGT


def vggt_scores(
    mesh: TriMesh, cameras: list[Camera], conf_dir: Path, spacing: float, cfg: CertificateConfig, step: int = 2
) -> np.ndarray:
    """Mean VGGT depth confidence over the views that see a face (0 if none does).

    Visibility is the mesh's own z-buffer, with the certificate's depth
    tolerance. VGGT's confidence c >= 1 is mapped to [0, 1) by 1 - 1/c.
    """
    caster = RayCaster(mesh)
    centers, normals = mesh.face_centers(), mesh.face_normals()
    total, n = np.zeros(mesh.n_faces), np.zeros(mesh.n_faces)
    for cam in cameras:
        path = Path(conf_dir) / f"{cam.name}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"VGGT confidence missing for image {cam.name}")
        conf = np.load(path).astype(np.float64)
        uv, z = cam.project(centers)
        facing = (normals * unit(cam.center[None] - centers)).sum(axis=1) > cfg.front_dot_min
        ok = facing & (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        idx = np.where(ok)[0]
        depth, _ = caster.render_depth(cam, step=step)
        d = depth_lookup(depth, cam, uv[idx])
        tol = np.maximum(cfg.depth_rel_tol * z[idx], cfg.depth_spacing_tol * spacing)
        idx = idx[(d > 0) & (np.abs(d - z[idx]) <= tol)]
        total[idx] += 1.0 - 1.0 / np.maximum(depth_lookup(conf, cam, uv[idx]), 1.0)
        n[idx] += 1
    return total / np.maximum(n, 1)
