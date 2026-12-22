"""Scenes from a plain folder of photos (own captures, ETH3D, ...).

Camera poses (e.g. a wrist camera with hand-eye calibration) are optional;
without them the scene must be run under the ``sfm`` protocol. A GT mesh and
GT camera poses (COLMAP model in the GT frame) are optional; without them only
GT-free outputs (certificate statistics, runtime) can be reported.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ..camera import read_model, write_model_txt
from ..io import dump_json, ensure_dir, load_mesh, save_mesh
from ..reconstruct import list_images
from .scene import Scene, load_scene


def prepare_images(
    images: str | Path,
    out: str | Path,
    name: str,
    up: tuple[float, float, float] | None = None,
    eval_threshold: float = 0.01,
    gt_mesh: str | Path | None = None,
    gt_poses: str | Path | None = None,
    poses: str | Path | None = None,
) -> Scene:
    images, out = Path(images), ensure_dir(out)
    names = list_images(images)
    if len(names) < 3:
        raise ValueError(f"need at least 3 images in {images}")
    dst = ensure_dir(out / "images")
    for n in names:
        shutil.copy2(images / n, dst / n)
    if gt_mesh is not None:
        save_mesh(out / "gt" / "mesh.ply", load_mesh(gt_mesh))
    if poses is not None:
        model = read_model(poses)
        model.to_cameras()  # raises unless every camera is a pinhole
        write_model_txt(model, out / "input_poses")
    if gt_poses is not None:
        write_model_txt(read_model(gt_poses), out / "gt" / "poses")
    meta = {
        "name": name,
        "dataset": "images",
        "source": "real",
        "bounded": poses is not None,  # posed captures are robot tabletop scenes
        "up": list(np.asarray(up, dtype=float)) if up is not None else [0.0, 0.0, 1.0],
        "up_known": up is not None,
        "eval_threshold": float(eval_threshold),
        "n_images": len(names),
    }
    dump_json(out / "scene.json", meta)
    return load_scene(out)
