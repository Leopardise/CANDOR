"""GraspNet-1Billion: real RGB images of cluttered tabletops with millimetre-scale object ground truth.

Each scene has 256 RealSense views along a robot-arm trajectory, calibrated
camera poses, and the 6D pose of every scanned object model. The GT mesh is the
posed object models on the table plane. Conventions follow the official
graspnetAPI (``generate_scene_model(align=True)`` and ``create_table_points``):
the table frame has z up, and the table top is the 1 m x 1 m square at z = 0.
Depth images are never read.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..camera import qvec_to_rotmat
from ..geometry import TriMesh, merge_meshes
from ..io import load_image, load_mesh
from .meshes import camera_from_c2w
from .scene import Scene, write_scene
from .synthetic import ground_mesh

EVAL_THRESHOLD = 0.005


def read_annotation(path: Path) -> list[tuple[int, np.ndarray]]:
    """(object id, 4x4 object-to-camera pose) of every object in one annotated frame."""
    out = []
    for obj in ET.parse(path).getroot():
        T = np.eye(4)
        T[:3, :3] = qvec_to_rotmat(np.array(obj.findtext("ori_in_world").split(), dtype=np.float64))  # w x y z
        T[:3, 3] = np.array(obj.findtext("pos_in_world").split(), dtype=np.float64)
        out.append((int(obj.findtext("obj_id")), T))
    return out


def prepare_graspnet(
    root: str | Path, scene: str, out: str | Path, frame_step: int = 4, max_side: int = 1280, camera: str = "realsense"
) -> Scene:
    root = Path(root)
    src = root / "scenes" / scene / camera
    to_table = np.load(src / "cam0_wrt_table.npy")
    poses = np.load(src / "camera_poses.npy")  # camera i -> camera 0
    K = np.load(src / "camK.npy")
    meshes: list[TriMesh] = [ground_mesh(1.0, 40)]
    labels = [np.zeros(meshes[0].n_faces, dtype=np.int64)]
    kinds = ["table"]
    for obj_id, T in read_annotation(src / "annotations" / "0000.xml"):
        model = load_mesh(root / "models" / f"{obj_id:03d}" / "nontextured.ply")
        meshes.append(TriMesh(model.vertices, model.faces).transformed(to_table @ poses[0] @ T))
        labels.append(np.full(model.n_faces, len(kinds), dtype=np.int64))
        kinds.append(f"object_{obj_id:03d}")

    def frames():
        for i in range(0, len(poses), frame_step):
            rgb = load_image(src / "rgb" / f"{i:04d}.png")
            yield camera_from_c2w(f"{i:04d}", K, to_table @ poses[i], rgb.shape[1], rgb.shape[0]), rgb

    return write_scene(
        out,
        scene,
        "graspnet",
        frames(),
        merge_meshes(meshes),
        np.array([0.0, 0.0, 1.0]),
        EVAL_THRESHOLD,
        source="real",
        max_side=max_side,
        face_labels=np.concatenate(labels),
        extra={"bounded": True, "label_kinds": kinds, "frame_step": frame_step},
    )
