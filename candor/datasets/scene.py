"""The on-disk scene format shared by every dataset.

::

    <scene>/
      scene.json        name, dataset, up, eval_threshold, source, objects, ...
      images/           RGB inputs                       (methods)
      input_poses/      COLMAP text model of the inputs  (methods, known_poses protocol only)
      gt/mesh.ply       ground-truth surface             (evaluation only)
      gt/poses/         COLMAP text model of GT cameras  (evaluation only)
      gt/face_labels.npy  object id of each GT face, 0 = support surface (labelled tabletop scenes only)
      work/             everything the pipeline writes (work_<tag>/ for variants)

Methods receive a :class:`candor.methods.base.MethodInput`, which is built from
``images/`` and the shared SfM output only; nothing under ``gt/`` is reachable
from it. ``up`` (gravity) is treated as a sensor input: it is known on a robot
and is used only to prefer top-down grasp approaches.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..camera import Camera, load_cameras, model_from_cameras, write_model_txt
from ..geometry import TriMesh
from ..io import dump_json, ensure_dir, load_json, load_mesh, save_image, save_mesh


@dataclass
class Scene:
    root: Path
    meta: dict
    tag: str = ""  # variant of the run, e.g. another pose protocol

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def input_poses_dir(self) -> Path:
        return self.root / "input_poses"

    @property
    def gt_mesh_path(self) -> Path:
        return self.root / "gt" / "mesh.ply"

    @property
    def gt_poses_dir(self) -> Path:
        return self.root / "gt" / "poses"

    @property
    def work_dir(self) -> Path:
        return self.root / (f"work_{self.tag}" if self.tag else "work")

    @property
    def up(self) -> np.ndarray:
        return np.asarray(self.meta.get("up", [0.0, 0.0, 1.0]), dtype=np.float64)

    @property
    def bounded(self) -> bool:
        """Tabletop scene rather than a room."""
        return bool(self.meta.get("bounded", False))

    @property
    def eval_threshold(self) -> float:
        return float(self.meta["eval_threshold"])

    @property
    def objects(self) -> list[dict]:
        return list(self.meta.get("objects", []))

    @property
    def has_gt(self) -> bool:
        return self.gt_mesh_path.is_file()

    @property
    def has_input_poses(self) -> bool:
        return (self.input_poses_dir / "images.txt").is_file()

    def gt_mesh(self) -> TriMesh:
        return load_mesh(self.gt_mesh_path)

    def gt_face_labels(self) -> np.ndarray | None:
        path = self.root / "gt" / "face_labels.npy"
        return np.load(path) if path.is_file() else None

    def gt_cameras(self) -> list[Camera]:
        return load_cameras(self.gt_poses_dir)

    def input_cameras(self) -> list[Camera]:
        return load_cameras(self.input_poses_dir)


def load_scene(path: str | Path, tag: str = "") -> Scene:
    root = Path(path)
    meta_path = root / "scene.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"not a scene directory (no scene.json): {root}")
    return Scene(root, load_json(meta_path), tag)


def find_scenes(root: str | Path, names: Iterable[str] | None = None, tag: str = "") -> list[Scene]:
    """Scenes under ``root`` (directories containing scene.json), optionally filtered by name."""
    root = Path(root)
    if (root / "scene.json").is_file():
        scenes = [load_scene(root, tag)]
    else:
        scenes = [load_scene(p.parent, tag) for p in sorted(root.glob("*/scene.json"))]
    if names is not None:
        wanted = list(names)
        by_name = {s.name: s for s in scenes}
        missing = [n for n in wanted if n not in by_name]
        if missing:
            raise FileNotFoundError(f"scenes not found under {root}: {missing[:5]}")
        scenes = [by_name[n] for n in wanted]
    return scenes


def read_split(path: str | Path) -> list[str]:
    """Scene names from a split file (one per line, '#' comments allowed)."""
    names = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.append(line)
    return names


def _resize(rgb: np.ndarray, cam: Camera, max_side: int) -> tuple[np.ndarray, Camera]:
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if max_side <= 0 or s >= 1.0:
        return rgb, cam
    nw, nh = round(w * s), round(h * s)
    out = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS))
    return out, cam.scaled(nw / w, nh / h)


def write_scene(
    root: str | Path,
    name: str,
    dataset: str,
    frames: Iterable[tuple[Camera, np.ndarray]],
    gt_mesh: TriMesh | None,
    up: np.ndarray,
    eval_threshold: float,
    source: str,
    max_side: int = 0,
    image_ext: str = ".png",
    face_labels: np.ndarray | None = None,
    extra: dict | None = None,
) -> Scene:
    """Write a scene. ``frames`` yields (camera, RGB uint8 image); camera names are replaced."""
    root = ensure_dir(root)
    images = ensure_dir(root / "images")
    cams: list[Camera] = []
    for i, (cam, rgb) in enumerate(frames):
        rgb, cam = _resize(np.asarray(rgb), cam, max_side)
        if rgb.shape[:2] != (cam.height, cam.width):
            raise ValueError(f"frame {i}: image {rgb.shape[:2]} does not match camera {(cam.height, cam.width)}")
        fname = f"{i:05d}{image_ext}"
        save_image(images / fname, rgb)
        cams.append(Camera(fname, cam.K, cam.R, cam.t, cam.width, cam.height))
    if len(cams) < 3:
        raise ValueError(f"scene {name}: only {len(cams)} frames")
    model = model_from_cameras(cams, shared_intrinsics=True)
    write_model_txt(model, root / "input_poses")
    if gt_mesh is not None:
        save_mesh(root / "gt" / "mesh.ply", gt_mesh)
        write_model_txt(model, root / "gt" / "poses")
    if face_labels is not None:
        np.save(root / "gt" / "face_labels.npy", np.asarray(face_labels, dtype=np.int32))
    meta = {
        "name": name,
        "dataset": dataset,
        "source": source,  # "rendered" (from the GT mesh) or "real" (captured frames)
        "up": [float(x) for x in np.asarray(up, dtype=np.float64) / np.linalg.norm(up)],
        "eval_threshold": float(eval_threshold),
        "n_images": len(cams),
        "image_size": [cams[0].width, cams[0].height],
        **(extra or {}),
    }
    dump_json(root / "scene.json", meta)
    return Scene(root, meta)
