"""Synthetic tabletop scenes with exact ground truth and simulatable objects.

Each scene is a textured ground plane with 3-6 graspable convex primitives
(boxes, upright and lying cylinders, spheres, and a thin upright plate, which
stresses Poisson's smoothing of thin structures). Cameras cover only part of
an orbit (``yaw_span_deg`` < 360), so the back sides of objects are never seen:
exactly the regions where a watertight reconstruction must invent surface.

RGB images are rendered from the GT mesh with a view-consistent procedural
texture. Methods see only these images (plus the camera poses under the
``known_poses`` protocol); the analytic primitives are kept in ``scene.json``
for the MuJoCo lift test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from ..camera import orbit_cameras
from ..geometry import TriMesh, merge_meshes, rotation_between
from ..raycast import RayCaster
from ..render import ProceduralTexture, Shading, render_rgb
from .scene import Scene, write_scene

KINDS = ("box", "cylinder", "lying_cylinder", "sphere", "plate")


@dataclass
class SyntheticConfig:
    n_objects: tuple[int, int] = (3, 6)
    kinds: tuple[str, ...] = KINDS
    ground_size: float = 0.7
    ground_cells: int = 24
    placement_radius: float = 0.17
    n_views: int = 48
    width: int = 640
    height: int = 480
    fov_deg: float = 55.0
    orbit_radius: tuple[float, float] = (0.42, 0.50)
    pitch_deg: tuple[float, float] = (25.0, 50.0)
    yaw_span_deg: float = 240.0
    look_at_height: float = 0.04
    supersample: int = 2
    noise_std: float = 2.0
    eval_threshold: float = 0.005


def _yaw(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _primitive(kind: str, rng: np.random.Generator) -> tuple[trimesh.Trimesh, dict, float]:
    """Mesh centred at the origin, MuJoCo spec (without pose), and resting half-height."""
    if kind == "box":
        e = np.array([rng.uniform(0.03, 0.065), rng.uniform(0.03, 0.065), rng.uniform(0.03, 0.10)])
        return trimesh.creation.box(extents=e), {"type": "box", "size": (e / 2).tolist()}, e[2] / 2
    if kind == "plate":  # thin upright plate, graspable across its thickness
        e = np.array([rng.uniform(0.005, 0.010), rng.uniform(0.06, 0.12), rng.uniform(0.06, 0.10)])
        return trimesh.creation.box(extents=e), {"type": "box", "size": (e / 2).tolist()}, e[2] / 2
    if kind == "cylinder":
        r, h = rng.uniform(0.015, 0.032), rng.uniform(0.04, 0.12)
        mesh = trimesh.creation.cylinder(radius=r, height=h, sections=64)
        return mesh, {"type": "cylinder", "size": [r, h / 2]}, h / 2
    if kind == "lying_cylinder":
        r, h = rng.uniform(0.015, 0.03), rng.uniform(0.08, 0.16)
        m = trimesh.creation.cylinder(radius=r, height=h, sections=64)
        return m, {"type": "cylinder", "size": [r, h / 2], "lying": True}, r
    if kind == "sphere":
        r = rng.uniform(0.02, 0.034)
        return trimesh.creation.icosphere(subdivisions=4, radius=r), {"type": "sphere", "size": [r]}, r
    raise ValueError(f"unknown primitive {kind!r}")


def ground_mesh(size: float, cells: int) -> TriMesh:
    xs = np.linspace(-size / 2, size / 2, cells + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    verts = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    idx = np.arange(X.size).reshape(cells + 1, cells + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return TriMesh(verts, faces)


def make_layout(seed: int, cfg: SyntheticConfig) -> tuple[TriMesh, np.ndarray, list[dict]]:
    """GT mesh (z-up, ground at z=0), per-face labels, and object specs."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(cfg.n_objects[0], cfg.n_objects[1] + 1))
    kinds = list(rng.choice(cfg.kinds, size=n, replace=True))
    if "plate" in cfg.kinds and "plate" not in kinds:
        kinds[0] = "plate"  # every scene contains one thin structure
    meshes = [ground_mesh(cfg.ground_size, cfg.ground_cells)]
    labels = [np.zeros(meshes[0].n_faces, dtype=np.int64)]
    objects: list[dict] = [{"type": "plane", "pos": [0.0, 0.0, 0.0]}]
    placed: list[tuple[np.ndarray, float]] = []
    for kind in kinds:
        mesh, spec, half_h = _primitive(kind, rng)
        R = _yaw(rng.uniform(0, 2 * np.pi))
        if spec.pop("lying", False):
            R = R @ rotation_between(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        footprint = 0.5 * np.linalg.norm(mesh.extents[:2]) if kind != "lying_cylinder" else 0.5 * mesh.extents[2]
        for _ in range(500):
            xy = rng.uniform(-cfg.placement_radius, cfg.placement_radius, 2)
            if np.linalg.norm(xy) <= cfg.placement_radius and all(
                np.linalg.norm(xy - p) > footprint + r + 0.02 for p, r in placed
            ):
                break
        else:
            continue  # no room left for this object
        placed.append((xy, footprint))
        pos = np.array([xy[0], xy[1], half_h])
        v = np.asarray(mesh.vertices) @ R.T + pos
        meshes.append(TriMesh(v, np.asarray(mesh.faces)))
        labels.append(np.full(len(mesh.faces), len(objects), dtype=np.int64))  # index into ``objects``
        objects.append({**spec, "kind": kind, "pos": pos.tolist(), "R": R.tolist()})
    return merge_meshes(meshes), np.concatenate(labels), objects


def make_scene(root, name: str, seed: int, cfg: SyntheticConfig | None = None) -> Scene:
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(seed + 1_000_003)
    gt, labels, objects = make_layout(seed, cfg)
    cams = orbit_cameras(
        center=np.array([0.0, 0.0, cfg.look_at_height]),
        radius=float(rng.uniform(*cfg.orbit_radius)),
        up=np.array([0.0, 0.0, 1.0]),
        n=cfg.n_views,
        width=cfg.width,
        height=cfg.height,
        fov_deg=cfg.fov_deg,
        yaw_span_deg=cfg.yaw_span_deg,
        pitch_deg=cfg.pitch_deg,
        yaw_offset_deg=float(rng.uniform(0, 360)),
    )
    caster = RayCaster(gt)
    texture = ProceduralTexture(seed=seed)
    shading = Shading()

    def frames():
        for cam in cams:
            yield cam, render_rgb(caster, cam, texture, labels, shading, cfg.supersample, cfg.noise_std, rng)

    return write_scene(
        root,
        name,
        # coverage variants are datasets of their own, so that their tables never mix
        "synthetic" if cfg.yaw_span_deg == 240.0 else f"synthetic{cfg.yaw_span_deg:.0f}",
        frames(),
        gt,
        up=np.array([0.0, 0.0, 1.0]),
        eval_threshold=cfg.eval_threshold,
        source="rendered",
        face_labels=labels,
        extra={
            "seed": seed,
            "bounded": True,
            "objects": objects,
            "label_kinds": [o.get("kind", "ground") for o in objects],
            "yaw_span_deg": cfg.yaw_span_deg,
        },
    )
