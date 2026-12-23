"""External baselines run through their official code (see ``baselines/SETUP.md``).

Each baseline is a shell script in ``scripts/baselines/`` called as::

    run_<name>.sh DATA_DIR OUT_DIR

``DATA_DIR`` is a standard COLMAP dataset (``images/`` and ``sparse/0``) built
from the *shared* undistorted images and SfM model, so every method sees the
same pixels and the same poses. The script must leave a triangle mesh at
``OUT_DIR/raw_mesh.ply`` (or ``.obj``); this wrapper loads it, checks it and
writes ``OUT_DIR/mesh.ply``.

TripoSR is a single-image generative model whose output lives in its own
canonical frame. It is placed in the scene against the shared SfM points: scale
from the ratio of the RMS spreads, then rigid ICP (method inputs only; never
against the GT mesh). It is a negative control and excluded from headline numbers.
"""

from __future__ import annotations

import itertools
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..camera import read_model, write_model_txt
from ..config import PipelineConfig
from ..geometry import TriMesh
from ..io import dump_json, ensure_dir, load_image, load_mesh, save_image, save_mesh
from .base import Method, MethodInput, register

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "baselines"


def prepare_colmap_dataset(inp: MethodInput) -> Path:
    """OUT/data/{images -> shared undistorted images, sparse/0 = shared model}."""
    data = ensure_dir(inp.out_dir / "data")
    link = data / "images"
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        shutil.rmtree(link)
    link.symlink_to(inp.images_dir.resolve(), target_is_directory=True)
    write_model_txt(read_model(inp.sparse_dir), data / "sparse" / "0")
    return data


def run_script(name: str, data: Path, out_dir: Path, env: dict[str, str] | None = None) -> None:
    script = SCRIPTS / f"run_{name}.sh"
    if not script.is_file():
        raise FileNotFoundError(script)
    with open(out_dir / f"{name}.log", "w") as log:
        proc = subprocess.run(
            ["bash", str(script), str(data), str(out_dir)],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, **(env or {})},
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} failed (exit {proc.returncode}); see {out_dir / f'{name}.log'}")


def gpu_env(cfg: PipelineConfig) -> dict[str, str]:
    return {"CANDOR_GPU": cfg.colmap.gpu_index.split(",")[0]}


def find_raw_mesh(out_dir: Path) -> TriMesh:
    for cand in ("raw_mesh.ply", "raw_mesh.obj"):
        if (out_dir / cand).is_file():
            return load_mesh(out_dir / cand)
    raise FileNotFoundError(f"baseline script left no raw_mesh.ply/.obj in {out_dir}")


class ScriptMethod(Method):
    script = ""

    def env(self, inp: MethodInput) -> dict[str, str]:
        return gpu_env(self.cfg)

    def run(self, inp: MethodInput) -> dict:
        data = prepare_colmap_dataset(inp)
        run_script(self.script, data, inp.out_dir, self.env(inp))
        mesh = find_raw_mesh(inp.out_dir)
        save_mesh(inp.out_dir / "mesh.ply", mesh)
        return {"n_faces": int(mesh.n_faces)}


@register
class TwoDGS(ScriptMethod):
    name = "2dgs"
    role = "baseline"
    script = "2dgs"

    def env(self, inp: MethodInput) -> dict[str, str]:
        # As 2DGS documents: median depth (1) and bounded meshing for tabletops, mean depth (0) and
        # unbounded meshing for rooms. Bounded meshing drops everything beyond twice the smallest
        # camera distance, which is about 1 m in a room.
        return {
            **super().env(inp),
            "CANDOR_2DGS_DEPTH_RATIO": "1" if inp.bounded else "0",
            "CANDOR_2DGS_UNBOUNDED": "0" if inp.bounded else "1",
        }


@register
class SuGaR(ScriptMethod):
    name = "sugar"
    role = "baseline"
    script = "sugar"


# --------------------------------------------------------------------------- TripoSR (negative control)


def _cube_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map coordinate axes onto coordinate axes."""
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            R[np.arange(3), perm] = signs
            if np.linalg.det(R) > 0:
                rots.append(R)
    return rots


def align_scaled_icp(src: np.ndarray, dst: np.ndarray, max_iter: int = 60) -> tuple[np.ndarray, dict]:
    """Similarity transform taking ``src`` points onto ``dst`` (24 rotation hypotheses + ICP).

    The scale is the ratio of the two RMS spreads and stays fixed: ICP that may also change the
    scale shrinks ``src`` towards a point, where every point has a near neighbour in ``dst``.
    """
    import open3d as o3d

    reg = o3d.pipelines.registration
    cs, cd = src.mean(0), dst.mean(0)
    ss = np.sqrt(((src - cs) ** 2).sum(1).mean())
    sd = np.sqrt(((dst - cd) ** 2).sum(1).mean())
    p_src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src))
    p_dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(dst))
    best_T, best = np.eye(4), {"fitness": -1.0, "rmse": np.inf}
    for R in _cube_rotations():
        T0 = np.eye(4)
        T0[:3, :3] = (sd / ss) * R
        T0[:3, 3] = cd - T0[:3, :3] @ cs
        res = reg.registration_icp(
            p_src,
            p_dst,
            0.2 * sd,
            T0,
            reg.TransformationEstimationPointToPoint(with_scaling=False),
            reg.ICPConvergenceCriteria(max_iteration=max_iter),
        )
        if (res.fitness, -res.inlier_rmse) > (best["fitness"], -best["rmse"]):
            best_T = np.asarray(res.transformation)
            best = {"fitness": float(res.fitness), "rmse": float(res.inlier_rmse)}
    return best_T, best


@register
class TripoSR(Method):
    name = "triposr"
    role = "negative_control"

    def run(self, inp: MethodInput) -> dict:
        model = read_model(inp.sparse_dir)
        cams = model.to_cameras()
        cam = cams[len(cams) // 2]
        data = ensure_dir(inp.out_dir / "data")
        save_image(data / "input.png", load_image(inp.images_dir / cam.name))
        run_script("triposr", data, inp.out_dir, gpu_env(self.cfg))
        raw = find_raw_mesh(inp.out_dir)
        pts = model.points_xyz
        if len(pts) < 50:
            raise RuntimeError("too few SfM points to place the TripoSR mesh")
        uv, z = cam.project(pts)
        seen = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        target = pts[seen] if seen.sum() >= 50 else pts
        src, _ = raw.sample(20_000, np.random.default_rng(0))
        T, info = align_scaled_icp(src, target)
        mesh = raw.transformed(T)
        save_mesh(inp.out_dir / "mesh.ply", mesh)
        dump_json(
            inp.out_dir / "alignment.json",
            {**info, "T": T, "input_image": cam.name, "reference": "SfM points seen in the input image"},
        )
        return {"n_faces": int(mesh.n_faces), "alignment": info}
