"""Environment check: Python packages, COLMAP (and its CUDA support), GPUs and VRAM, baselines."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
from pathlib import Path

from .config import PipelineConfig
from .profiling import gpu_memory_used_mb

REPO = Path(__file__).resolve().parents[1]


def _gpus() -> list[dict]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        idx, name, total, used = (x.strip() for x in line.split(","))
        gpus.append({"index": idx, "name": name, "total_mb": float(total), "used_mb": float(used)})
    return gpus


def recommend_pm_max_image_size(vram_mb: float) -> int:
    """Conservative PatchMatch image size for the available VRAM (geometric consistency on)."""
    if vram_mb >= 20_000:
        return 2000
    if vram_mb >= 11_000:
        return 1600
    if vram_mb >= 7_500:
        return 1200
    return 800


def run_doctor(cfg: PipelineConfig) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    for mod in ("numpy", "scipy", "open3d", "trimesh", "PIL", "psutil", "matplotlib"):
        try:
            m = importlib.import_module(mod)
            checks.append((f"python: {mod}", True, getattr(m, "__version__", "")))
        except ImportError as exc:
            checks.append((f"python: {mod}", False, str(exc)))
    try:
        m = importlib.import_module("mujoco")
        checks.append(("python: mujoco (physics lift test, optional)", True, m.__version__))
    except ImportError:
        checks.append(("python: mujoco (physics lift test, optional)", False, "pip install mujoco"))

    colmap = shutil.which(cfg.colmap.binary)
    if colmap is None:
        checks.append(("colmap", False, f"{cfg.colmap.binary!r} not on PATH"))
    else:
        out = subprocess.run([colmap, "-h"], capture_output=True, text=True).stdout
        first = out.strip().splitlines()[0] if out.strip() else "unknown version"
        cuda = "with CUDA" in out
        checks.append(("colmap", True, first))
        checks.append(
            (
                "colmap CUDA build (needed for PatchMatch stereo)",
                cuda,
                "ok" if cuda else "this COLMAP was built without CUDA; patch_match_stereo will fail",
            )
        )

        if "delaunay" in cfg.methods:
            # without CGAL the command only prints an error; with it, -h lists the meshing options
            h = subprocess.run([colmap, "delaunay_mesher", "-h"], capture_output=True, text=True)
            cgal = "DelaunayMeshing" in h.stdout + h.stderr
            checks.append(("colmap CGAL build (needed for the Delaunay baseline)", cgal, "ok" if cgal else "missing"))

    gpus = _gpus()
    if not gpus:
        checks.append(("NVIDIA GPU", False, "nvidia-smi not found or no GPU visible"))
    for g in gpus:
        free = g["total_mb"] - g["used_mb"]
        rec = recommend_pm_max_image_size(free)
        note = f"{g['name']}: {free:.0f}/{g['total_mb']:.0f} MiB free; suggested colmap.pm_max_image_size <= {rec}"
        if cfg.colmap.pm_max_image_size > rec:
            note += f" (config has {cfg.colmap.pm_max_image_size})"
        checks.append((f"GPU {g['index']}", True, note))
    if gpus and gpu_memory_used_mb(cfg.colmap.gpu_index) is None:
        checks.append(("GPU memory monitor", False, f"cannot query gpu_index={cfg.colmap.gpu_index}"))

    for name, env, default in (
        ("2dgs", "CANDOR_2DGS_ROOT", "2d-gaussian-splatting"),
        ("sugar", "CANDOR_SUGAR_ROOT", "SuGaR"),
        ("triposr", "CANDOR_TRIPOSR_ROOT", "TripoSR"),
        ("bayesrays", "CANDOR_BAYESRAYS_ROOT", "BayesRays"),
        ("vggt", "CANDOR_VGGT_ROOT", "vggt"),
    ):
        if name not in (*cfg.methods, *cfg.eval.external_confidences):
            continue
        root = Path(os.environ.get(env, REPO / "baselines" / "repos" / default))
        checks.append(
            (
                f"baseline {name}",
                root.is_dir(),
                str(root)
                if root.is_dir()
                else f"missing {root}; run scripts/baselines/install_baselines.sh or set {env}",
            )
        )
    return checks
