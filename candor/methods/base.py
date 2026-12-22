"""Method interface and registry.

Every method reconstructs a triangle mesh from the same inputs: the undistorted
RGB images and camera poses produced by the shared SfM stage (and, for
CANDOR, the shared PatchMatch MVS workspace computed from those images). A
:class:`MethodInput` deliberately has no handle on the scene's ``gt/`` folder.

Roles:
  ``ours``              CANDOR (classical MVS + Poisson; certified and split in the certify stage)
  ``baseline``          reconstruction baselines (COLMAP Delaunay, 2DGS, SuGaR)
  ``negative_control``  single-image generative fill-in (TripoSR); reported but
                        excluded from every headline aggregate
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import PipelineConfig

ROLES = ("ours", "baseline", "negative_control")


@dataclass(frozen=True)
class MethodInput:
    scene_name: str
    images_dir: Path  # undistorted images (shared)
    sparse_dir: Path  # undistorted PINHOLE COLMAP model (shared), with SfM-triangulated points
    dense_dir: Path  # shared COLMAP dense workspace (fused.ply, depth maps)
    out_dir: Path
    gravity_up: np.ndarray
    bounded: bool  # tabletop scene (True) or room (False); selects 2DGS's documented depth mode
    cfg: PipelineConfig


class Method:
    name: str = ""
    role: str = "baseline"

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def run(self, inp: MethodInput) -> dict:
        """Write ``inp.out_dir / 'mesh.ply'`` and return metadata for method.json."""
        raise NotImplementedError


REGISTRY: dict[str, type[Method]] = {}


def register(cls: type[Method]) -> type[Method]:
    if cls.role not in ROLES:
        raise ValueError(f"{cls.__name__}: unknown role {cls.role!r}")
    REGISTRY[cls.name] = cls
    return cls


def get_method(name: str, cfg: PipelineConfig) -> Method:
    from . import candor_method, delaunay, external  # noqa: F401  (populate the registry)

    if name not in REGISTRY:
        raise KeyError(f"unknown method {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](cfg)


def method_role(name: str) -> str:
    from . import candor_method, delaunay, external  # noqa: F401

    return REGISTRY[name].role if name in REGISTRY else "baseline"


def mesh_path(out_dir: Path) -> Path:
    return Path(out_dir) / "mesh.ply"
