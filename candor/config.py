"""Typed configuration for every pipeline stage.

All tunables live here as dataclasses with documented defaults. A TOML file
(``configs/default.toml``) can override any field; unknown keys are rejected so
typos fail loudly instead of silently falling back to defaults.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib


@dataclass
class ColmapConfig:
    """COLMAP SfM / PatchMatch MVS settings (the classical backbone)."""

    binary: str = "colmap"
    use_gpu: bool = True
    gpu_index: str = "0"  # "0", "0,1" or "-1" (all GPUs)
    sift_max_image_size: int = 1600
    sift_max_num_features: int = 8192
    matcher: str = "exhaustive"  # "exhaustive" (<~300 images) or "sequential" (video)
    sequential_overlap: int = 20
    # PatchMatch stereo. VRAM use grows with pm_max_image_size and the number of
    # source images; lower pm_max_image_size first if the GPU runs out of memory.
    pm_max_image_size: int = 1200
    pm_window_radius: int = 5
    pm_num_iterations: int = 5
    pm_geom_consistency: bool = True
    pm_cache_size_gb: float = 32.0
    fusion_min_num_pixels: int = 3
    fusion_max_reproj_error: float = 2.0
    fusion_max_depth_error: float = 0.01
    fusion_max_normal_error: float = 10.0
    fusion_cache_size_gb: float = 32.0


@dataclass
class PoissonConfig:
    """Screened Poisson meshing of the fused MVS cloud (the visual mesh M_v)."""

    depth: int = 10
    scale: float = 1.1
    linear_fit: bool = False
    # Standard light trimming of the lowest-density vertices. This is part of the
    # unmodified classical baseline, not of the certificate.
    density_trim_quantile: float = 0.02
    min_points: int = 1000
    normal_k: int = 30
    # Open3D's multi-threaded PoissonRecon is non-deterministic and can abort the
    # process ("Failed to close loop"); one thread is reproducible and stable.
    n_threads: int = 1


@dataclass
class CertificateConfig:
    """Per-face certificate (paper Eq. 1).

    ``s_f = clip(w_s*supp + w_d*dens + w_n*nrm - w_e*free, 0, 1)``; a face is
    certified when ``s_f >= threshold``.
    """

    w_support: float = 0.45
    w_density: float = 0.35
    w_normal: float = 0.15
    w_freespace: float = 0.20
    threshold: float = 0.45
    min_support_views: int = 2  # tau_min
    # Hard view gate: a face is certifiable only if >= tau_min views agree with it in
    # depth, so density/normal evidence alone can never certify an unobserved face.
    require_min_views: bool = True
    front_dot_min: float = 0.05  # face must face the camera: n . v > this
    depth_rel_tol: float = 0.01  # depth agreement tolerance, relative to depth
    depth_spacing_tol: float = 2.0  # ... and at least this many cloud spacings
    density_radius_spacings: float = 3.0
    normal_k: int = 8
    zbuffer_downsample: int = 4  # only used when no MVS depth maps are available
    zbuffer_min_filter: int = 1  # half-width (cells) of the z-buffer min filter
    evidence: str = "auto"  # "auto" | "depth_maps" | "cloud"
    max_cameras: int = 0  # 0 = use every camera
    weights_file: str = ""  # optional JSON written by `candor calibrate`

    @property
    def weights(self) -> tuple[float, float, float, float]:
        return (self.w_support, self.w_density, self.w_normal, self.w_freespace)


@dataclass
class SplitConfig:
    """Contact-ready asset split (paper Alg. 2).

    ``collision_mode="subset"`` makes M_c exactly the certified faces of M_v, so
    every collision triangle is observation-supported by construction.
    ``"poisson_trimmed"`` re-meshes certified samples and then trims every vertex
    farther than ``trim_distance_spacings`` cloud spacings from the certified
    surface, so the guarantee holds up to that tolerance. There is deliberately
    no convex-hull fallback: with too little certified surface M_c is empty and
    the split reports ``status="abstain"``.
    """

    collision_mode: str = "subset"
    close_holes_max_faces: int = 0  # 0 disables hole closing (no uncertified faces added)
    poisson_depth: int = 9
    trim_distance_spacings: float = 1.5
    min_certified_faces: int = 50
    dnc_points_per_face: int = 1


@dataclass
class GripperConfig:
    """Parallel-jaw gripper (defaults approximate a Franka Panda hand, metres)."""

    max_width: float = 0.08
    min_width: float = 0.004
    finger_length: float = 0.045  # along the approach direction
    finger_thickness: float = 0.008  # along the closing axis
    finger_width: float = 0.02  # lateral
    palm_depth: float = 0.02
    approach_distance: float = 0.06  # pre-grasp stand-off that must be collision-free
    pad_radius: float = 0.008  # contact patch radius used for certification
    clearance: float = 0.006  # finger opening beyond the object width
    friction: float = 0.5  # Coulomb coefficient (friction-cone half angle = atan(mu))
    collision_grid: float = 0.004


@dataclass
class GraspConfig:
    gripper: GripperConfig = field(default_factory=GripperConfig)
    n_seeds: int = 6000
    n_approaches: int = 8
    max_candidates: int = 1500  # antipodal pairs that get a full collision check
    nms_radius: float = 0.015
    pad_area_tolerance: float = 0.05  # a pad is confident at tau if 95% of its area scores at least tau
    topk: tuple[int, ...] = (1, 5, 10, 25)
    seed: int = 0


@dataclass
class EvalConfig:
    n_samples: int = 200_000
    threshold: float = 0.0  # 0 -> use scene.json eval_threshold
    bbox_margin: float = 0.05  # crop margin, fraction of the GT bbox diagonal
    strict_ratio: float = 0.4  # second, stricter "accurate" label: 2 cm in rooms, 2 mm on tabletops
    support_up_angle_deg: float = 20.0
    accurate_normal_deg: float = 30.0
    observed_min_views: int = 1
    label_max_cameras: int = 100  # GT views used for the "observed" label (evenly subsampled)
    confidence_baselines: tuple[str, ...] = (
        "random",
        "view_count",
        "support_only",
        "cloud_distance",
        "poisson_density",
        "bootstrap_poisson",
    )
    bootstrap_meshes: int = 5
    certificate_ablations: bool = True  # also score cert_without_<term> for each Eq. 1 term
    # Published estimators run through their official code on a GPU (candor/estimators.py)
    external_confidences: tuple[str, ...] = ()  # any of "bayesrays", "vggt"
    seed: int = 0


@dataclass
class PipelineConfig:
    protocol: str = "known_poses"  # "known_poses" | "sfm"
    methods: tuple[str, ...] = ("candor", "delaunay", "2dgs", "sugar")
    physics: bool = False  # MuJoCo lift test of each policy's first grasp per object (synthetic scenes only)
    colmap: ColmapConfig = field(default_factory=ColmapConfig)
    poisson: PoissonConfig = field(default_factory=PoissonConfig)
    certificate: CertificateConfig = field(default_factory=CertificateConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    grasp: GraspConfig = field(default_factory=GraspConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


def _build(cls: type, data: dict[str, Any], where: str) -> Any:
    hints = get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"unknown config key(s) in [{where}]: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint):
            kwargs[key] = _build(hint, value, f"{where}.{key}" if where else key)
        elif isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load a :class:`PipelineConfig`, overriding defaults with a TOML file."""
    if path is None:
        cfg = PipelineConfig()
    else:
        with open(path, "rb") as f:
            cfg = _build(PipelineConfig, tomllib.load(f), "")
    if cfg.certificate.weights_file:
        apply_weights_file(cfg.certificate, cfg.certificate.weights_file)
    return cfg


def apply_weights_file(cert: CertificateConfig, path: str | Path) -> None:
    """Overwrite certificate weights/threshold with a calibration result."""
    data = json.loads(Path(path).read_text())
    w = data["weights"]
    cert.w_support, cert.w_density, cert.w_normal, cert.w_freespace = (
        float(w["support"]),
        float(w["density"]),
        float(w["normal"]),
        float(w["freespace"]),
    )
    cert.threshold = float(data["threshold"])


def config_to_dict(cfg: Any) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
