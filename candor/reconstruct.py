"""Classical backbone: COLMAP SfM -> PatchMatch MVS -> screened Poisson.

The SfM stage is shared by every method in the benchmark (it only consumes RGB
images, plus the dataset's camera poses under the ``known_poses`` protocol).
PatchMatch MVS and Poisson are CANDOR's own reconstruction; their output M_v is
also reported on its own as the *unmodified classical baseline*.

COLMAP renamed several options across releases (e.g. ``SiftExtraction.use_gpu``
-> ``FeatureExtraction.use_gpu`` in 3.12); option names are resolved against
``colmap <command> -h`` so the wrapper works with old and new versions.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from .camera import Camera, ColmapModel, read_model, rotmat_to_qvec, write_model_txt
from .config import ColmapConfig, PoissonConfig
from .geometry import TriMesh, estimate_normals, orient_normals_towards, umeyama

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


class ColmapError(RuntimeError):
    pass


class Colmap:
    """Thin, version-tolerant wrapper around the ``colmap`` command line."""

    # logical option -> candidate names, newest first
    ALIASES: ClassVar[dict[str, tuple[str, ...]]] = {
        "extract.use_gpu": ("FeatureExtraction.use_gpu", "SiftExtraction.use_gpu"),
        "extract.gpu_index": ("FeatureExtraction.gpu_index", "SiftExtraction.gpu_index"),
        "extract.max_image_size": ("FeatureExtraction.max_image_size", "SiftExtraction.max_image_size"),
        "extract.max_num_features": ("SiftExtraction.max_num_features", "FeatureExtraction.max_num_features"),
        "match.use_gpu": ("FeatureMatching.use_gpu", "SiftMatching.use_gpu"),
        "match.gpu_index": ("FeatureMatching.gpu_index", "SiftMatching.gpu_index"),
    }

    def __init__(self, cfg: ColmapConfig, log_dir: Path | None = None):
        self.cfg = cfg
        self.log_dir = log_dir
        self._help: dict[str, set[str]] = {}

    def available(self) -> bool:
        return shutil.which(self.cfg.binary) is not None

    def require(self) -> None:
        if not self.available():
            raise ColmapError(
                f"COLMAP binary {self.cfg.binary!r} not found. Install COLMAP (CUDA build for "
                "PatchMatch) or set colmap.binary in the config."
            )

    def options(self, command: str) -> set[str]:
        if command not in self._help:
            out = subprocess.run([self.cfg.binary, command, "-h"], capture_output=True, text=True)
            self._help[command] = set(re.findall(r"--([A-Za-z_][\w.]*)", out.stdout + out.stderr))
        return self._help[command]

    def resolve(self, command: str, logical: str) -> str | None:
        names = self.ALIASES.get(logical, (logical,))
        known = self.options(command)
        return next((n for n in names if n in known), None)

    def run(self, command: str, args: dict[str, Any], log_name: str | None = None) -> None:
        cmd = [self.cfg.binary, command]
        for key, value in args.items():
            if value is None:
                continue
            name = self.resolve(command, key) if key in self.ALIASES else key
            if name is None:
                continue  # option not supported by this COLMAP version
            if isinstance(value, bool):
                value = int(value)
            cmd += [f"--{name}", str(value)]
        log = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log = open(self.log_dir / f"{log_name or command}.log", "w")
        try:
            proc = subprocess.run(cmd, stdout=log or subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        finally:
            if log is not None:
                log.close()
        if proc.returncode != 0:
            tail = proc.stdout[-2000:] if proc.stdout else f"see {self.log_dir}"
            raise ColmapError(f"colmap {command} failed (exit {proc.returncode}): {tail}")


# --------------------------------------------------------------------------- SfM


def list_images(images_dir: Path) -> list[str]:
    return sorted(p.name for p in Path(images_dir).iterdir() if p.suffix in IMAGE_EXTS)


def extract_and_match(colmap: Colmap, images_dir: Path, db: Path, known: ColmapModel | None) -> None:
    cfg = colmap.cfg
    if db.exists():
        db.unlink()
    single = known is not None and len(known.cameras) == 1
    params = None
    if single:
        _, _, _, p = next(iter(known.cameras.values()))
        params = ",".join(f"{x:.10g}" for x in p)
    colmap.run(
        "feature_extractor",
        {
            "database_path": db,
            "image_path": images_dir,
            "ImageReader.camera_model": "PINHOLE" if known is not None else "SIMPLE_RADIAL",
            "ImageReader.single_camera": 1 if (single or known is None) else 0,
            "ImageReader.camera_params": params,
            "extract.use_gpu": cfg.use_gpu,
            "extract.gpu_index": cfg.gpu_index if cfg.use_gpu else None,
            "extract.max_image_size": cfg.sift_max_image_size,
            "extract.max_num_features": cfg.sift_max_num_features,
        },
    )
    matcher = f"{cfg.matcher}_matcher"
    extra = {"SequentialMatching.overlap": cfg.sequential_overlap} if cfg.matcher == "sequential" else {}
    colmap.run(
        matcher,
        {
            "database_path": db,
            "match.use_gpu": cfg.use_gpu,
            "match.gpu_index": cfg.gpu_index if cfg.use_gpu else None,
            **extra,
        },
    )


def _db_images(db: Path) -> dict[str, tuple[int, int]]:
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT image_id, name, camera_id FROM images").fetchall()
    return {name: (int(iid), int(cid)) for iid, name, cid in rows}


def write_known_pose_model(db: Path, known: ColmapModel, out_dir: Path) -> ColmapModel:
    """Re-key a known-pose model to the database's image/camera ids.

    COLMAP's ``point_triangulator`` requires the input model to use the same
    ids as the feature database. Intrinsics of every database camera are also
    overwritten with the known ones so that triangulation uses them.
    """
    by_name = {name: (cid, q, t) for _, (name, cid, q, t) in known.images.items()}
    db_images = _db_images(db)
    missing = set(by_name) - set(db_images)
    if missing:
        raise ColmapError(f"{len(missing)} posed images are missing from the database, e.g. {sorted(missing)[:3]}")
    cameras, images = {}, {}
    with sqlite3.connect(db) as con:
        for name, (iid, db_cid) in db_images.items():
            if name not in by_name:
                continue
            known_cid, q, t = by_name[name]
            model, w, h, params = known.cameras[known_cid]
            if model != "PINHOLE":
                raise ColmapError("known-pose models must use the PINHOLE camera model")
            if db_cid not in cameras:
                cameras[db_cid] = (model, w, h, params)
                con.execute(
                    "UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
                    (1, w, h, np.asarray(params, dtype=np.float64).tobytes(), db_cid),
                )
            images[iid] = (name, db_cid, q, t)
        con.commit()
    model = ColmapModel(cameras, images)
    write_model_txt(model, out_dir)
    return model


def triangulate_known_poses(colmap: Colmap, images_dir: Path, db: Path, known_dir: Path, out_dir: Path) -> Path:
    keyed = out_dir.parent / "known_keyed"
    write_known_pose_model(db, read_model(known_dir), keyed)
    out_dir.mkdir(parents=True, exist_ok=True)
    colmap.run(
        "point_triangulator",
        {"database_path": db, "image_path": images_dir, "input_path": keyed, "output_path": out_dir},
    )
    return out_dir


def incremental_sfm(colmap: Colmap, images_dir: Path, db: Path, out_dir: Path) -> Path:
    raw = out_dir.parent / "mapper"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    colmap.run("mapper", {"database_path": db, "image_path": images_dir, "output_path": raw})
    models = [d for d in raw.iterdir() if (d / "images.bin").is_file()]
    if not models:
        raise ColmapError("COLMAP mapper produced no model")
    best = max(models, key=lambda d: len(read_model(d).images))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(best, out_dir)
    return out_dir


def align_to_reference(
    colmap: Colmap, model_dir: Path, reference: ColmapModel, out_dir: Path, min_common: int = 3
) -> dict:
    """Similarity-align a model to reference camera centres (matched by image name).

    Used only under the ``sfm`` protocol to express every method's output in
    the ground-truth frame; all methods share this one transform. COLMAP applies
    it, which keeps the image observations that PatchMatch picks its source views from.
    """
    model = read_model(model_dir)
    ref = {c.name: c.center for c in reference.to_cameras(require_pinhole=False)}
    cams = model.to_cameras(require_pinhole=False)
    names = [c.name for c in cams if c.name in ref]
    if len(names) < min_common:
        raise ColmapError(f"only {len(names)} registered images overlap the reference poses")
    src = np.array([c.center for c in cams if c.name in ref])
    dst = np.array([ref[n] for n in names])
    T = umeyama(src, dst)
    res = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1)
    inl = res <= max(3 * np.median(res), 1e-9)
    if inl.sum() >= min_common:
        T = umeyama(src[inl], dst[inl])
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    q = rotmat_to_qvec(T[:3, :3] / s)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    sim3 = out_dir.parent / "alignment.txt"  # scale qw qx qy qz tx ty tz
    sim3.write_text(" ".join(repr(float(v)) for v in (s, *q, *T[:3, 3])) + "\n")
    colmap.run("model_transformer", {"input_path": model_dir, "output_path": out_dir, "transform_path": sim3})
    final = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1)
    return {"scale": float(s), "n_common": len(names), "median_center_error": float(np.median(final))}


# --------------------------------------------------------------------------- MVS


def run_mvs(colmap: Colmap, images_dir: Path, sparse_dir: Path, dense_dir: Path) -> Path:
    """Undistort, PatchMatch stereo and fuse. Returns the fused point cloud path."""
    cfg = colmap.cfg
    if dense_dir.exists():
        shutil.rmtree(dense_dir)
    colmap.run(
        "image_undistorter",
        {
            "image_path": images_dir,
            "input_path": sparse_dir,
            "output_path": dense_dir,
            "output_type": "COLMAP",
        },
    )
    colmap.run(
        "patch_match_stereo",
        {
            "workspace_path": dense_dir,
            "workspace_format": "COLMAP",
            "PatchMatchStereo.gpu_index": cfg.gpu_index,
            "PatchMatchStereo.max_image_size": cfg.pm_max_image_size,
            "PatchMatchStereo.window_radius": cfg.pm_window_radius,
            "PatchMatchStereo.num_iterations": cfg.pm_num_iterations,
            "PatchMatchStereo.geom_consistency": cfg.pm_geom_consistency,
            "PatchMatchStereo.cache_size": cfg.pm_cache_size_gb,
        },
    )
    fused = dense_dir / "fused.ply"
    colmap.run(
        "stereo_fusion",
        {
            "workspace_path": dense_dir,
            "workspace_format": "COLMAP",
            "input_type": "geometric" if cfg.pm_geom_consistency else "photometric",
            "output_path": fused,
            "StereoFusion.min_num_pixels": cfg.fusion_min_num_pixels,
            "StereoFusion.max_reproj_error": cfg.fusion_max_reproj_error,
            "StereoFusion.max_depth_error": cfg.fusion_max_depth_error,
            "StereoFusion.max_normal_error": cfg.fusion_max_normal_error,
            "StereoFusion.cache_size": cfg.fusion_cache_size_gb,
        },
    )
    if not fused.is_file():
        raise ColmapError("stereo_fusion did not write fused.ply")
    return fused


# --------------------------------------------------------------------------- Poisson


def poisson_mesh(
    points: np.ndarray,
    normals: np.ndarray | None,
    cfg: PoissonConfig,
    cameras: list[Camera] | None = None,
    colors: np.ndarray | None = None,
) -> tuple[TriMesh, np.ndarray]:
    """Screened Poisson surface + light density trimming.

    Returns the mesh and the per-vertex Poisson density (an input to the
    ``poisson_density`` confidence baseline). Missing normals are estimated
    and oriented towards the cameras that observed the points.
    """
    import open3d as o3d

    if len(points) < cfg.min_points:
        raise ValueError(f"only {len(points)} points; Poisson needs at least {cfg.min_points}")
    if normals is None or len(normals) != len(points):
        normals = estimate_normals(points, cfg.normal_k)
        if cameras:
            normals = orient_normals_towards(points, normals, np.array([c.center for c in cameras]))
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.normals = o3d.utility.Vector3dVector(normals)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))
    m, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=cfg.depth, width=0, scale=cfg.scale, linear_fit=cfg.linear_fit, n_threads=cfg.n_threads
    )
    dens = np.asarray(dens)
    colors = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
    mesh = TriMesh(np.asarray(m.vertices), np.asarray(m.triangles), colors)
    if mesh.is_empty:
        return mesh, dens
    if cfg.density_trim_quantile > 0:
        keep_v = dens >= np.quantile(dens, cfg.density_trim_quantile)
        keep_f = keep_v[mesh.faces].all(axis=1)
        used = np.unique(mesh.faces[keep_f].reshape(-1))
        mesh = mesh.submesh(keep_f)
        dens = dens[used]
    areas = mesh.face_areas()
    if np.any(areas <= 0):
        good = areas > 0
        used = np.unique(mesh.faces[good].reshape(-1))
        mesh, dens = mesh.submesh(good), dens[used]
    return mesh, dens
