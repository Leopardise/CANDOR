"""Per-scene benchmark pipeline: sfm -> mvs -> methods -> estimators -> certify -> grasp -> evaluate.

Every stage writes under ``<scene>/work/`` (or ``work_<tag>/``) and is skipped
when its outputs exist (``force`` re-runs it). Outputs remember the settings and
inputs they were made from: the CPU stages (certify, grasp, evaluate) recompute
when those change, the GPU stages stop with an error rather than mix settings.
Stages before ``evaluate`` never read ``gt/``.

sfm       COLMAP features + matching from the RGB images; points triangulated
          with the input poses (``known_poses``) or full incremental SfM
          similarity-aligned to the reference poses (``sfm``). Shared by all.
mvs       COLMAP undistortion + PatchMatch + fusion. Shared: CANDOR builds its
          mesh from it, and it is the evidence for certifying every mesh.
methods   each method reconstructs a mesh from the shared undistorted images
          and poses (CANDOR: Poisson; Delaunay: the same MVS output).
estimators published confidence estimators (Bayes' Rays, VGGT) on the same inputs.
certify   the certificate and every alternative confidence on every mesh, and
          the asset split of CANDOR's mesh.
grasp     antipodal grasp candidates on every mesh, with the pad-patch
          confidence of every estimator.
evaluate  geometry, support, confidence-estimator, GT grasp and (synthetic)
          physics metrics, and runtime/memory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import estimators
from .camera import read_model
from .certificate import Evidence, compute_certificate, load_evidence
from .confidence import bootstrap_meshes, break_ties, compute_baseline_confidences, term_ablations
from .config import PipelineConfig, config_to_dict
from .datasets.scene import Scene
from .evaluation.confidence import (
    confidence_metrics,
    face_labels,
    risk_coverage_curve,
    threshold_at_coverage,
)
from .evaluation.geometry import support_metrics, surface_metrics
from .evaluation.grasp import grasp_confidence_metrics, object_policy_metrics, policy_metrics, verify_grasps
from .evaluation.physics import lift_test
from .geometry import TriMesh
from .grasp import Grasps, orient_outward, patch_confidence, patch_faces, plan_grasps
from .io import dump_json, ensure_dir, load_json, load_mesh, save_mesh
from .methods.base import MethodInput, get_method, method_role
from .methods.external import gpu_env, prepare_colmap_dataset, run_script
from .profiling import ResourceMonitor
from .raycast import RayCaster
from .reconstruct import (
    Colmap,
    align_to_reference,
    extract_and_match,
    incremental_sfm,
    list_images,
    run_mvs,
    triangulate_known_poses,
)
from .split import split_assets

STAGES = ("sfm", "mvs", "methods", "estimators", "certify", "grasp", "evaluate")
CERT = "certificate"
log = logging.getLogger("candor")


def _key(*parts) -> str:
    """Short content key of settings and input files (path -> size and modification time)."""

    def norm(p):
        if isinstance(p, Path):
            st = p.stat() if p.is_file() else None
            return [p.name, st.st_size, st.st_mtime_ns] if st else [p.name, None]
        return p

    return hashlib.sha1(json.dumps([norm(p) for p in parts], sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class SceneRun:
    scene: Scene
    cfg: PipelineConfig
    force: bool = False
    _meshes: dict[str, TriMesh] = field(default_factory=dict, repr=False)
    _evidence: Evidence | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ paths
    @property
    def work(self) -> Path:
        return self.scene.work_dir

    @property
    def sfm_dir(self) -> Path:
        return self.work / "sfm"

    @property
    def dense_dir(self) -> Path:
        return self.work / "mvs"

    @property
    def eval_dir(self) -> Path:
        return self.work / "eval"

    def method_dir(self, name: str) -> Path:
        return self.work / "methods" / name

    def estimator_dir(self, name: str) -> Path:
        return self.work / "estimators" / name

    def colmap_key(self) -> str:
        """Settings that change COLMAP's result (not where or how fast it runs)."""
        c = {k: v for k, v in vars(self.cfg.colmap).items() if k not in ("binary", "gpu_index") and "cache" not in k}
        return _key(self.cfg.protocol, c)

    def certify_key(self, name: str) -> str:
        d, e = self.method_dir(name), self.cfg.eval
        ext = [self.estimator_dir(x) / "estimator.json" for x in e.external_confidences]
        cfg = config_to_dict(self.cfg)
        return _key(
            cfg["certificate"], cfg["split"], cfg["poisson"], e.confidence_baselines, e.external_confidences,
            e.bootstrap_meshes, e.certificate_ablations, e.seed, d / "mesh.ply", self.dense_dir / "mvs.json", *ext,
        )  # fmt: skip

    def grasp_key(self, name: str) -> str:
        return _key(self.certify_key(name), config_to_dict(self.cfg)["grasp"], list(self.scene.up))

    def ok_methods(self) -> list[str]:
        """Configured methods whose reconstruction finished."""
        out = []
        for name in self.cfg.methods:
            meta = self.method_dir(name) / "method.json"
            if meta.is_file() and load_json(meta).get("status") == "ok":
                out.append(name)
        return out

    def evidence(self) -> Evidence:
        if self._evidence is None:
            self._evidence = load_evidence(self.dense_dir, self.cfg.certificate)
        return self._evidence

    def mesh(self, name: str) -> TriMesh:
        """A method's mesh, globally oriented outward using the input cameras only."""
        if name not in self._meshes:
            centers = np.array([c.center for c in self.evidence().cameras])
            self._meshes[name] = orient_outward(load_mesh(self.method_dir(name) / "mesh.ply"), centers)
        return self._meshes[name]

    def _done(self, path: Path, key: str) -> bool:
        """True if ``path`` (a JSON written last by its stage) was made with the same settings and inputs."""
        return not self.force and path.is_file() and load_json(path).get("key") == key

    def _done_gpu(self, path: Path, key: str) -> bool:
        if self.force or not path.is_file():
            return False
        if load_json(path).get("key") != key:
            raise RuntimeError(
                f"{path} was made with other settings; use another --tag to keep it, or --force to replace it"
            )
        return True


# ---------------------------------------------------------------------- stages


def stage_sfm(run: SceneRun) -> None:
    out = run.sfm_dir / "sfm.json"
    if run._done_gpu(out, run.colmap_key()):
        return
    cfg, scene = run.cfg, run.scene
    colmap = Colmap(cfg.colmap, log_dir=run.sfm_dir / "logs")
    colmap.require()
    db = ensure_dir(run.sfm_dir) / "database.db"
    sparse = run.sfm_dir / "sparse"
    if sparse.exists():
        shutil.rmtree(sparse)
    info: dict = {"key": run.colmap_key(), "protocol": cfg.protocol}
    with ResourceMonitor(cfg.colmap.gpu_index) as mon:
        if cfg.protocol == "known_poses":
            if not scene.has_input_poses:
                raise FileNotFoundError(f"{scene.name}: known_poses protocol needs input_poses/")
            extract_and_match(colmap, scene.images_dir, db, read_model(scene.input_poses_dir))
            triangulate_known_poses(colmap, scene.images_dir, db, scene.input_poses_dir, sparse)
        elif cfg.protocol == "sfm":
            extract_and_match(colmap, scene.images_dir, db, None)
            raw = incremental_sfm(colmap, scene.images_dir, db, run.sfm_dir / "sparse_unaligned")
            if (scene.gt_poses_dir / "images.txt").is_file():
                # Metric scale and gravity from the reference poses, a stand-in for robot odometry.
                # The single similarity transform is applied before any method runs.
                info["alignment"] = align_to_reference(colmap, raw, read_model(scene.gt_poses_dir), sparse)
            else:
                shutil.copytree(raw, sparse)
                info["alignment"] = None
        else:
            raise ValueError(f"unknown protocol {cfg.protocol!r}")
    model = read_model(sparse)
    info.update(
        n_images=len(list_images(scene.images_dir)),
        n_registered=len(model.images),
        n_points=len(model.points_xyz),
        resources=mon.result,
    )
    dump_json(out, info)


def stage_mvs(run: SceneRun) -> None:
    out = run.dense_dir / "mvs.json"
    if run._done_gpu(out, run.colmap_key()):
        return
    colmap = Colmap(run.cfg.colmap, log_dir=run.work / "mvs_logs")
    colmap.require()
    with ResourceMonitor(run.cfg.colmap.gpu_index) as mon:
        run_mvs(colmap, run.scene.images_dir, run.sfm_dir / "sparse", run.dense_dir)
    ev = load_evidence(run.dense_dir, run.cfg.certificate)
    dump_json(
        out,
        {
            "key": run.colmap_key(),
            "n_fused_points": len(ev.points),
            "n_depth_maps": len(ev.depth_maps or {}),
            "spacing": ev.spacing,
            "resources": mon.result,
        },
    )


def stage_methods(run: SceneRun, names: tuple[str, ...] | None = None) -> None:
    cfg = run.cfg
    for name in names or cfg.methods:
        out = run.method_dir(name)
        meta_path = out / "method.json"
        key = _key(name, run.dense_dir / "mvs.json", config_to_dict(cfg.poisson) if name == "candor" else None)
        if meta_path.is_file() and load_json(meta_path).get("status") == "ok" and run._done_gpu(meta_path, key):
            continue
        if out.exists():
            shutil.rmtree(out)
        ensure_dir(out)
        method = get_method(name, cfg)
        inp = MethodInput(
            run.scene.name,
            run.dense_dir / "images",
            run.dense_dir / "sparse",
            run.dense_dir,
            out,
            run.scene.up,
            run.scene.bounded,
            cfg,
        )
        meta: dict = {"key": key, "name": name, "role": method.role}
        try:
            with ResourceMonitor(cfg.colmap.gpu_index) as mon:
                meta.update(method.run(inp))
            meta.update(status="ok", resources=mon.result)
        except Exception as exc:  # a failed baseline is recorded and reported, never silently dropped
            meta.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            log.error("%s/%s failed: %s", run.scene.name, name, exc)
        dump_json(meta_path, meta)
        run._meshes.pop(name, None)


def stage_estimators(run: SceneRun) -> None:
    """Run the published estimators once per scene; ``certify`` turns their output into face scores."""
    cfg = run.cfg
    for name in cfg.eval.external_confidences:
        if name not in estimators.EXTERNAL:
            raise ValueError(f"unknown external confidence {name!r}; choose from {estimators.EXTERNAL}")
        out = ensure_dir(run.estimator_dir(name))
        meta_path = out / "estimator.json"
        methods = run.ok_methods() if name == "bayesrays" else []  # queried at the face centres of these meshes
        key = _key(name, run.dense_dir / "mvs.json", *(run.method_dir(m) / "mesh.ply" for m in methods))
        if run._done(meta_path, key) and load_json(meta_path).get("status") == "ok":
            continue
        cams = run.evidence().cameras
        inp = MethodInput(
            run.scene.name, run.dense_dir / "images", run.dense_dir / "sparse", run.dense_dir, out,
            run.scene.up, run.scene.bounded, cfg,
        )  # fmt: skip
        meta: dict = {"key": key, "name": name}
        try:
            with ResourceMonitor(cfg.colmap.gpu_index) as mon:
                data = prepare_colmap_dataset(inp)
                if name == "bayesrays":
                    if run.force:
                        (out / "unc.npy").unlink(missing_ok=True)
                        shutil.rmtree(out / "model", ignore_errors=True)  # otherwise its checkpoint is reused
                    estimators.write_nerfstudio_dataset(cams, inp.images_dir, out / "ns")
                    for m in methods:
                        np.save(out / f"query_{m}.npy", estimators.bayesrays_queries(run.mesh(m), cams))
                run_script(name, data, out, gpu_env(cfg))
            meta.update(status="ok", resources=mon.result)
        except Exception as exc:  # recorded and reported like a failed baseline
            meta.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            log.error("%s/%s failed: %s", run.scene.name, name, exc)
        dump_json(meta_path, meta)


def _external_scores(run: SceneRun, method: str, mesh: TriMesh) -> dict[str, np.ndarray]:
    out = {}
    for name in run.cfg.eval.external_confidences:
        d = run.estimator_dir(name)
        if not (d / "estimator.json").is_file() or load_json(d / "estimator.json").get("status") != "ok":
            continue
        if name == "bayesrays":
            out[name] = estimators.bayesrays_scores(np.load(d / f"log_unc_{method}.npy"))
        else:
            ev = run.evidence()
            out[name] = estimators.vggt_scores(mesh, ev.cameras, d / "conf", ev.spacing, run.cfg.certificate)
        if len(out[name]) != mesh.n_faces:
            raise RuntimeError(f"{name} returned {len(out[name])} scores for {mesh.n_faces} faces of {method}")
    return out


def _split(run: SceneRun, d: Path, mesh: TriMesh, cert) -> None:
    """CANDOR's asset split: collision.ply (absent on abstention), do_not_contact.npy and split.json."""
    ev, cfg = run.evidence(), run.cfg
    split = split_assets(mesh, cert.certified, cfg.split, ev.spacing, seed=cfg.eval.seed)
    (d / "collision.ply").unlink(missing_ok=True)
    if not split.collision.is_empty:
        save_mesh(d / "collision.ply", split.collision)
    np.save(d / "do_not_contact.npy", split.do_not_contact.astype(np.float32))
    k = cert.components["n_observed"][split.certified]
    report = {
        **split.report,
        # second half of the M_c guarantee: every collision face agrees with >= tau_min views
        "min_views_on_collision": int(k.min()) if len(k) and split.report["status"] == "ok" else None,
        "certificate": cert.summary(mesh.face_areas()),
        "spacing": ev.spacing,
        "n_fused_points": len(ev.points),
        "evidence": "depth_maps" if ev.depth_maps else "cloud_zbuffer",
    }
    dump_json(d / "split.json", report)


def stage_certify(run: SceneRun) -> None:
    cfg = run.cfg
    boots: list[TriMesh] | None = None
    for name in run.ok_methods():
        d = run.method_dir(name)
        key = run.certify_key(name)
        if run._done(d / "certify.json", key):
            continue
        ev = run.evidence()
        mesh = run.mesh(name)
        with ResourceMonitor(cfg.colmap.gpu_index) as mon:
            cert = compute_certificate(mesh, ev, cfg.certificate)
            np.savez_compressed(d / "certificate.npz", **cert.to_npz_dict())
            if name == "candor":
                _split(run, d, mesh, cert)
        comps = cert.components
        density = np.load(d / "vertex_density.npy") if (d / "vertex_density.npy").is_file() else None
        if boots is None and "bootstrap_poisson" in cfg.eval.confidence_baselines and cfg.eval.bootstrap_meshes > 0:
            boots = bootstrap_meshes(ev, cfg.poisson, cfg.eval.bootstrap_meshes, seed=cfg.eval.seed)
        confs = compute_baseline_confidences(
            cfg.eval.confidence_baselines, mesh, ev, comps, density, boots, seed=cfg.eval.seed
        )
        confs.update(_external_scores(run, name, mesh))
        if cfg.eval.certificate_ablations:
            confs.update(term_ablations(comps, cfg.certificate.weights))
        np.savez_compressed(d / "confidences.npz", **{k: v.astype(np.float32) for k, v in confs.items()})
        dump_json(d / "certify.json", {"key": key, "resources": mon.result, "confidences": sorted(confs)})


def _all_confidences(d: Path) -> dict[str, np.ndarray]:
    """The certificate and every alternative; ties of the alternatives are broken so that coverage can be matched."""
    out = {CERT: np.load(d / "certificate.npz")["score"].astype(np.float64)}
    out.update({k: break_ties(v) for k, v in np.load(d / "confidences.npz").items()})
    return out


def stage_grasp(run: SceneRun) -> None:
    cfg = run.cfg
    for name in run.ok_methods():
        d = run.method_dir(name)
        key = run.grasp_key(name)
        if run._done(d / "grasp.json", key):
            continue
        mesh = run.mesh(name)
        with ResourceMonitor(cfg.colmap.gpu_index) as mon:
            grasps = plan_grasps(mesh, cfg.grasp, up=run.scene.up)
        pads = patch_faces(mesh, grasps, cfg.grasp.gripper.pad_radius)
        areas = mesh.face_areas()
        conf = {
            f"conf__{k}": patch_confidence(v, areas, pads, cfg.grasp.pad_area_tolerance)
            for k, v in _all_confidences(d).items()
        }
        np.savez_compressed(d / "grasps.npz", **grasps.to_npz_dict(), **conf)
        dump_json(d / "grasp.json", {"key": key, "n_grasps": len(grasps), "resources": mon.result})


def _mesh_metrics(mesh: TriMesh, gt: TriMesh, gt_caster: RayCaster, run: SceneRun, rng: np.random.Generator) -> dict:
    e = run.cfg.eval
    thr = e.threshold or run.scene.eval_threshold
    out = surface_metrics(mesh, gt, thr, e.n_samples, e.bbox_margin, rng, gt_caster)
    out.update(support_metrics(mesh, gt, run.scene.up, thr, e.support_up_angle_deg, e.n_samples, rng))
    return out


def _grasp_targets(gt: TriMesh, face_labels: np.ndarray, grasps: Grasps) -> np.ndarray:
    """GT object (label > 0) whose surface is nearest to each grasp centre."""
    on_object = face_labels > 0
    _, face, _ = RayCaster(gt.submesh(on_object)).closest(grasps.center)
    return face_labels[on_object][face]


class _LiftCache:
    """MuJoCo outcome per (grasp, target): policies share many grasps."""

    def __init__(self, scene: Scene, grasps: Grasps, gripper):
        self.scene, self.grasps, self.gripper = scene, grasps, gripper
        self.done: dict[tuple[int, int], bool] = {}

    def __call__(self, grasp: int, target: int) -> bool:
        if (grasp, target) not in self.done:
            one = self.grasps.subset(np.array([grasp]))
            sim = lift_test(self.scene.objects, one, self.gripper, self.scene.up, targets=np.array([target]))
            self.done[grasp, target] = bool(sim["success"][0])
        return self.done[grasp, target]


def stage_evaluate(run: SceneRun) -> None:
    out_path = run.eval_dir / "metrics.json"
    scene, cfg = run.scene, run.cfg
    if not scene.has_gt:
        log.warning("%s has no GT mesh; skipping evaluation", scene.name)
        return
    weights_file = Path(cfg.certificate.weights_file) if cfg.certificate.weights_file else None
    metas = [run.method_dir(m) / "method.json" for m in cfg.methods]
    metas += [run.estimator_dir(x) / "estimator.json" for x in cfg.eval.external_confidences]
    key = _key(
        [run.grasp_key(m) for m in run.ok_methods()], config_to_dict(cfg.eval), cfg.physics, scene.eval_threshold,
        scene.gt_mesh_path, weights_file, *metas,
    )  # fmt: skip
    if run._done(out_path, key):
        return
    e, g = cfg.eval, cfg.grasp.gripper
    thr = e.threshold or scene.eval_threshold
    tau = cfg.certificate.threshold
    isotonic = load_json(weights_file)["isotonic"] if weights_file else {}
    gt = scene.gt_mesh()
    gt_caster = RayCaster(gt)
    gt_cams = scene.gt_cameras()
    face_object = scene.gt_face_labels()  # GT object of each GT face (0 = support surface), or None
    if face_object is not None and len(face_object) != gt.n_faces:
        raise RuntimeError(f"{scene.name}: {len(face_object)} GT face labels for {gt.n_faces} GT faces")
    thin = [k for k, kind in enumerate(scene.meta.get("label_kinds", [])) if kind == "plate"]
    rng = np.random.default_rng(e.seed)
    ensure_dir(run.eval_dir)
    sections = ("roles", "geometry", "confidence", "thin", "grasp", "object_grasp", "grasp_confidence", "physics")
    res: dict = {
        "key": key,
        "scene": scene.name,
        "dataset": scene.meta.get("dataset"),
        "protocol": cfg.protocol,
        "eval_threshold": thr,
        **{s: {} for s in (*sections, "split", "runtime", "failed")},
    }
    for meta_path in metas:
        meta = load_json(meta_path) if meta_path.is_file() else {"status": "not run", "error": "not run"}
        if meta["status"] != "ok":
            res["failed"][meta_path.parent.name] = meta.get("error", "failed")

    for name in run.ok_methods():
        d = run.method_dir(name)
        mesh = run.mesh(name)
        res["roles"][name] = method_role(name)
        areas = mesh.face_areas()
        confs = _all_confidences(d)
        certified = confs[CERT] >= tau
        cov = float(areas[certified].sum() / max(areas.sum(), 1e-12))

        # geometry: the full mesh (for CANDOR this is the unmodified classical baseline M_v) and its
        # certified subset (for CANDOR exactly M_c in the default "subset" split mode)
        full = "candor/M_v" if name == "candor" else name
        sub = "candor/M_c" if name == "candor" else f"{name}/certified"
        res["geometry"][full] = _mesh_metrics(mesh, gt, gt_caster, run, rng)
        if name == "candor":
            col = d / "collision.ply"
            sub_mesh = load_mesh(col) if col.is_file() else TriMesh(np.zeros((0, 3)), np.zeros((0, 3)))
            res["split"] = load_json(d / "split.json")
        else:
            sub_mesh = mesh.submesh(certified)
        res["geometry"][sub] = {**_mesh_metrics(sub_mesh, gt, gt_caster, run, rng), "area_coverage": cov}

        # confidence estimators, all at the certificate's coverage except the certificate itself
        labels = face_labels(
            mesh,
            gt,
            gt_caster,
            gt_cams,
            thr,
            e.accurate_normal_deg,
            e.observed_min_views,
            cfg.certificate.depth_rel_tol,
            max_cameras=e.label_max_cameras,
            strict_ratio=e.strict_ratio,
        )
        np.savez_compressed(run.eval_dir / f"labels_{name}.npz", area=areas, **labels)
        res["confidence"][name] = {}
        on_thin = np.isin(face_object[labels["gt_face"]], thin) if thin and face_object is not None else None
        if on_thin is not None and on_thin.any():
            res["thin"][name] = {}
        thresholds = {}
        for cname, score in confs.items():
            thresholds[cname] = tau if cname == CERT else threshold_at_coverage(score, areas, cov)
            m = confidence_metrics(score, labels, areas, thresholds[cname], isotonic=isotonic.get(cname))
            m["threshold"] = thresholds[cname]
            m["curve"] = risk_coverage_curve(score, (~labels["accurate"]).astype(float), areas)
            res["confidence"][name][cname] = m
            if name in res["thin"]:
                part = {k: v[on_thin] for k, v in labels.items()}
                res["thin"][name][cname] = confidence_metrics(
                    score[on_thin], part, areas[on_thin], thresholds[cname], isotonic=isotonic.get(cname)
                )

        # grasps verified on GT; one policy per (mesh, ranking)
        data = np.load(d / "grasps.npz")
        grasps = Grasps.from_npz(data)
        outcome = verify_grasps(gt_caster, grasps, g)
        policies = {f"{full}|quality": ("quality", None, 0.0)}
        for cname in confs:
            policies[f"{full}|{cname}"] = ("certified", data[f"conf__{cname}"], thresholds[cname])
        res["grasp_confidence"][name] = {
            cname: grasp_confidence_metrics(data[f"conf__{cname}"], outcome, thresholds[cname]) for cname in confs
        }
        targets = _grasp_targets(gt, face_object, grasps) if face_object is not None else None
        lift = _LiftCache(scene, grasps, g)
        for pname, (strategy, conf, t) in policies.items():
            res["grasp"][pname] = policy_metrics(
                grasps, outcome, strategy, conf, t, cfg.grasp.nms_radius, cfg.grasp.topk
            )
            if targets is None:
                continue
            objects = np.unique(face_object[face_object > 0])
            res["object_grasp"][pname], chosen = object_policy_metrics(
                grasps, outcome, targets, objects, strategy, conf, t
            )
            if cfg.physics and scene.objects:
                ok = [lift(int(i), int(o)) for i, o in zip(chosen, objects) if i >= 0]
                res["physics"][pname] = {
                    "n_objects": len(objects),
                    "abstain": 1.0 - len(ok) / len(objects),
                    "lift_yield": sum(ok) / len(objects),
                    "lift_failure": (len(ok) - sum(ok)) / len(objects),
                    "lift_success": sum(ok) / len(ok) if ok else float("nan"),
                }

        for label, path in ((name, d / "method.json"), (f"{name}/certify", d / "certify.json")):
            res["runtime"][label] = load_json(path).get("resources")
    for label, path in (
        ("sfm", run.sfm_dir / "sfm.json"),
        ("mvs", run.dense_dir / "mvs.json"),
        *((x, run.estimator_dir(x) / "estimator.json") for x in e.external_confidences),
    ):
        if path.is_file():
            res["runtime"][label] = load_json(path).get("resources")
    res["config"] = config_to_dict(cfg)
    dump_json(out_path, res)


STAGE_FUNCS = {
    "sfm": stage_sfm,
    "mvs": stage_mvs,
    "methods": stage_methods,
    "estimators": stage_estimators,
    "certify": stage_certify,
    "grasp": stage_grasp,
    "evaluate": stage_evaluate,
}


def run_scene(scene: Scene, cfg: PipelineConfig, stages: tuple[str, ...] = STAGES, force: bool = False) -> None:
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"unknown stage(s) {sorted(unknown)}; choose from {STAGES}")
    run = SceneRun(scene, cfg, force)
    for stage in STAGES:
        if stage in stages:
            t = time.perf_counter()
            log.info("[%s] %s ...", scene.name, stage)
            STAGE_FUNCS[stage](run)
            log.info("[%s] %s done in %.1fs", scene.name, stage, time.perf_counter() - t)
