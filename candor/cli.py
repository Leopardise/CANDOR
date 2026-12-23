"""Command line: ``candor <command> ...`` (see README.md for the full protocol)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import load_config

log = logging.getLogger("candor")
EXIT_SCENES_FAILED = 3  # the run completed but some scenes failed; any other non-zero code is a crash


def _scenes(args):
    from .datasets.scene import find_scenes, read_split

    names = read_split(args.split) if getattr(args, "split", None) else None
    return find_scenes(args.scenes, names, getattr(args, "tag", ""))


def cmd_doctor(args) -> int:
    from .doctor import run_doctor

    ok = True
    for name, passed, note in run_doctor(load_config(args.config)):
        print(f"[{'ok' if passed else '!!'}] {name}: {note}")
        ok &= passed or "optional" in name
    return 0 if ok else 1


def cmd_prepare(args) -> int:
    out = Path(args.out)
    if args.dataset == "synthetic":
        from .datasets.synthetic import SyntheticConfig, make_scene

        cfg = SyntheticConfig(yaw_span_deg=args.yaw_span, n_views=args.n_views)
        for i in range(args.n):
            seed = args.seed + i
            name = f"{args.prefix}{seed:03d}"
            make_scene(out / name, name, seed, cfg)
            print("wrote", out / name)
    elif args.dataset in ("scannet", "replica"):
        from .datasets.meshes import prepare_real, prepare_rendered

        if args.render:
            scene = prepare_rendered(
                args.dataset, args.gt_mesh, out / args.name, args.name, args.n_views, up=args.up, seed=args.seed
            )
        else:
            scene = prepare_real(
                args.dataset,
                args.src,
                args.gt_mesh,
                out / args.name,
                args.name,
                args.frame_step or 10,
                args.max_frames,
                args.max_side or 640,
                args.up,
            )
        print("wrote", scene.root, "up =", scene.up.tolist())
    elif args.dataset == "graspnet":
        from .datasets.graspnet import prepare_graspnet

        scene = prepare_graspnet(args.src, args.name, out / args.name, args.frame_step or 4, args.max_side or 1280)
        print("wrote", scene.root)
    elif args.dataset == "images":
        from .datasets.images import prepare_images

        up = tuple(float(x) for x in args.up.split(",")) if args.up else None
        scene = prepare_images(
            args.src, out / args.name, args.name, up, args.eval_threshold, args.gt_mesh, args.gt_poses, args.poses
        )
        print("wrote", scene.root)
    return 0


def cmd_run(args) -> int:
    from .pipeline import STAGES, run_scene

    cfg = load_config(args.config)
    if args.methods:
        cfg.methods = tuple(args.methods.split(","))
    if args.protocol:
        cfg.protocol = args.protocol
    if args.physics:
        cfg.physics = True
    stages = tuple(args.stages.split(",")) if args.stages else STAGES
    failed = []
    for scene in _scenes(args):
        try:
            run_scene(scene, cfg, stages, force=args.force)
        except Exception as exc:  # keep going; the summary lists every failed scene
            log.exception("scene %s failed", scene.name)
            failed.append((scene.name, f"{type(exc).__name__}: {exc}"))
            if args.fail_fast:
                break
    for name, err in failed:
        print(f"FAILED {name}: {err}", file=sys.stderr)
    return EXIT_SCENES_FAILED if failed else 0


def cmd_aggregate(args) -> int:
    from .report import aggregate

    info = aggregate(_scenes(args), args.out)
    print(info)
    return 0


def cmd_robot(args) -> int:
    from .robot import plan_trials, score_trials

    if args.action == "plan":
        policies = tuple(args.policies.split(","))
        rows = plan_trials(_scenes(args), load_config(args.config), policies, args.out, args.seed)
        print(f"wrote {len(rows)} trials to {args.out}/trials.csv; do not open key.json before scoring")
    else:
        for policy, r in score_trials(args.scenes)["policies"].items():
            print(policy, {k: v if k == "n_scenes" else round(v["mean"], 3) for k, v in r.items()})
    return 0


def cmd_robustness(args) -> int:
    from .report import write_robustness

    runs = [(label, Path(path)) for label, _, path in (r.rpartition("=") for r in args.runs)]
    print("wrote", write_robustness(runs, args.out))
    return 0


def cmd_figures(args) -> int:
    from .figures import make_figures

    for path in make_figures(_scenes(args), args.summary, args.out):
        print("wrote", path)
    return 0


def cmd_calibrate(args) -> int:
    from .calibrate import calibrate

    res = calibrate(_scenes(args), args.out, args.target_precision, args.step, not args.no_loso)
    print({"weights": res["weights"], "threshold": res["threshold"], "pooled_ap": res["pooled_ap"]})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="candor", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check dependencies, COLMAP/CUDA, GPUs and baselines")
    d.add_argument("--config")
    d.set_defaults(func=cmd_doctor)

    pr = sub.add_parser("prepare", help="convert a dataset to the scene format")
    pr.add_argument("dataset", choices=("synthetic", "graspnet", "scannet", "replica", "images"))
    pr.add_argument("--out", required=True)
    pr.add_argument("--name", help="scene name (graspnet/scannet/replica/images)")
    pr.add_argument(
        "--src",
        help="graspnet: dataset root; scannet: .sens or export; replica: export; images: folder",
    )
    pr.add_argument("--gt-mesh")
    pr.add_argument("--gt-poses", help="COLMAP model of GT cameras (images)")
    pr.add_argument("--poses", help="images: COLMAP model (PINHOLE) of the input cameras, e.g. from robot kinematics")
    pr.add_argument("--render", action="store_true", help="render frames from the GT mesh instead of real frames")
    pr.add_argument("--up", help="scannet/replica: up axis of the GT mesh (default +z); images: comma-separated vector")
    pr.add_argument("--n", type=int, default=10, help="synthetic: number of scenes")
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--prefix", default="synth_")
    pr.add_argument("--yaw-span", type=float, default=240.0, help="synthetic: orbit coverage in degrees")
    pr.add_argument("--n-views", type=int, default=48)
    pr.add_argument("--frame-step", type=int, help="use every n-th image (default: graspnet 4, others 10)")
    pr.add_argument("--max-frames", type=int, default=300)
    pr.add_argument("--max-side", type=int, help="longest image side in pixels (default: graspnet 1280, others 640)")
    pr.add_argument("--eval-threshold", type=float, default=0.01)
    pr.set_defaults(func=cmd_prepare)

    r = sub.add_parser("run", help="run pipeline stages on scenes")
    r.add_argument("scenes", help="a scene directory or a directory of scenes")
    r.add_argument("--split", help="file listing scene names")
    r.add_argument("--config")
    r.add_argument("--stages", help="comma-separated subset of sfm,mvs,methods,estimators,certify,grasp,evaluate")
    r.add_argument("--methods", help="comma-separated, overrides the config")
    r.add_argument("--protocol", choices=("known_poses", "sfm"))
    r.add_argument("--tag", default="", help="write to work_<tag>/ (keeps variants of a run apart)")
    r.add_argument("--physics", action="store_true", help="MuJoCo lift test (synthetic scenes)")
    r.add_argument("--force", action="store_true", help="re-run stages whose outputs exist")
    r.add_argument("--fail-fast", action="store_true")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("aggregate", help="per-scene CSV, CIs, paired tests and tables")
    a.add_argument("scenes")
    a.add_argument("--split")
    a.add_argument("--tag", default="")
    a.add_argument("--out", required=True)
    a.set_defaults(func=cmd_aggregate)

    b = sub.add_parser("robustness", help="one table over run variants (coverage, poses, weights)")
    b.add_argument("runs", nargs="+", help='"label=path/to/summary.csv" or "label=path/to/weights.json" (LOSO)')
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_robustness)

    f = sub.add_parser("figures", help="risk-coverage, ablation and grasp-outcome figures (needs matplotlib)")
    f.add_argument("scenes")
    f.add_argument("--split")
    f.add_argument("--summary", required=True, help="summary.csv written by `candor aggregate`")
    f.add_argument("--out", required=True)
    f.set_defaults(func=cmd_figures)

    t = sub.add_parser("robot", help="real-robot trials: write a blinded grasp list, then score the outcomes")
    t.add_argument("action", choices=("plan", "score"))
    t.add_argument("scenes", help="plan: directory of scenes that were run; score: the trials directory")
    t.add_argument("--split")
    t.add_argument("--config")
    t.add_argument("--policies", default="quality,certificate,view_count")
    t.add_argument("--out", default="results/robot")
    t.add_argument("--seed", type=int, default=0, help="order of the trials")
    t.set_defaults(func=cmd_robot)

    c = sub.add_parser("calibrate", help="fit certificate weights/threshold on a calibration split")
    c.add_argument("scenes")
    c.add_argument("--split", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--target-precision", type=float, default=0.95)
    c.add_argument("--step", type=float, default=0.1)
    c.add_argument("--no-loso", action="store_true")
    c.set_defaults(func=cmd_calibrate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
