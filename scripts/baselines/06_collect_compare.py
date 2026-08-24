#!/usr/bin/env python3
"""Collect PLYs + metrics into a flat compare/ tree for visual inspection."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contact_cert.contact_metrics import evaluate_contact_ready
from contact_cert.io_utils import dump_json, ensure_dir, load_mesh


METHODS = ["ours_contact_cert", "2dgs", "sugar", "triposr_generative"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=ROOT / "outputs" / "baselines_compare",
    )
    args = ap.parse_args()
    methods_root = args.root / "methods"
    datasets = args.root / "datasets"
    compare = ensure_dir(args.root / "compare")

    rows = []
    for scene_dir in sorted(datasets.iterdir()):
        if not scene_dir.is_dir():
            continue
        scene = scene_dir.name
        scene_cmp = ensure_dir(compare / scene)
        gt = scene_dir / "gt" / "gt_mesh.ply"
        if gt.is_file():
            shutil.copy2(gt, scene_cmp / "00_gt.ply")

        scene_row = {"scene": scene}
        for method in METHODS:
            mdir = methods_root / method / scene
            mesh = mdir / "mesh.ply"
            # ours also has collision + cert colored
            if method == "ours_contact_cert":
                for src, dst in [
                    (mdir / "mesh.ply", "01_ours_poisson.ply"),
                    (mdir / "collision_mesh.ply", "01_ours_collision.ply"),
                    (mdir / "certificate_colored.ply", "01_ours_cert_colored.ply"),
                ]:
                    if src.is_file():
                        shutil.copy2(src, scene_cmp / dst)
            elif mesh.is_file():
                name = {
                    "2dgs": "02_2dgs.ply",
                    "sugar": "03_sugar.ply",
                    "triposr_generative": "04_triposr.ply",
                }[method]
                shutil.copy2(mesh, scene_cmp / name)

            summary = {}
            sp = mdir / "summary.json"
            if sp.is_file():
                summary = json.loads(sp.read_text())
            metrics = {}
            if gt.is_file() and mesh.is_file():
                try:
                    metrics = evaluate_contact_ready(
                        load_mesh(mesh),
                        gt_mesh=load_mesh(gt),
                        up=np.array([0, 0, 1.0]),
                    )
                    dump_json(mdir / "metrics_vs_gt.json", metrics)
                except Exception as e:
                    metrics = {"error": str(e)}
            scene_row[method] = {
                "mesh_exists": mesh.is_file(),
                "visual_chamfer": metrics.get("visual_chamfer"),
                "all_support_ang": metrics.get("all_support_ang"),
                "resting_tilt": (metrics.get("resting") or {}).get("tilt_deg"),
                "summary": summary,
            }
        rows.append(scene_row)
        dump_json(scene_cmp / "metrics.json", scene_row)

        # README for the scene folder
        (scene_cmp / "README.txt").write_text(
            "\n".join(
                [
                    f"Scene: {scene}",
                    "PLY files (open in MeshLab/Open3D):",
                    "  00_gt.ply                  ground truth (if any)",
                    "  01_ours_poisson.ply        observation-grounded Poisson",
                    "  01_ours_collision.ply      certified contact-ready collision",
                    "  01_ours_cert_colored.ply   green=certified, red=uncertified",
                    "  02_2dgs.ply                official 2DGS mesh",
                    "  03_sugar.ply               official SuGaR mesh",
                    "  04_triposr.ply             generative single-view fill-in",
                    "",
                ]
            )
        )

    dump_json(compare / "all_metrics.json", {"rows": rows})
    # Table E0 — measured on our protocol only
    lines = [
        "# Table E0 — Measured Chamfer vs contact (our protocol)",
        "",
        "Methods we actually run on shared views. "
        "Do **not** add Van der Merwe / GraspFoM / vMF-Contact / Phys2Real here.",
        "",
        "| scene | method | mesh | visual_chamfer | support_ang_deg | resting_tilt_deg |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        for m in METHODS:
            d = r.get(m) or {}
            lines.append(
                "| {scene} | {method} | {ok} | {vc} | {sa} | {rt} |".format(
                    scene=r["scene"],
                    method=m,
                    ok="Y" if d.get("mesh_exists") else "N",
                    vc=_fmt(d.get("visual_chamfer")),
                    sa=_fmt(d.get("all_support_ang")),
                    rt=_fmt(d.get("resting_tilt")),
                )
            )
    lines.extend(["", *_literature_r2_block()])
    (compare / "TABLE.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {compare}", flush=True)


def _fmt(v) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.4f}"
    except Exception:
        return str(v)


def _literature_r2_block() -> list[str]:
    """Append Table R2 from docs/adjacent_results.json (static lit numbers)."""
    path = ROOT / "docs" / "adjacent_results.json"
    header = [
        "---",
        "",
        "# Table R2 — Literature-reported (adjacent work; not re-run)",
        "",
        "Numbers copied from cited papers; **not** evaluated on these scenes. "
        "Capability matrix: `experiments/paper/tables/R1_capability.md`.",
        "",
        "| method | setting | primary_metrics | source |",
        "|---|---|---|---|",
    ]
    if not path.is_file():
        return header + ["| (missing docs/adjacent_results.json) | | | |"]

    data = json.loads(path.read_text())
    rows_out = list(header)
    for method in data.get("methods", []):
        name = method.get("name", method.get("id", "?"))
        for entry in method.get("entries", []):
            metrics = entry.get("metrics")
            if metrics is None:
                metric_s = "see Table E0"
            else:
                metric_s = ", ".join(f"{k}={v}" for k, v in metrics.items())
            rows_out.append(
                "| {name} | {setting} | {metrics} | {source} |".format(
                    name=name,
                    setting=entry.get("setting", "-"),
                    metrics=metric_s,
                    source=entry.get("source", "-"),
                )
            )
    rows_out.append("")
    rows_out.append(f"_Note:_ {data.get('note', '')}")
    return rows_out


if __name__ == "__main__":
    main()
