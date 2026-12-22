"""Aggregate per-scene metrics into CSVs, paired comparisons and LaTeX/Markdown tables.

Outputs (``candor aggregate``):
  per_scene.csv     every scalar metric of every scene (long format)
  summary.csv       mean, 95% bootstrap CI and n per (dataset, section, entry, metric)
  comparisons.csv   paired CANDOR-vs-X tests (difference CI, ratio of means, wins,
                    Wilcoxon p, Holm-adjusted within each family)
  failures.csv      methods that failed on a scene, and scenes without metrics (never silently dropped)
  tables/<dataset>_<section>.{tex,md}

The negative control (TripoSR) is kept in per_scene.csv and summary.csv but is
excluded from comparisons and from the LaTeX tables.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .datasets.scene import Scene
from .evaluation.stats import NAN, bootstrap_ci, holm, paired_comparison
from .io import ensure_dir, load_json

CANDOR_POLICY = "candor/M_v|certificate"

# (section, metric, lower_is_better) pairs reported in the tables
TABLE_METRICS = {
    "geometry": [
        ("accuracy", True),
        ("completeness", True),
        ("chamfer", True),
        ("precision", False),
        ("recall", False),
        ("fscore", False),
        ("outside_frac", True),
        ("support_recall", False),
        ("support_normal_err_deg", True),
    ],
    "confidence": [
        ("ap_accurate", False),
        ("auroc_accurate", False),
        ("auroc_position", False),
        ("eaurc", True),
        ("ece_cal", True),
        ("brier_cal", True),
        ("precision_at_threshold", False),
        ("coverage_at_threshold", False),
        ("ap_strict", False),
    ],
    "thin": [
        ("base_rate_accurate", False),
        ("ap_accurate", False),
        ("precision_at_threshold", False),
        ("coverage_at_threshold", False),
    ],
    # yield + failure + abstain = 1 on every scene, so these can be paired without dropping abstentions
    "grasp": [
        ("yield_at_1", False),
        ("failure_at_1", True),
        ("abstain", True),
        ("success_at_1", False),
        ("success_at_5", False),
        ("frac_no_contact", True),
        ("frac_collision", True),
    ],
    "object_grasp": [
        ("yield_at_1", False),
        ("failure_at_1", True),
        ("abstain", True),
        ("success_at_1", False),
        ("frac_no_contact", True),
        ("frac_collision", True),
    ],
    "physics": [("lift_yield", False), ("lift_failure", True), ("abstain", True), ("lift_success", False)],
    "runtime": [("wall_s", True), ("peak_rss_mb", True), ("peak_gpu_mem_mb", True)],
}
DISTANCE_METRICS = {"accuracy", "completeness", "chamfer"}
METRIC_TEX = {
    "accuracy": "Acc.",
    "completeness": "Comp.",
    "chamfer": "CD",
    "precision": "Prec.",
    "recall": "Rec.",
    "fscore": "F",
    "outside_frac": "Outside",
    "support_recall": "Supp.\\ rec.",
    "support_normal_err_deg": "Supp.\\ ang.",
    "ap_accurate": "AP",
    "auroc_accurate": "AUROC",
    "auroc_position": "AUROC (pos.)",
    "eaurc": "E-AURC",
    "ece_cal": "ECE",
    "brier_cal": "Brier",
    "ap_strict": "AP (strict)",
    "base_rate_accurate": "Base rate",
    "precision_at_threshold": "Prec.@$\\tau$",
    "coverage_at_threshold": "Cov.@$\\tau$",
    "yield_at_1": "Success",
    "failure_at_1": "Failure",
    "success_at_1": "S@1",
    "success_at_5": "S@5",
    "abstain": "Abstain",
    "frac_no_contact": "No contact",
    "frac_collision": "Collision",
    "lift_yield": "Lifted",
    "lift_failure": "Failed",
    "lift_success": "Lift rate",
    "wall_s": "Time (s)",
    "peak_rss_mb": "RAM (MB)",
    "peak_gpu_mem_mb": "GPU mem.\\ (MB)",
}


def _scalar(v) -> float | None:
    if isinstance(v, bool | np.bool_):
        return float(v)
    if isinstance(v, int | float | np.integer | np.floating):
        return float(v)
    return None


def _entry_method(entry: str) -> str:
    return entry.split("|")[0].split("/")[0]


def collect(scenes: list[Scene]) -> tuple[list[dict], list[dict], list[str]]:
    """Long-format rows, failure rows, and scenes without metrics."""
    rows, failures, missing = [], [], []
    for scene in scenes:
        path = scene.work_dir / "eval" / "metrics.json"
        if not path.is_file():
            missing.append(scene.name)
            dataset = scene.meta.get("dataset") or "unknown"
            failures.append({"scene": scene.name, "dataset": dataset, "method": "(scene)", "error": "no metrics.json"})
            continue
        res = load_json(path)
        roles = res.get("roles", {})
        base = {"scene": res["scene"], "dataset": res.get("dataset") or "unknown"}
        for method, err in res.get("failed", {}).items():
            failures.append({**base, "method": method, "error": err})

        def add(section: str, entry: str, metrics: dict, base: dict = base, roles: dict = roles) -> None:
            role = roles.get(_entry_method(entry), "ours" if entry.startswith("candor") else "baseline")
            for k, v in metrics.items():
                x = _scalar(v)
                if x is not None:
                    rows.append({**base, "section": section, "entry": entry, "role": role, "metric": k, "value": x})

        for entry, m in res.get("geometry", {}).items():
            add("geometry", entry, m)
        for section in ("confidence", "thin", "grasp_confidence"):
            for mesh, by_conf in res.get(section, {}).items():
                for conf, m in by_conf.items():
                    add(section, f"{mesh}|{conf}", m)
        for section in ("grasp", "object_grasp", "physics"):
            for entry, m in res.get(section, {}).items():
                add(section, entry, m)
        if res.get("split"):
            split = dict(res["split"])
            split.update({f"guarantee_{k}": v for k, v in split.pop("guarantee", {}).items()})
            split.update({f"certificate_{k}": v for k, v in split.pop("certificate", {}).items()})
            add("split", "candor", split)
        for entry, r in res.get("runtime", {}).items():
            if r:
                add("runtime", entry, r)
    return rows, failures, missing


def _write_csv(path: Path, rows: list[dict]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[float]] = defaultdict(list)
    roles: dict[tuple, str] = {}
    for r in rows:
        key = (r["dataset"], r["section"], r["entry"], r["metric"])
        groups[key].append(r["value"])
        roles[key] = r["role"]
    out = []
    for key, vals in sorted(groups.items()):
        mean, lo, hi = bootstrap_ci(np.array(vals))
        out.append(
            {
                "dataset": key[0],
                "section": key[1],
                "entry": key[2],
                "role": roles[key],
                "metric": key[3],
                "mean": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "n": int(np.isfinite(vals).sum()),
            }
        )
    return out


def _per_scene(rows: list[dict], dataset: str, section: str, entry: str, metric: str) -> dict[str, float]:
    return {
        r["scene"]: r["value"]
        for r in rows
        if r["dataset"] == dataset and r["section"] == section and r["entry"] == entry and r["metric"] == metric
    }


def comparisons(rows: list[dict]) -> list[dict]:
    """Paired tests, one family per (dataset, section, metric), Holm-adjusted within the family."""
    entries: dict[tuple, set] = defaultdict(set)
    for r in rows:
        if r["role"] != "negative_control":
            entries[(r["dataset"], r["section"])].add(r["entry"])
    plans = []  # (section, ours, other, metric, lower_is_better)
    for (dataset, section), ents in entries.items():
        if section == "geometry":
            for metric, lib in TABLE_METRICS["geometry"]:
                if "candor/M_c" in ents:
                    plans.append((dataset, section, "candor/M_c", "candor/M_v", metric, lib))
                for e in ents:
                    if e.endswith("/certified"):
                        plans.append((dataset, section, e, e.split("/")[0], metric, lib))
                    elif "/" not in e and "candor/M_v" in ents:
                        plans.append((dataset, section, "candor/M_v", e, metric, lib))
        elif section in ("grasp", "object_grasp", "physics"):
            for metric, lib in TABLE_METRICS[section]:
                for e in ents:
                    mesh, conf = e.split("|")
                    if conf == "certificate" and mesh != "candor/M_v":  # the plug-in effect on another mesh
                        plans.append((dataset, section, e, f"{mesh}|quality", metric, lib))
                    if e != CANDOR_POLICY and CANDOR_POLICY in ents:
                        plans.append((dataset, section, CANDOR_POLICY, e, metric, lib))
        elif section in ("confidence", "thin"):
            for metric, lib in TABLE_METRICS[section]:
                for e in ents:
                    mesh, conf = e.split("|")
                    if conf != "certificate" and f"{mesh}|certificate" in ents:
                        plans.append((dataset, section, f"{mesh}|certificate", e, metric, lib))
    out = []
    for dataset, section, a, b, metric, lib in plans:
        va = _per_scene(rows, dataset, section, a, metric)
        vb = _per_scene(rows, dataset, section, b, metric)
        common = sorted(set(va) & set(vb))
        if not common:
            continue
        cmp = paired_comparison(np.array([va[s] for s in common]), np.array([vb[s] for s in common]), lib)
        out.append(
            {"dataset": dataset, "section": section, "metric": metric, "a": a, "b": b, "lower_is_better": lib, **cmp}
        )
    families: dict[tuple, dict[int, float]] = defaultdict(dict)
    for i, r in enumerate(out):
        families[(r["dataset"], r["section"], r["metric"])][i] = r["wilcoxon_p"]
    for fam in families.values():
        for i, p in holm({str(k): v for k, v in fam.items()}).items():
            out[int(i)]["wilcoxon_p_holm"] = p
    return out


PRETTY = {
    "candor": "$M_v$",
    "candor/M_v": "Classical MVS+Poisson ($M_v$)",
    "candor/M_c": "CANDOR collision mesh ($M_c$)",
    "delaunay": "Visibility Delaunay",
    "2dgs": "2DGS",
    "sugar": "SuGaR",
    "triposr": "TripoSR (neg. control)",
    "sfm": "SfM (shared)",
    "mvs": "PatchMatch MVS (shared)",
    "bayesrays": "Bayes' Rays",
    "vggt": "VGGT confidence",
}
PRETTY_CONF = {
    "quality": "no certificate",
    "certificate": "certificate (ours)",
    "random": "random",
    "view_count": "view count",
    "support_only": "view support only",
    "cloud_distance": "MVS-cloud distance",
    "poisson_density": "Poisson density",
    "bootstrap_poisson": "bootstrap Poisson",
    "bayesrays": "Bayes' Rays",
    "vggt": "VGGT confidence",
    "cert_without_support": "certificate w/o support",
    "cert_without_density": "certificate w/o density",
    "cert_without_normal": "certificate w/o normal",
    "cert_without_freespace": "certificate w/o free-space",
    "cert_without_gate": "certificate w/o view gate",
}


def pretty(entry: str) -> str:
    if "|" in entry:
        mesh, conf = entry.split("|")
        return f"{pretty(mesh)}: {PRETTY_CONF.get(conf, conf)}"
    if entry.endswith("/certified"):
        return f"{PRETTY.get(entry.split('/')[0], entry)} + certificate"
    if entry.endswith("/certify"):
        return f"certificate on {PRETTY.get(entry.split('/')[0], entry)}"
    return PRETTY.get(entry, entry)


def tex_escape(text: str) -> str:
    """Escape LaTeX specials outside $...$ (pretty names may contain math)."""
    parts = text.split("$")
    for i in range(0, len(parts), 2):
        parts[i] = (
            parts[i].replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
        )
    return "$".join(parts)


_CONF_ORDER = list(PRETTY_CONF)


def _entry_order(entry: str) -> tuple:
    """Ours first, then the plain mesh / policy, then alternatives in a fixed order."""
    mesh, _, conf = entry.partition("|")
    mesh_rank = 0 if mesh.startswith("candor") else 1
    if conf:
        conf_rank = _CONF_ORDER.index(conf) if conf in _CONF_ORDER else len(_CONF_ORDER)
    else:
        conf_rank = 1 if mesh.endswith("/certified") or mesh == "candor/M_c" else 0
    return (mesh_rank, mesh.split("/")[0], conf_rank, entry)


def _fmt(mean: float, lo: float, hi: float, scale: float, latex: bool) -> str:
    """Mean with its CI: on one line in Markdown, the CI below the mean in LaTeX."""
    if not np.isfinite(mean):
        return "--"
    m = f"{mean * scale:.3g}" if abs(mean * scale) < 100 else f"{mean * scale:.0f}"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return m
    ci = f"[{lo * scale:.3g}, {hi * scale:.3g}]"
    return rf"\begin{{tabular}}{{@{{}}r@{{}}}}{m}\\[-4pt]{{\tiny {ci}}}\end{{tabular}}" if latex else f"{m} {ci}"


MAIN_POLICIES = ("quality", "certificate", "view_count", "bootstrap_poisson", "bayesrays", "vggt")


def _in_main_table(section: str, entry: str) -> bool:
    """Rows of the compact ``<dataset>_<section>_main`` tables used in the paper body."""
    mesh, _, conf = entry.partition("|")
    if section in ("confidence", "thin"):
        return mesh == "candor" and not conf.startswith("cert_without")
    if section in ("grasp", "object_grasp", "physics"):
        return conf in (MAIN_POLICIES if mesh == "candor/M_v" else ("quality", "certificate"))
    return True


def write_tables(summary: list[dict], out_dir: Path) -> list[Path]:
    """Per (dataset, section): a full table and a compact ``_main`` one (fewer rows, no CIs in LaTeX); mm."""
    written = []
    for main in (False, True):
        written += _write_tables(summary, out_dir, main)
    return written


def _write_tables(summary: list[dict], out_dir: Path, main: bool) -> list[Path]:
    ensure_dir(out_dir)
    index = {(s["dataset"], s["section"], s["entry"], s["metric"]): s for s in summary}
    written = []
    datasets = sorted({s["dataset"] for s in summary})
    for dataset in datasets:
        for section, metrics in TABLE_METRICS.items():
            entries = sorted(
                {
                    s["entry"]
                    for s in summary
                    if s["dataset"] == dataset and s["section"] == section and s["role"] != "negative_control"
                },
                key=_entry_order,
            )
            if main:
                entries = [e for e in entries if _in_main_table(section, e)]
            if not entries:
                continue
            head = [m + (" (mm)" if m in DISTANCE_METRICS else "") + (" ↓" if lib else " ↑") for m, lib in metrics]
            tex_head = [
                METRIC_TEX.get(m, tex_escape(m))
                + (" (mm)" if m in DISTANCE_METRICS else "")
                + (r" $\downarrow$" if lib else r" $\uparrow$")
                for m, lib in metrics
            ]
            md = ["| " + " | ".join(["entry", "n", *head]) + " |", "|" + "---|" * (len(head) + 2)]
            tex = [
                r"\begin{tabular}{lr" + "r" * len(metrics) + "}",
                r"\toprule",
                " & ".join(["", "$n$", *tex_head]) + r" \\",
                r"\midrule",
            ]
            for e in entries:
                cells_md, cells_tex, ns = [], [], []
                for m, _ in metrics:
                    s = index.get((dataset, section, e, m))
                    scale = 1000.0 if m in DISTANCE_METRICS else 1.0
                    cells_md.append(_fmt(s["mean"], s["ci_lo"], s["ci_hi"], scale, False) if s else "--")
                    ci = (NAN, NAN) if main or not s else (s["ci_lo"], s["ci_hi"])
                    cells_tex.append(_fmt(s["mean"], *ci, scale, True) if s else "--")
                    if s:
                        ns.append(s["n"])
                n = "0" if not ns else str(ns[0]) if len(set(ns)) == 1 else f"{min(ns)}–{max(ns)}"
                md.append("| " + " | ".join([pretty(e), n, *cells_md]) + " |")
                tex.append(" & ".join([tex_escape(pretty(e)), n, *cells_tex]) + r" \\")
            tex += [r"\bottomrule", r"\end{tabular}"]
            stem = out_dir / f"{dataset}_{section}{'_main' if main else ''}"
            stem.with_suffix(".md").write_text("\n".join(md) + "\n")
            header = "% generated by `candor aggregate`; do not edit\n"
            stem.with_suffix(".tex").write_text(header + "\n".join(tex) + "\n")
            written += [stem.with_suffix(".md"), stem.with_suffix(".tex")]
    return written


ROBUSTNESS = (
    ("AP", "confidence", "candor|certificate", "ap_accurate"),
    ("AP, view count", "confidence", "candor|view_count", "ap_accurate"),
    ("Prec.@$\\tau$", "confidence", "candor|certificate", "precision_at_threshold"),
    ("Cov.@$\\tau$", "confidence", "candor|certificate", "coverage_at_threshold"),
    ("Success", "object_grasp", "candor/M_v|certificate", "yield_at_1"),
    ("Failure", "object_grasp", "candor/M_v|certificate", "failure_at_1"),
    ("Failure, no cert.", "object_grasp", "candor/M_v|quality", "failure_at_1"),
)
LOSO_KEYS = {"AP": "ap", "Prec.@$\\tau$": "precision", "Cov.@$\\tau$": "coverage"}


def write_robustness(runs: list[tuple[str, Path]], out: str | Path) -> Path:
    """One row per variant: (label, its summary.csv, or a weights.json whose leave-one-scene-out means are shown)."""
    lines = [r"\begin{tabular}{l" + "r" * len(ROBUSTNESS) + "}", r"\toprule"]
    lines += [" & ".join(["", *(c[0] for c in ROBUSTNESS)]) + r" \\", r"\midrule"]
    for label, path in runs:
        if path.suffix == ".json":
            loso = load_json(path)["loso"]
            values = [
                bootstrap_ci(np.array([s[LOSO_KEYS[c[0]]] for s in loso])) if c[0] in LOSO_KEYS else (NAN, NAN, NAN)
                for c in ROBUSTNESS
            ]
        else:
            with open(path) as f:
                rows = {(r["section"], r["entry"], r["metric"]): r for r in csv.DictReader(f)}
            values = [
                tuple(float(rows[c[1:]][k]) for k in ("mean", "ci_lo", "ci_hi")) if c[1:] in rows else (NAN, NAN, NAN)
                for c in ROBUSTNESS
            ]
        lines.append(" & ".join([tex_escape(label), *(_fmt(*v, 1.0, True) for v in values)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = Path(out)
    ensure_dir(out.parent)
    out.write_text("% generated by `candor robustness`; do not edit\n" + "\n".join(lines) + "\n")
    return out


def aggregate(scenes: list[Scene], out_dir: str | Path) -> dict:
    out_dir = ensure_dir(out_dir)
    rows, failures, missing = collect(scenes)
    summary = summarize(rows)
    comps = comparisons(rows)
    _write_csv(out_dir / "per_scene.csv", rows)
    _write_csv(out_dir / "summary.csv", summary)
    _write_csv(out_dir / "comparisons.csv", comps)
    _write_csv(out_dir / "failures.csv", failures)
    tables = write_tables(summary, out_dir / "tables")
    return {
        "n_scenes": len(scenes) - len(missing),
        "missing": missing,
        "n_failures": len(failures),
        "n_tables": len(tables),
    }
