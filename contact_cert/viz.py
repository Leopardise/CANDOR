"""Visualization helpers for certificates and contact bands."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from .io_utils import colorize_mesh_by_score, ensure_dir, face_centers_normals, save_mesh
from .contact_metrics import contact_band_mask, ContactEvalConfig


def save_certificate_figure(
    mesh: o3d.geometry.TriangleMesh,
    score: np.ndarray,
    out_path: Path | str,
    title: str = "Observation certificates",
) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    colored = colorize_mesh_by_score(mesh, score)
    save_mesh(out_path.with_suffix(".ply"), colored)

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].hist(score, bins=40, color="#2a9d8f", edgecolor="white")
    ax[0].set_xlabel("certificate score")
    ax[0].set_ylabel("faces")
    ax[0].set_title(title)
    # Cumulative certified fraction vs threshold.
    thrs = np.linspace(0, 1, 51)
    frac = [(score >= t).mean() for t in thrs]
    ax[1].plot(thrs, frac, color="#e76f51")
    ax[1].axvline(0.45, color="gray", ls="--", label="default thr")
    ax[1].set_xlabel("threshold")
    ax[1].set_ylabel("certified fraction")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_contact_band_mesh(
    mesh: o3d.geometry.TriangleMesh,
    out_path: Path | str,
    up: np.ndarray | None = None,
    cfg: ContactEvalConfig | None = None,
) -> None:
    """Color support band red, grasp band blue, other gray."""
    cfg = cfg or ContactEvalConfig()
    up = np.asarray(up if up is not None else [0, 0, 1], dtype=np.float64)
    centers, _ = face_centers_normals(mesh)
    support = contact_band_mask(centers, up, "support", cfg)
    grasp = contact_band_mask(centers, up, "grasp", cfg)
    faces = np.asarray(mesh.triangles)
    n_v = len(mesh.vertices)
    colors = np.full((n_v, 3), 0.7)
    # Paint vertices from face labels.
    for fi, f in enumerate(faces):
        if support[fi]:
            colors[f] = [0.85, 0.2, 0.2]
        elif grasp[fi]:
            colors[f] = [0.2, 0.4, 0.9]
    out = o3d.geometry.TriangleMesh(mesh)
    out.vertex_colors = o3d.utility.Vector3dVector(colors)
    save_mesh(out_path, out)


def save_metrics_bars(rows: list[dict], out_path: Path | str) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    labels = [r["object"] for r in rows]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(x - w, [r.get("all_support_ang") or 0 for r in rows], w, label="all faces")
    ax.bar(x, [r.get("cert_support_ang") or 0 for r in rows], w, label="certified")
    ax.bar(x + w, [r.get("uncert_support_ang") or 0 for r in rows], w, label="uncertified")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("support normal error (deg)")
    ax.set_title("Contact-band normal error: certified vs uncertified")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
