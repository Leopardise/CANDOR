"""Alternative per-face confidence estimators (baselines for the certificate).

The certificate is a *confidence estimator*: its job is to rank faces of a
reconstruction by how much they can be trusted for contact. Its value is only
meaningful relative to other training-free estimators computed from the same
inputs. Every function returns scores in [0, 1], higher = more trustworthy.
Two published estimators that need a GPU (Bayes' Rays, VGGT confidence) are in
:mod:`candor.estimators`.

random            uniform noise; the chance floor.
view_count        the number of views that agree with the face in depth, k/(k+2).
support_only      the certificate's view-support term alone (is it just a view
                  count?).
cloud_distance    exp(-d/sigma), d = distance from the face to the nearest MVS
                  point; the usual "trim faces far from the input" heuristic.
poisson_density   Poisson's own per-vertex sample density (the standard
                  screened-Poisson trimming signal), rank-normalised.
bootstrap_poisson agreement across Poisson meshes rebuilt from bootstrap
                  resamples of the MVS cloud; a post-hoc, training-free
                  epistemic-uncertainty estimate in the spirit of
                  perturbation-based methods such as Bayes' Rays.

``term_ablations`` adds the certificate with one Eq. 1 term removed
(``cert_without_<term>``, all other weights unchanged) and without the view gate
(``cert_without_gate``).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from .certificate import Evidence, combine
from .config import PoissonConfig
from .geometry import TriMesh
from .raycast import RayCaster
from .reconstruct import poisson_mesh


def random_scores(mesh: TriMesh, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random(mesh.n_faces)


def view_count_scores(n_observed: np.ndarray) -> np.ndarray:
    k = np.asarray(n_observed, dtype=np.float64)
    return k / (k + 2.0)


def break_ties(score: np.ndarray, seed: int = 0) -> np.ndarray:
    """Order equal scores at random (tiny seeded jitter, far below any score step).

    Count-based scores take few distinct values. Without this, "the most
    confident x% of the area" would keep whole tied groups and hence more area
    than the certificate it is compared with.
    """
    return np.asarray(score, dtype=np.float64) + 1e-9 * np.random.default_rng(seed).random(len(score))


def cloud_distance_scores(mesh: TriMesh, evidence: Evidence, sigma_spacings: float = 2.0) -> np.ndarray:
    if len(evidence.points) == 0:
        return np.zeros(mesh.n_faces)
    d, _ = evidence.tree.query(mesh.face_centers(), k=1, workers=-1)
    return np.exp(-d / max(sigma_spacings * evidence.spacing, 1e-12))


def poisson_density_scores(mesh: TriMesh, vertex_density: np.ndarray) -> np.ndarray:
    if len(vertex_density) != len(mesh.vertices):
        raise ValueError("vertex_density must have one value per mesh vertex")
    face_density = vertex_density[mesh.faces].mean(axis=1)
    return (rankdata(face_density) - 1) / max(len(face_density) - 1, 1)


def bootstrap_meshes(
    evidence: Evidence, poisson_cfg: PoissonConfig, n_meshes: int = 5, fraction: float = 0.7, seed: int = 0
) -> list[TriMesh]:
    """Poisson meshes rebuilt from random subsets of the MVS cloud (computed once per scene)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_meshes):
        idx = rng.choice(len(evidence.points), int(fraction * len(evidence.points)), replace=False)
        normals = evidence.normals[idx] if evidence.normals is not None else None
        try:
            mesh, _ = poisson_mesh(evidence.points[idx], normals, poisson_cfg, evidence.cameras)
        except ValueError:
            continue
        if not mesh.is_empty:
            out.append(mesh)
    return out


def bootstrap_poisson_scores(mesh: TriMesh, boots: list[TriMesh], spacing: float) -> np.ndarray:
    """exp(-d/2s), d = largest distance from a face to any bootstrap mesh (disagreement)."""
    if not boots:
        return np.zeros(mesh.n_faces)
    centers = mesh.face_centers()
    spread = np.max(np.stack([RayCaster(b).distance(centers) for b in boots]), axis=0)
    return np.exp(-spread / max(2.0 * spacing, 1e-12))


def compute_baseline_confidences(
    names: tuple[str, ...] | list[str],
    mesh: TriMesh,
    evidence: Evidence,
    certificate_components: dict[str, np.ndarray] | None,
    vertex_density: np.ndarray | None,
    boots: list[TriMesh] | None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Every requested baseline that the available inputs allow (others are skipped)."""
    out: dict[str, np.ndarray] = {}
    for name in names:
        if name == "random":
            out[name] = random_scores(mesh, seed)
        elif name == "view_count" and certificate_components is not None:
            out[name] = view_count_scores(certificate_components["n_observed"])
        elif name == "support_only" and certificate_components is not None:
            out[name] = np.asarray(certificate_components["support"], dtype=np.float64)
        elif name == "cloud_distance":
            out[name] = cloud_distance_scores(mesh, evidence)
        elif name == "poisson_density" and vertex_density is not None and len(vertex_density) == len(mesh.vertices):
            out[name] = poisson_density_scores(mesh, vertex_density)
        elif name == "bootstrap_poisson" and boots:
            out[name] = bootstrap_poisson_scores(mesh, boots, evidence.spacing)
    return out


TERMS = ("support", "density", "normal", "freespace")


def term_ablations(components: dict[str, np.ndarray], weights: tuple[float, float, float, float]) -> dict:
    """The certificate recomputed with each term's weight set to zero in turn."""
    out = {}
    for i, term in enumerate(TERMS):
        w = list(weights)
        w[i] = 0.0
        out[f"cert_without_{term}"] = combine(components, tuple(w))
    if "gate" in components:
        out["cert_without_gate"] = combine({k: v for k, v in components.items() if k != "gate"}, weights)
    return out
