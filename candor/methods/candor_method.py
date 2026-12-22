"""CANDOR's reconstruction: screened Poisson on the shared MVS cloud.

The result M_v is the unmodified classical baseline. The certificate and the
asset split are computed by the ``certify`` stage, by the same code for this
mesh and for every other method's mesh.

Outputs in ``out_dir``: ``mesh.ply`` (M_v) and ``vertex_density.npy`` (Poisson's
per-vertex density, for the poisson_density baseline).
"""

from __future__ import annotations

import numpy as np

from ..certificate import load_evidence
from ..io import save_mesh
from ..reconstruct import poisson_mesh
from .base import Method, MethodInput, register


@register
class Candor(Method):
    name = "candor"
    role = "ours"

    def run(self, inp: MethodInput) -> dict:
        evidence = load_evidence(inp.dense_dir, self.cfg.certificate)
        mesh, density = poisson_mesh(evidence.points, evidence.normals, self.cfg.poisson, evidence.cameras)
        if mesh.is_empty:
            raise RuntimeError("Poisson produced an empty mesh")
        save_mesh(inp.out_dir / "mesh.ply", mesh)
        np.save(inp.out_dir / "vertex_density.npy", density.astype(np.float32))
        return {"n_faces": int(mesh.n_faces)}
