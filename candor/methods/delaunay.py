"""Visibility-based surface reconstruction from the same MVS output as CANDOR.

COLMAP's ``delaunay_mesher`` labels a Delaunay tetrahedralisation of the fused
points as inside or outside by a graph cut over the lines of sight (Labatut et
al. 2007; Jancosek & Pajdla 2011). It is the classical way to use free-space
evidence while *building* a surface, on exactly the evidence that the
certificate uses *after* reconstruction.
"""

from __future__ import annotations

from ..io import load_mesh, save_mesh
from ..reconstruct import Colmap
from .base import Method, MethodInput, register


@register
class Delaunay(Method):
    name = "delaunay"
    role = "baseline"

    def run(self, inp: MethodInput) -> dict:
        colmap = Colmap(self.cfg.colmap, log_dir=inp.out_dir / "logs")
        raw = inp.out_dir / "raw_mesh.ply"
        colmap.run("delaunay_mesher", {"input_path": inp.dense_dir, "input_type": "dense", "output_path": raw})
        mesh = load_mesh(raw)
        save_mesh(inp.out_dir / "mesh.ply", mesh)
        return {"n_faces": int(mesh.n_faces)}
