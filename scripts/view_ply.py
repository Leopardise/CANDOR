#!/usr/bin/env bash
# Quick Open3D viewer for sparse / dense / mesh (needs a display).
# Usage: bash scripts/view_ply.py outputs/mesh/object_mesh.ply
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/scripts/_env.sh"
FILE="${1:-$ROOT/outputs/viz/sparse_cloud.ply}"
python - <<PY
import open3d as o3d
path = r"$FILE"
print("loading", path)
name = path.split("/")[-1]
g = None
if path.endswith(".ply") and "mesh" not in name:
    g = o3d.io.read_point_cloud(path)
if g is None or len(g.points) == 0:
    g = o3d.io.read_triangle_mesh(path)
    g.compute_vertex_normals()
    print("mesh tris", len(g.triangles))
else:
    print("points", len(g.points))
o3d.visualization.draw_geometries([g], window_name=path)
PY
