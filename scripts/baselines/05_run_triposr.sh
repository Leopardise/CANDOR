#!/usr/bin/env bash
# Official TripoSR generative single-view fill-in (VAST-AI-Research/TripoSR).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCENE_DIR="$(realpath "${1:?scene_dir}")"
OUT_DIR="$(realpath -m "${2:?out_dir}")"
# Portable Python: honor PY/REAL2SIM_PY, else GH200 real2sim_gh, else mojito vggt-slam, else PATH.
if [[ -n "${PY:-}" && -x "${PY}" ]]; then
  :
elif [[ -n "${REAL2SIM_PY:-}" && -x "${REAL2SIM_PY}" ]]; then
  PY="$REAL2SIM_PY"
elif [[ -x "${HOME}/rs3/envs/real2sim_gh311/bin/python" ]]; then
  PY="${HOME}/rs3/envs/real2sim_gh311/bin/python"
elif [[ -x "${HOME}/rs3/envs/real2sim_gh/bin/python" ]]; then
  PY="${HOME}/rs3/envs/real2sim_gh/bin/python"
elif [[ -x ${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python ]]; then
  # shellcheck disable=SC1091
  source ${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh} 2>/dev/null || true
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
    conda activate vggt-slam 2>/dev/null || true
  fi
  PY=${REAL2SIM_CONDA_ROOT:-$HOME/scratch/conda/envs}/vggt-slam/bin/python
else
  PY="$(command -v python3 || command -v python)"
fi
echo "[triposr] PY=$PY ROOT=$ROOT SCENE_DIR=$SCENE_DIR"

BL="$ROOT/baselines/TripoSR"
PRETRAINED="$BL/pretrained"
mkdir -p "$OUT_DIR"
IMG=$("$PY" - <<PY
from pathlib import Path
p=Path(r"""$SCENE_DIR""")/"images"
files=sorted(list(p.glob("*.jpg"))+list(p.glob("*.png"))+list(p.glob("*.JPG"))+list(p.glob("*.PNG"))+list(p.glob("*.jpeg"))+list(p.glob("*.JPEG"))) if p.is_dir() else []
print(str(files[len(files)//2]) if files else "")
PY
)
if [[ -z "$IMG" ]]; then
  echo "[triposr] ERROR: no image under $SCENE_DIR/images (dir=$([[ -d $SCENE_DIR/images ]] && echo yes || echo no); count=$(ls -1 "$SCENE_DIR/images" 2>/dev/null | wc -l))"
  exit 1
fi
cp -f "$IMG" "$OUT_DIR/input.png"
cd "$BL"
echo "[triposr] input=$IMG"
if [[ -f "$PRETRAINED/model.ckpt" && -f "$PRETRAINED/config.yaml" ]]; then
  MODEL_ARGS=(--pretrained-model-name-or-path "$PRETRAINED")
  echo "[triposr] using local weights $PRETRAINED"
else
  MODEL_ARGS=(--pretrained-model-name-or-path stabilityai/TripoSR)
  echo "[triposr] WARNING: local pretrained missing; will hit HuggingFace"
fi
"$PY" run.py "$OUT_DIR/input.png" --output-dir "$OUT_DIR/triposr" --mc-resolution 128 \
  --model-save-format obj \
  "${MODEL_ARGS[@]}" \
  2>&1 | tee "$OUT_DIR/triposr.log"

MESH=$(find "$OUT_DIR/triposr" -type f \( -name '*.obj' -o -name '*.ply' \) | head -1 || true)
if [[ -n "${MESH:-}" ]]; then
  "$PY" - <<PY
import json
from pathlib import Path
import numpy as np
import open3d as o3d

scene = Path("""$SCENE_DIR""")
out = Path("""$OUT_DIR""")
raw = o3d.io.read_triangle_mesh("""$MESH""")
o3d.io.write_triangle_mesh(str(out / "mesh_raw_canonical.ply"), raw)

# Align TripoSR canonical frame -> scene frame (GT preferred, else ours).
ref_path = scene / "gt" / "gt_mesh.ply"
if not ref_path.is_file():
    ref_path = (
        Path("""$ROOT""")
        / "outputs/baselines_compare/methods/ours_contact_cert"
        / scene.name
        / "mesh.ply"
    )
aligned = raw
align_info = {"aligned": False, "ref": None}
if ref_path.is_file() and len(raw.triangles) > 0:
    ref = o3d.io.read_triangle_mesh(str(ref_path))
    src = raw.sample_points_uniformly(20000)
    tgt = ref.sample_points_uniformly(20000)
    # scale: match median radii after centering
    sa, ta = np.asarray(src.points), np.asarray(tgt.points)
    ca, ct = sa.mean(0), ta.mean(0)
    ra = np.median(np.linalg.norm(sa - ca, axis=1)) + 1e-12
    rt = np.median(np.linalg.norm(ta - ct, axis=1)) + 1e-12
    s = float(rt / ra)
    src.scale(s, center=ca)
    src.translate(ct - ca)
    # ICP refine
    reg = o3d.pipelines.registration.registration_icp(
        src,
        tgt,
        max_correspondence_distance=float(rt) * 0.2,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    T = reg.transformation.copy()
    # apply scale about ca then T
    aligned = o3d.geometry.TriangleMesh(raw)
    aligned.scale(s, center=ca)
    aligned.translate(ct - ca)
    aligned.transform(T)
    align_info = {
        "aligned": True,
        "ref": str(ref_path),
        "scale": s,
        "fitness": float(reg.fitness),
        "rmse": float(reg.inlier_rmse),
    }
    print("aligned", align_info)

o3d.io.write_triangle_mesh(str(out / "mesh.ply"), aligned)
print("wrote mesh tris", len(aligned.triangles))
(out / "align.json").write_text(json.dumps(align_info, indent=2))
PY
fi
"$PY" - <<PY
import json
from pathlib import Path
out=Path("$OUT_DIR")
(out/"summary.json").write_text(json.dumps({
  "method":"triposr_official_generative",
  "repo":"https://github.com/VAST-AI-Research/TripoSR",
  "scene": Path("$SCENE_DIR").name,
  "input": "$IMG",
  "mesh": str(out/"mesh.ply") if (out/"mesh.ply").is_file() else None,
  "pretrained": "$PRETRAINED",
  "note": "Official TripoSR single-view generative reconstruction; ICP+scale aligned to GT/ours for metrics",
}, indent=2))
PY
