#!/usr/bin/env bash
# Paper experiments: synthetic GT + ScanNet GT + Buddha real capture.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda activate vggt-slam 2>/dev/null || true
fi
PYTHON="${PYTHON:-python}"

EXP="$ROOT/outputs/contact_cert/paper"
mkdir -p "$EXP"

echo "=== [1/3] Synthetic GT benchmark ==="
"$PYTHON" scripts/13_make_synth_gt.py \
  --out_dir "$EXP/synth_gt" \
  --n_cameras 18 \
  --yaw_span_deg 220 \
  --poisson_depth 8

echo "=== [2/3] ScanNet GT stress-test ==="
if [[ -f $HOME/scratch/dataset_negroni/scannet/scans/scene0000_00/scene0000_00_vh_clean_2.ply ]]; then
  "$PYTHON" scripts/14_scannet_contact_gt.py \
    --scene scene0000_00 \
    --out_dir "$EXP/scannet" \
    --n_cameras 16 \
    --yaw_span_deg 180 \
    --max_triangles 80000
else
  echo "[warn] ScanNet mesh missing — skip"
fi

echo "=== [3/3] Buddha real capture ==="
bash scripts/run_contact_cert_buddha.sh
# Copy buddha outputs into paper folder for convenience
mkdir -p "$EXP/buddha"
cp -a "$ROOT/outputs/contact_cert/buddha/." "$EXP/buddha/" 2>/dev/null || true

"$PYTHON" - <<'PY'
from pathlib import Path
import json
root = Path("outputs/contact_cert/paper")
lines = ["# Contact-Ready + Honest Certificates — experiment summary\n"]
synth = root / "synth_gt" / "table.md"
if synth.is_file():
    lines.append("## Synthetic GT\n")
    lines.append(synth.read_text())
sn = root / "scannet" / "scene0000_00" / "summary.json"
if sn.is_file():
    s = json.loads(sn.read_text())
    lines.append("\n## ScanNet scene0000_00\n")
    lines.append(f"- certificate AP: {s['certificate_quality']['ap']:.4f}\n")
    lines.append(f"- best F1: {s['certificate_quality']['best']['f1']:.4f}\n")
    lines.append(f"- certified frac: {s['certified_frac']:.4f}\n")
bud = root / "buddha" / "certificates" / "certificate_meta.json"
if bud.is_file():
    b = json.loads(bud.read_text())
    lines.append("\n## Buddha (real COLMAP+MVS+Poisson)\n")
    lines.append(f"- cameras: {b.get('n_cameras')}\n")
    lines.append(f"- certified frac: {b.get('certified_frac'):.4f}\n")
    lines.append(f"- cloud points: {b.get('n_cloud')}\n")
(root / "SUMMARY.md").write_text("".join(lines))
print("wrote", root / "SUMMARY.md")
PY

echo "Paper artifacts -> $EXP"
