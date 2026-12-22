#!/usr/bin/env bash
# Clone the official baseline repositories into baselines/repos/ and apply the
# compatibility patches in baselines/patches/. Each baseline needs its own Python
# environment (CUDA extensions); see baselines/SETUP.md.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$REPO_ROOT/baselines/repos"
mkdir -p "$DEST"
clone() {  # url dir commit patch
  if [[ ! -d "$DEST/$2" ]]; then
    git clone "$1" "$DEST/$2"
    git -C "$DEST/$2" checkout -q "$3"
    git -C "$DEST/$2" submodule update --init --recursive
  fi
  if [[ -n "$4" ]]; then
    # patch(1) rather than git apply: some hunks touch files inside the repos' submodules.
    if (cd "$DEST/$2" && patch -p1 --forward --dry-run -s < "$REPO_ROOT/baselines/patches/$4" >/dev/null); then
      (cd "$DEST/$2" && patch -p1 --forward -s < "$REPO_ROOT/baselines/patches/$4")
      echo "applied $4"
    else
      echo "patch $4 does not apply cleanly (already applied, or upstream changed); review it by hand" >&2
    fi
  fi
  echo "$2 $(git -C "$DEST/$2" rev-parse HEAD)" >> "$DEST/VERSIONS.txt"
}
: > "$DEST/VERSIONS.txt"
clone https://github.com/hbb1/2d-gaussian-splatting.git 2d-gaussian-splatting f3e3b9fa67bbd1c75e05167ff37391d8dab2a678 2d_gaussian_splatting.patch
clone https://github.com/Anttwo/SuGaR.git SuGaR 7c10c4ae4a267dece512f5c7f40ed212a0a2ab44 sugar.patch
clone https://github.com/VAST-AI-Research/TripoSR.git TripoSR 107cefdc244c39106fa830359024f6a2f1c78871 triposr.patch
clone https://github.com/BayesRays/BayesRays.git BayesRays edd549e323654c26d52797e43ef17de842befeef ""
clone https://github.com/facebookresearch/vggt.git vggt a288dd0f14786c93483e45524328726ab7b1b4ce ""
echo "commits recorded in $DEST/VERSIONS.txt"
