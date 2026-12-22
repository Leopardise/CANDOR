# Shared helpers for the baseline runners (sourced, not executed).
# Usage of every runner: run_<method>.sh DATA_DIR OUT_DIR
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$(cd "${1:?usage: $0 DATA_DIR OUT_DIR}" && pwd)"
mkdir -p "${2:?usage: $0 DATA_DIR OUT_DIR}"
OUT="$(cd "$2" && pwd)"
export CUDA_VISIBLE_DEVICES="${CANDOR_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
log() { echo "[$(date +%H:%M:%S)] $*"; }
