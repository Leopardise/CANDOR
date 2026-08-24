#!/usr/bin/env bash
# Shared env bootstrap for pipeline scripts.
# shellcheck disable=SC1090,SC1091
_real2sim_activate() {
  if ! command -v conda >/dev/null 2>&1; then
    for c in \
      "${CONDA_ROOT:-}/etc/profile.d/conda.sh" \
      "$HOME/miniconda3/etc/profile.d/conda.sh" \
      "$HOME/anaconda3/etc/profile.d/conda.sh" \
      "/opt/conda/etc/profile.d/conda.sh"; do
      [[ -f "$c" ]] && source "$c" && break
    done
  fi
  local env_name="${REAL2SIM_CONDA_ENV:-vggt-slam}"
  if command -v conda >/dev/null 2>&1; then
    conda activate "$env_name" 2>/dev/null || true
  fi
  # Optional HTTP proxy helper (if REAL2SIM_PROXY_SET or ~/scratch/proxy/set.sh exists)
  if [[ -f "${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh}" ]]; then
    # shellcheck disable=SC1091
    source "${REAL2SIM_PROXY_SET:-$HOME/scratch/proxy/set.sh}"
  fi
}
_real2sim_activate
