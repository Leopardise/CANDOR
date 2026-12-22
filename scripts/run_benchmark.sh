#!/usr/bin/env bash
# The whole benchmark, one step after another (docs/GPU_RUNS.md explains each step).
#
#   bash scripts/run_benchmark.sh              # every step
#   bash scripts/run_benchmark.sh smoke        # only the named step(s)
#
# Steps: check synthetic smoke calibrate test graspnet scannet replica coverage poses transfer tables
# Resumable: finished stages are skipped. A failed scene or method is recorded in
# failures.csv and does not stop the run. A dataset that is not prepared is skipped.
# Env: DATA (data), RESULTS (results), PAPER (where `tables` puts the paper's inputs; $RESULTS/paper).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${DATA:-data}"
RESULTS="${RESULTS:-results}"
SPLITS=configs/splits
CFG="$RESULTS/benchmark.toml"
CANDOR_ONLY="$RESULTS/candor_only.toml" # robustness variants: no GPU baselines
STEPS=("$@")
[[ $# -eq 0 ]] && STEPS=(check synthetic smoke calibrate test graspnet scannet replica coverage poses transfer tables)
mkdir -p "$RESULTS"
sed "s#results/weights.json#$RESULTS/weights.json#" configs/benchmark.toml > "$CFG"
sed -e "s#^methods = .*#methods = [\"candor\"]#" -e "s#^external_confidences = .*#external_confidences = []#" "$CFG" > "$CANDOR_ONLY"

run() {  # exit code 3: finished, but some scenes failed; anything else is a crash and stops the script
  local code=0
  candor run "$@" || code=$?
  [[ $code -eq 0 ]] && return
  [[ $code -eq 3 ]] || { echo "candor run crashed (exit $code): $*" >&2; exit "$code"; }
  echo "WARNING: some scenes failed (listed in failures.csv after aggregation): candor run $*" >&2
}
report() {  # scenes split out [aggregate args]
  local scenes="$1" split="$2" out="$3"
  shift 3
  candor aggregate "$scenes" --split "$split" --out "$out" "$@"
}
bench() {  # dataset [run args]
  local ds="$1"
  shift
  if [[ ! -d "$DATA/$ds" ]]; then
    echo "SKIPPED $ds: $DATA/$ds not found (docs/DATASETS.md)" >&2
    return
  fi
  run "$DATA/$ds" --split "$SPLITS/${ds}_test.txt" --config "$CFG" "$@"
  report "$DATA/$ds" "$SPLITS/${ds}_test.txt" "$RESULTS/$ds"
  candor figures "$DATA/$ds" --split "$SPLITS/${ds}_test.txt" --summary "$RESULTS/$ds/summary.csv" --out "$RESULTS/$ds/figures"
}
prepare() {  # directory count seed yaw
  [[ -f "$DATA/$1/synth_$(printf %03d $(($3 + $2 - 1)))/scene.json" ]] ||
    candor prepare synthetic --out "$DATA/$1" --n "$2" --seed "$3" --yaw-span "$4"
}

step_check() { candor doctor --config configs/calibration.toml && candor doctor --config configs/default.toml; }
step_synthetic() {
  prepare synthetic 10 0 240
  prepare synthetic 40 100 240
  prepare synthetic120 40 100 120
  prepare synthetic360 40 100 360
}
step_smoke() {  # every method and estimator on one calibration scene; stops at the first failure
  sed "s#^weights_file = .*#weights_file = \"\"#" "$CFG" > "$RESULTS/smoke.toml"
  candor run "$DATA/synthetic/synth_000" --tag smoke --config "$RESULTS/smoke.toml" --physics --fail-fast
  candor aggregate "$DATA/synthetic/synth_000" --tag smoke --out "$RESULTS/smoke"
  if [[ -s "$RESULTS/smoke/failures.csv" ]]; then
    echo "SMOKE TEST FAILED:" >&2
    cat "$RESULTS/smoke/failures.csv" >&2
    exit 1
  fi
  echo "smoke test passed: every method and estimator ran"
}
step_calibrate() {
  run "$DATA/synthetic" --split "$SPLITS/synthetic_calib.txt" --config configs/calibration.toml
  candor calibrate "$DATA/synthetic" --split "$SPLITS/synthetic_calib.txt" --out "$RESULTS/weights.json"
}
step_test() { bench synthetic --physics; }
step_graspnet() { bench graspnet; }
step_scannet() { bench scannet; }
step_replica() { bench replica; }
step_coverage() {
  for yaw in 120 360; do
    run "$DATA/synthetic$yaw" --split "$SPLITS/synthetic_test.txt" --config "$CANDOR_ONLY" --physics
    report "$DATA/synthetic$yaw" "$SPLITS/synthetic_test.txt" "$RESULTS/synthetic$yaw"
  done
}
step_poses() {  # poses estimated by COLMAP instead of given
  run "$DATA/synthetic" --split "$SPLITS/synthetic_test.txt" --config "$CANDOR_ONLY" --protocol sfm --tag sfm
  report "$DATA/synthetic" "$SPLITS/synthetic_test.txt" "$RESULTS/synthetic_sfm" --tag sfm
}
step_transfer() {  # weights refitted on real data, leave-one-scene-out: the bound for synthetic weights
  for ds in graspnet scannet; do
    [[ -d "$DATA/$ds" ]] || continue
    candor calibrate "$DATA/$ds" --split "$SPLITS/${ds}_test.txt" --out "$RESULTS/$ds/weights_refit.json"
  done
}
step_tables() {  # robustness table, then everything the paper reads
  local rows=() ds
  add() { [[ -f "$2" ]] && rows+=("$1=$2") || echo "robustness table: no $2" >&2; }
  add "Orbit 120°" "$RESULTS/synthetic120/summary.csv"
  add "Orbit 240° (default)" "$RESULTS/synthetic/summary.csv"
  add "Orbit 360°" "$RESULTS/synthetic360/summary.csv"
  add "Orbit 240°, estimated poses" "$RESULTS/synthetic_sfm/summary.csv"
  for ds in graspnet scannet; do
    add "$ds, synthetic weights" "$RESULTS/$ds/summary.csv"
    add "$ds, refitted weights (LOSO)" "$RESULTS/$ds/weights_refit.json"
  done
  local out="${PAPER:-$RESULTS/paper}"
  mkdir -p "$out/tables" "$out/figures/results"
  candor robustness "${rows[@]}" --out "$out/tables/robustness.tex"
  for ds in synthetic graspnet scannet replica; do
    [[ -d "$RESULTS/$ds/tables" ]] || continue
    cp "$RESULTS/$ds"/tables/*.tex "$out/tables/"
    cp "$RESULTS/$ds"/figures/*.pdf "$out/figures/results/"
  done
}

for s in "${STEPS[@]}"; do
  declare -F "step_$s" > /dev/null || { echo "unknown step: $s" >&2; exit 2; }
done
for s in "${STEPS[@]}"; do
  echo "=== $s ($(date '+%F %T'))"
  "step_$s"
done
