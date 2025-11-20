#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_ROOT="${1:-$REPO_ROOT/ray_experiment_runs}"
mkdir -p "$LOG_ROOT"

declare -a EXPERIMENTS=(
  "baseline_train python ray-train-data/ray-data-train.py"
  "tuning_search python ray-train-data/train-test.py"
  "full_pipeline python ray-data-train-tune/ray-data-train-tune.py"
)

run_experiment() {
  local label="$1"
  shift
  local log_file="$LOG_ROOT/$(date +%Y%m%d-%H%M%S)_${label}.log"
  echo "[INFO] Starting $label -> $log_file"
  (
    cd "$REPO_ROOT"
    "${@}"
  ) &>"$log_file"
  echo "[INFO] Completed $label"
}

for entry in "${EXPERIMENTS[@]}"; do
  label="${entry%% *}"
  cmd=( ${entry#* } )
  run_experiment "$label" "${cmd[@]}"
done

echo "[INFO] All experiments finished. Logs under $LOG_ROOT"
