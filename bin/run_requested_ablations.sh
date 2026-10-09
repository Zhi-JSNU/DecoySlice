#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Reuse the same fair paper configuration used by the full DecoySlice model.
# The Python runner creates one derived config per seed and only overrides:
#   1) top-level seed
#   2) project.root = current PROJECT_ROOT
CONFIG="${CONFIG:-$PROJECT_ROOT/conf/experiment_paper_fair.yaml}"

# Each row in this CSV corresponds to one ablation model under one seed.
OUTPUT_CSV="${OUTPUT_CSV:-$PROJECT_ROOT/results/ablation_metrics/ablation_core_metrics_by_seed.csv}"

# Default seeds for every ablation model. Override with:
#   sudo -E SEEDS=1,2,3,4,5 bash bin/run_requested_ablations.sh
SEEDS="${SEEDS:-1,2,3,4,5}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$PROJECT_ROOT"

echo "[ABLATION-SUITE] project_root=$PROJECT_ROOT"
echo "[ABLATION-SUITE] config=$CONFIG"
echo "[ABLATION-SUITE] seeds=$SEEDS"
echo "[ABLATION-SUITE] output_csv=$OUTPUT_CSV"

"$PYTHON_BIN" "$PROJECT_ROOT/bin/run_requested_ablations_real.py" \
  --config "$CONFIG" \
  --seeds "$SEEDS" \
  --output-csv "$OUTPUT_CSV" \
  "$@"

