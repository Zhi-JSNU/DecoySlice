#!/usr/bin/env bash
set -euo pipefail

# paper = 主线默认（YAML: freeze_actor_online=true）；paper_legacy = 旧口径（actor 在线更新）
MODES=("paper" "paper_legacy" "no_online" "no_lambda" "throttle_only")
REPEATS=3
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ENTRY="$PROJECT_ROOT/bin/run_pipeline_real.py"
LOG_DIR="$PROJECT_ROOT/logs/batch_logs"
mkdir -p "$LOG_DIR"

TOTAL=$(( ${#MODES[@]} * REPEATS ))
RUN=0
FAILED=0
START_TS=$(date +%s)

echo "========================================================"
echo "  Ablation Batch Run"
echo "  Modes   : ${MODES[*]}"
echo "  Repeats : $REPEATS each  (total $TOTAL runs)"
echo "  Log dir : $LOG_DIR"
echo "========================================================"
echo ""

for mode in "${MODES[@]}"; do
    for i in $(seq 1 $REPEATS); do
        RUN=$((RUN + 1))
        TAG="${mode}_r${i}"
        LOGFILE="$LOG_DIR/${TAG}_$(date +%Y%m%d-%H%M%S).log"

        echo "------------------------------------------------------------"
        echo "[$RUN/$TOTAL] ablation=$mode  repeat=$i/$REPEATS"
        echo "  log => $LOGFILE"
        echo "------------------------------------------------------------"

        if sudo -E python3 "$ENTRY" --ablation "$mode" 2>&1 | tee "$LOGFILE"; then
            echo "[OK] $TAG finished"
        else
            echo "[FAIL] $TAG exited with error (see log)"
            FAILED=$((FAILED + 1))
        fi

        echo ""
    done
done

END_TS=$(date +%s)
ELAPSED=$(( END_TS - START_TS ))
MINS=$(( ELAPSED / 60 ))
SECS=$(( ELAPSED % 60 ))

echo "========================================================"
echo "  Batch Complete"
echo "  Total : $TOTAL runs   Failed : $FAILED"
echo "  Time  : ${MINS}m ${SECS}s"
echo "========================================================"

echo ""
echo "Generating summary..."
python3 "$PROJECT_ROOT/bin/summarize_runs.py" && echo "Summary done." || echo "Summary script failed."
