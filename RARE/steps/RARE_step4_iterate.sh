#!/usr/bin/env bash
# RARE_step4_iterate.sh -- additional RARE iterations after step 3.
#
# General command (all step scripts):  bash steps/RARE_stepN_name.sh
# Usage: bash steps/RARE_step4_iterate.sh [N]      (default N = 2 more iterations)
# Produces: one rcsf.inp + GRASP output per iteration
# Requires: step 3 finished
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$HERE/.." && pwd)"
ROOT="${RARE_WORK_DIR:-$CODE_DIR}"
cd "$ROOT"
. "$HERE/RARE_common.sh"

# MPI temporary files follow the current run directory.
export MPI_TMP="$PWD/tmp_mpi"
mkdir -p "$MPI_TMP"

ROUNDS="${1:-2}"
if ! [[ "$ROUNDS" =~ ^[0-9]+$ ]] || [ "$ROUNDS" -lt 1 ]; then
    die "usage: bash steps/RARE_step4_iterate.sh [N]  (N >= 1)"
fi

START="${STEP4_START:-1}"
LAST=$((START + ROUNDS - 1))

echo "== step 4: $ROUNDS more RARE iteration(s), logs $START..$LAST =="

require_file rcsf_aug_v4.npy

for i in $(seq "$START" "$LAST"); do
    echo
    echo "-- iteration $i (log suffix $i) --"

    SKIP_PICK=0
    if [ "${RESUME:-0}" -eq 1 ] &&
       [ -f "$(logfile step4_pick_${i}.log)" ] &&
       [ -f rcsf.inp ] &&
       { [ ! -f csfwgt_rmcdhf_mpi.dat ] || [ ! -f rmcdhf.sum ]; }; then
        SKIP_PICK=1
        echo "  resuming after RARE_pick.py; reusing rcsf.inp"
    fi

    if [ "$SKIP_PICK" -eq 0 ]; then
        require_file csfwgt_rmcdhf_mpi.dat
        require_file rmcdhf.sum
        "$PYTHON" "$CODE_DIR/RARE_pick.py" 2>&1 | tee "$(logfile step4_pick_${i}.log)"
    fi
    require_file rcsf.inp

    run_grasp "step4_grasp_${i}.log"
    verify_csfwgt

    "$PYTHON" "$CODE_DIR/RARE_check_energy.py" 2>&1 | tee "$(logfile step4_check_${i}.log)"
done

if [ "${STEP4_NO_DONE:-0}" -eq 0 ]; then
    mark_done step4.done
fi
if [ -n "$LOG_DIR" ]; then
    echo "  done; check $LOG_DIR/step4_check_*.log against expected.txt."
else
    echo "  done; compare the printed check_energy output with expected.txt."
fi
echo "  next: bash steps/RARE_step5_trim.sh   (optional)"
