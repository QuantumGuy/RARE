#!/usr/bin/env bash
# RARE_step5_trim.sh -- optional final trim and one confirming GRASP run.
#
# General command (all step scripts):  bash steps/RARE_stepN_name.sh
# Produces: a smaller rcsf.inp, csfwgt_rmcdhf_mpi.dat, rmcdhf.sum
# Requires: the last RARE iteration (step 3 or 4)
#
# RARE_trim.py always uses --auto-cutlog: per-block last-round cutlog minus 0.3.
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

TRIM_OPTS=(--auto-cutlog)

echo "== step 5: final trim =="

require_file rcsf_aug_v4.npy

RESUME_AFTER_TRIM=0
if [ "${RESUME:-0}" -eq 1 ] &&
   [ -f "$(logfile step5_trim.log)" ] && [ -f rcsf.inp ] &&
   { [ ! -f csfwgt_rmcdhf_mpi.dat ] || [ ! -f rmcdhf.sum ]; }; then
    RESUME_AFTER_TRIM=1
    echo "  resuming step 5 after RARE_trim.py; reusing rcsf.inp"
fi

if [ "$RESUME_AFTER_TRIM" -eq 0 ]; then
    require_file csfwgt_rmcdhf_mpi.dat
    "$PYTHON" "$CODE_DIR/RARE_block_stats.py" csfwgt_rmcdhf_mpi.dat 2>&1 | tee "$(logfile step5_block_stats.log)"
    "$PYTHON" "$CODE_DIR/RARE_trim.py" --dry-run "${TRIM_OPTS[@]}" 2>&1 | tee "$(logfile step5_trim_dry.log)"
    "$PYTHON" "$CODE_DIR/RARE_trim.py" "${TRIM_OPTS[@]}" 2>&1 | tee "$(logfile step5_trim.log)"
fi
require_file rcsf.inp

run_grasp step5_grasp_trim.log
verify_csfwgt

"$PYTHON" "$CODE_DIR/RARE_check_energy.py" 2>&1 | tee "$(logfile step5_check_trim.log)"

echo "  trim done; the target energies should move by about 0.03 meV."
mark_done step5.done
echo "  next: bash steps/RARE_step6_rci.sh YOUR_RCI_INPUT   (optional, manual)"
