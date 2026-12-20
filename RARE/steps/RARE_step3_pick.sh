#!/usr/bin/env bash
# RARE_step3_pick.sh -- first RARE iteration: train, rank, select, run GRASP.
#
# General command (all step scripts):  bash steps/RARE_stepN_name.sh
# Produces: a new rcsf.inp, csfwgt_rmcdhf_mpi.dat, rmcdhf.sum
# Requires: step 2 outputs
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

echo "== step 3: first RARE iteration =="

require_file rcsf_aug_v4.npy

RESUME_AFTER_PICK=0
if [ "${RESUME:-0}" -eq 1 ] &&
   [ -f "$(logfile step3_pick.log)" ] && [ -f rcsf.inp ] &&
   { [ ! -f csfwgt_rmcdhf_mpi.dat ] || [ ! -f rmcdhf.sum ]; }; then
    RESUME_AFTER_PICK=1
    echo "  resuming step 3 after RARE_pick.py; reusing rcsf.inp"
fi

if [ "$RESUME_AFTER_PICK" -eq 0 ]; then
    require_file csfwgt_rmcdhf_mpi.dat
    require_file rmcdhf.sum
    "$PYTHON" "$CODE_DIR/RARE_pick.py" 2>&1 | tee "$(logfile step3_pick.log)"
fi
require_file rcsf.inp

run_grasp step3_grasp.log
verify_csfwgt

"$PYTHON" "$CODE_DIR/RARE_check_energy.py" 2>&1 | tee "$(logfile step3_check.log)"

echo "  first expansion done; compare with expected.txt."
mark_done step3.done
echo "  next: bash steps/RARE_step4_iterate.sh 2   (or bash steps/RARE_step5_trim.sh)"
