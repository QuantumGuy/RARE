#!/usr/bin/env bash
# RARE_step6_rci.sh -- optional final RCI with Breit and QED corrections.
#
# General command (all step scripts):  bash steps/RARE_stepN_name.sh
# Usage: bash steps/RARE_step6_rci.sh [RCI_INPUT]
# Requires: the final GRASP run (step 3, 4, or 5) and a user-supplied
#           RCI input deck.  If no argument is given, ./rci_input.txt or
#           inputs/rci_input.txt is used.  The package does not include one.
# Environment: MPIRUN=mpirun  NP=8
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

RCI_INPUT="${1:-${RCI_INPUT:-}}"
if [ -z "$RCI_INPUT" ]; then
    if [ -f rci_input.txt ]; then
        RCI_INPUT=rci_input.txt
    elif [ -f "$INPUT_DIR/rci_input.txt" ]; then
        RCI_INPUT="$INPUT_DIR/rci_input.txt"
    else
        RCI_INPUT=rci_input.txt
    fi
fi

echo "== step 6: final RCI (Breit + QED) =="

require_file rcsf.inp
if [ ! -f "$RCI_INPUT" ]; then
    die "RCI input deck not found: $RCI_INPUT
       supply your own input file and run: bash steps/RARE_step6_rci.sh FILE"
fi
require_cmd rsave
require_cmd rlevels
require_cmd rci_mpi

echo "  [rci] rsave pr"
rsave pr 2>&1 | tee "$(logfile step6_rsave.log)"

echo "  [rci] $MPIRUN -np $NP rci_mpi < $RCI_INPUT"
"$MPIRUN" -np "$NP" rci_mpi < "$RCI_INPUT" 2>&1 | tee "$(logfile step6_rci.log)"

echo "  [rci] rlevels pr.cm"
rlevels pr.cm 2>&1 | tee "$(logfile step6_rlevels.log)"

mark_done step6.done
if [ -n "$LOG_DIR" ]; then
    echo "  RCI done; the transition energy is in $LOG_DIR/step6_rci.log"
    echo "  and $LOG_DIR/step6_rlevels.log."
else
    echo "  RCI done; the transition energy is printed above."
fi
