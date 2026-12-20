#!/usr/bin/env bash
# RARE_step2_initial_features.sh -- base features, first GRASP, seven channels.
#
# General command (all step scripts):  bash steps/RARE_stepN_name.sh
# Produces: rcsf.npy, csf_blocks.npz, csf_block_id.npy,
#           rcsf.inp, csfwgt_rmcdhf_mpi.dat, rmcdhf.sum,
#           reference_occupancy_blocks.npy, rcsf_aug_v4.npy, csf_gap_eV.npy
# Requires: rcsf.head, rcsf.full (step 1), rwfn.prim.inp, run_grasp.sh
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

echo "== step 2: initial set and seven-channel features =="

require_file rcsf.full
require_file rcsf.head
require_file rwfn.prim.inp
require_file run_grasp.sh

RESUME_AFTER_INIT=0
if [ "${RESUME:-0}" -eq 1 ] &&
   [ -f "$(logfile step2_initial.log)" ] &&
   [ -f rcsf.inp ] && [ -f rcsf.npy ] &&
   { [ ! -f csfwgt_rmcdhf_mpi.dat ] || [ ! -f rmcdhf.sum ]; }; then
    RESUME_AFTER_INIT=1
    echo "  resuming step 2 after RARE_initial.py; reusing rcsf.inp"
fi

# ---------------------------------------------------------------------------
# Three-channel base features
# ---------------------------------------------------------------------------
if [ "$RESUME_AFTER_INIT" -eq 0 ]; then
    "$PYTHON" "$CODE_DIR/RARE_gen_rcsf.py" 2>&1 | tee "$(logfile step2_gen_rcsf.log)"
fi

for f in rcsf.npy csf_blocks.npz csf_block_id.npy; do
    require_file "$f"
done

"$PYTHON" - <<'PY'
import numpy as np
from RARE_grasp_blocks import scan_csf_file

head = scan_csf_file("rcsf.head")
full = scan_csf_file("rcsf.full")
n_pool = sum(f.n_csf - h.n_csf for h, f in zip(head, full))
a = np.load("rcsf.npy", mmap_mode="r")
if a.shape[0] != n_pool:
    raise SystemExit(
        f"ERROR: rcsf.npy has {a.shape[0]} rows, expected {n_pool} pool CSFs")
print(f"  rcsf.npy: {a.shape}  ({n_pool} pool CSFs, "
      f"{len(full)} blocks)")
PY

# ---------------------------------------------------------------------------
# Random initial set + first GRASP
# ---------------------------------------------------------------------------
if [ "$RESUME_AFTER_INIT" -eq 0 ]; then
    "$PYTHON" "$CODE_DIR/RARE_initial.py" 2>&1 | tee "$(logfile step2_initial.log)"
fi
require_file rcsf.inp

run_grasp step2_grasp_initial.log
verify_csfwgt

"$PYTHON" "$CODE_DIR/RARE_check_energy.py" 2>&1 | tee "$(logfile step2_check_initial.log)"

# Keep a complete copy of the initial state for a later re-pick.
mkdir -p save_init_random_v4/arrays
cp -f rcsf.inp save_init_random_v4/arrays/rcsf.inp
cp -f csfwgt_rmcdhf_mpi.dat save_init_random_v4/arrays/csfwgt_rmcdhf_mpi.dat
cp -f rmcdhf.sum save_init_random_v4/arrays/rmcdhf.sum

# ---------------------------------------------------------------------------
# Seven-channel features
# ---------------------------------------------------------------------------
"$PYTHON" "$CODE_DIR/RARE_features.py" 2>&1 | tee "$(logfile step2_features.log)"

for f in reference_occupancy_blocks.npy rcsf_aug_v4.npy csf_gap_eV.npy; do
    require_file "$f"
done

"$PYTHON" - <<'PY'
import numpy as np
a = np.load("rcsf_aug_v4.npy", mmap_mode="r")
print(f"  rcsf_aug_v4.npy: {a.shape}  "
      f"({a.shape[1] // 7} orbitals x 7 channels)")
PY

echo "  initial GRASP and seven-channel features done."
mark_done step2.done
echo "  next: bash steps/RARE_step3_pick.sh"
