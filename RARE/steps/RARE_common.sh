#!/usr/bin/env bash
# RARE_common.sh -- shared helpers for the numbered RARE step scripts.
#
# This file is sourced by RARE_stepN_*.sh; it is not run directly.
#
# General command for every step script:
#     ./RARE_stepN_name.sh
#
# Environment overrides:
#     PYTHON=python3  SMALLGEN=inputs/smallgen  BIGGEN=inputs/biggen
#     MPIRUN=mpirun   NP=8  LOG_DIR=logs
# ---------------------------------------------------------------------------
set -euo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${RARE_WORK_DIR:-$CODE_DIR}"
export CODE_DIR WORK_DIR
export RARE_CODE_DIR="$CODE_DIR" RARE_WORK_DIR="$WORK_DIR"

# Per-work-directory overrides.  Keep these out of the shared RARE source.
if [ -f "$WORK_DIR/rare_config.sh" ]; then
    set -a
    . "$WORK_DIR/rare_config.sh"
    set +a
fi
export PYTHONPATH="$CODE_DIR${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-python}"
SMALLGEN="${SMALLGEN:-inputs/smallgen}"
BIGGEN="${BIGGEN:-inputs/biggen}"
MPIRUN="${MPIRUN:-mpirun}"
NP="${NP:-8}"
LOG_DIR="${LOG_DIR-logs}"
INPUT_DIR="${INPUT_DIR:-$WORK_DIR/inputs}"

# GRASP support files must also exist in the run directory.  Link them from
# inputs/ every time a step starts, so --resume works even when step 1 is skipped.
for name in isodata rwfn.prim.inp run_grasp.sh; do
    if [ ! -e "$name" ] && [ -f "$INPUT_DIR/$name" ]; then
        ln -sf "$INPUT_DIR/$name" "$name"
    fi
done

# MPI temporary files follow the current run directory.
MPI_TMP="${MPI_TMP:-$PWD/tmp_mpi}"
export MPI_TMP
mkdir -p "$MPI_TMP"

die() { echo "ERROR: $*" >&2; exit 1; }

# Logs go to $LOG_DIR (default: logs).  Set LOG_DIR= (empty) to disable them.
logfile() {
    if [ -z "$LOG_DIR" ]; then
        printf '/dev/null'
    else
        mkdir -p "$LOG_DIR"
        printf '%s/%s' "$LOG_DIR" "$1"
    fi
}

# Completion marker for --resume; only meaningful when logs are enabled.
mark_done() {
    [ -n "$LOG_DIR" ] || return 0
    mkdir -p "$LOG_DIR"
    : > "$LOG_DIR/$1"
}

require_file() {
    [ -f "$1" ] || die "missing file: $1"
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "command not found: $1"
}

# Copy the two GRASP outputs from tmp_mpi/000/ into the working directory.
collect_grasp() {
    local f
    for f in csfwgt_rmcdhf_mpi.dat rmcdhf.sum; do
        if [ -f "tmp_mpi/000/$f" ]; then
            cp -f "tmp_mpi/000/$f" "$f"
        elif [ -f "$f" ]; then
            :                       # GRASP wrote it here directly
        else
            die "GRASP output $f not found in tmp_mpi/000/ or ."
        fi
    done
}

# Remove the previous outputs, run GRASP, and collect the new ones.
run_grasp() {
    local name="${1:-grasp.log}"
    local log
    log="$(logfile "$name")"
    rm -f csfwgt_rmcdhf_mpi.dat rmcdhf.sum
    echo "  [grasp] sh run_grasp.sh"
    if [ -n "$LOG_DIR" ]; then
        echo "          log: $log"
    fi
    sh run_grasp.sh 2>&1 | tee "$log"
    collect_grasp
}

# csfwgt must have one row per CSF in rcsf.inp, and sum(c^2) must equal the
# number of (J,pi) blocks (one normalised ASF per block).
verify_csfwgt() {
    "$PYTHON" - <<'PY'
import sys
import numpy as np
from RARE_grasp_blocks import scan_csf_file

blocks = scan_csf_file("rcsf.inp")
n_csf = sum(b.n_csf for b in blocks)
try:
    v = np.loadtxt("csfwgt_rmcdhf_mpi.dat")
except Exception as exc:
    sys.exit(f"ERROR: cannot read csfwgt_rmcdhf_mpi.dat: {exc}")
v = np.asarray(v).ravel()
if len(v) != n_csf:
    sys.exit(f"ERROR: csfwgt rows = {len(v)}, rcsf.inp CSFs = {n_csf}")
s = float((v * v).sum())
if abs(s - len(blocks)) > 1e-6:
    sys.exit(f"ERROR: sum(c^2) = {s:.6f}, expected {len(blocks)} levels")
print(f"  [check] csfwgt rows = {len(v)}; sum(c^2) = {s:.6f} "
      f"({len(blocks)} blocks)")
PY
}
