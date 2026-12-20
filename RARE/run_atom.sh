#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_atom.sh -- complete RARE workflow for a user-supplied atom.
#
# This is the generic driver for a fixed RARE source tree.  Run it from a
# per-atom work directory that contains inputs/ (smallgen, biggen,
# rwfn.prim.inp, run_grasp.sh, isodata) and optionally rare_config.sh.
# The source, steps, and Python modules stay in this directory.
#
# Install it once as a command that works from any directory:
#   sudo ln -sf /path/to/RARE/run_atom.sh /usr/local/bin/run_atom
# Then run `run_atom` from each work directory.
#
# Run it with no arguments in a terminal for a short interactive setup;
# it writes rare_config.sh, prints the equivalent command, and offers to
# run it.  The workflow ends with the MCDHF expansion.  Final RCI is an
# optional manual step: supply your own input deck and run
# steps/RARE_step6_rci.sh.
#
# The Pr9+ example uses run_test.sh, which supplies three rounds.
#
# Parameters normally edited for a new atom:
#   ROUNDS       maximum number of RARE expansions, including step 3.
#                There is no universal default; pass --rounds N or set
#                ROUNDS.  run_test.sh supplies 3 for the Pr9+ example.
#   PYTHON       Python executable, e.g. python3.
#   LOG_DIR      log directory; empty string disables log files.
#   WORKFLOW_NAME  label shown in the banner.
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
CODE_DIR="$HERE"
WORK_DIR="${WORK_DIR:-$PWD}"

WORKFLOW_NAME="${WORKFLOW_NAME:-user atom}"
PROG="${PROG:-$(basename "$0")}"
export WORKFLOW_NAME PROG

PYTHON="${PYTHON:-python}"
LOG_DIR="${LOG_DIR-logs}"
export PYTHON LOG_DIR
ROUNDS="${ROUNDS:-}"
CLEAN=0
DO_TRIM=0
STOP_ON_CONVERGED=1
RESUME=0

usage() {
    cat <<EOF
Usage: bash $PROG [options]

  --rounds N     total RARE iterations, including step 3 (run_atom.sh:
                 required for a new atom; run_test.sh: default 3)
  --workdir DIR  calculation directory (default: current directory)
  --resume       skip steps whose logs/stepN.done marker exists
  --clean        remove previous generated files before starting
  --trim         run RARE_step5_trim.sh after the iterations
  -h, --help     show this help

Required inputs (in inputs/):
  smallgen  biggen  rwfn.prim.inp  run_grasp.sh  isodata

Step 4 stops early when RARE_check_energy.py reports convergence; if the
criterion is not met, it runs all --rounds-1 iterations.  Logs go to
logs/ by default; run with LOG_DIR= (empty) to disable log files.
EOF
}

show_intro() {
    cat <<'EOF'
============================================================
RARE: Reference-Anchored Ranking Estimator
Neural-network-guided CSF selection for GRASP2018
============================================================

Workflow:
  step 1  generate the full CSF pool from smallgen and biggen
  step 2  random initial set, first MCDHF run, RARE features
  step 3  first selection round: train, rank, MCDHF, check energy
  step 4  repeat step 3 with a looser cutlog until convergence
  step 5  optional final trim

One RARE round (steps 3 and 4):
  RARE_pick.py -> rcsf.inp -> rmcdhf_mpi -> RARE_check_energy.py

EOF
}

ask_yes() {
    local prompt="$1" ans
    while :; do
        printf '%s\n' "$prompt"
        IFS= read -r ans || exit 0
        ans="${ans//[[:space:]]/}"
        case "$ans" in
            [yY]) return 0 ;;
            [nN]) return 1 ;;
            *) echo "  please answer y or n" ;;
        esac
    done
}

# Ask for a number in [min, max].  Blank accepts the default; text such
# as "%", "meV", or spaces around the value is accepted; anything else
# is re-asked.
ask_number() {
    local prompt="$1" min="$2" max="$3" default="$4" ans
    while :; do
        printf '%s\n' "$prompt"
        IFS= read -r ans || exit 0
        ans="${ans//[[:space:]]/}"
        if [ -z "$ans" ]; then
            NUMBER_ANSWER="$default"
            return 0
        fi
        ans="${ans%\%}"
        case "$ans" in
            *[mM][eE][vV]) ans="${ans%???}" ;;
        esac
        if [[ "$ans" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] &&
           awk -v v="$ans" -v lo="$min" -v hi="$max" \
               'BEGIN { exit !(v >= lo && v <= hi) }'; then
            NUMBER_ANSWER="$ans"
            return 0
        fi
        echo "  enter a number between $min and $max, or press Enter for $default"
    done
}

# Ask for a positive number with no upper bound.  Blank accepts the
# default; non-numeric or non-positive answers are re-asked.
ask_positive() {
    local prompt="$1" default="$2" ans
    while :; do
        printf '%s\n' "$prompt"
        IFS= read -r ans || exit 0
        ans="${ans//[[:space:]]/}"
        if [ -z "$ans" ]; then
            NUMBER_ANSWER="$default"
            return 0
        fi
        ans="${ans%\%}"
        case "$ans" in
            *[mM][eE][vV]) ans="${ans%???}" ;;
        esac
        if [[ "$ans" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] &&
           awk -v v="$ans" 'BEGIN { exit !(v > 0) }'; then
            NUMBER_ANSWER="$ans"
            return 0
        fi
        echo "  enter a positive number in meV, or press Enter for $default"
    done
}

interactive_setup() {
    local rounds args=()
    local use_trim=0 use_clean=0 use_resume=0
    local frac label_first label_step top balance
    local succ_tol

    show_intro
    echo "RARE interactive setup"
    echo "----------------------"
    while :; do
        printf '%s\n' "Maximum RARE iterations, including step 3:"
        IFS= read -r rounds || exit 0
        if [[ "$rounds" =~ ^[0-9]+$ ]] && [ "$rounds" -ge 1 ]; then
            break
        fi
        echo "  enter a positive integer"
    done

    if ask_yes "Resume an interrupted run? (y/n)"; then
        use_resume=1
    elif ask_yes "Clean generated files first? (y/n)"; then
        use_clean=1
    fi

    echo
    echo "Per-atom settings (saved in $WORK_DIR/rare_config.sh):"
    echo "  (press Enter to use the default shown in parentheses)"
    ask_number "Initial random fraction in percent (1%-5%, default=1%):" 1 5 1
    frac=$(awk "BEGIN{printf \"%.10g\", $NUMBER_ANSWER / 100}")

    ask_number "LABEL_FIRST_FRAC (0.01-0.20, default=0.05):" 0.01 0.20 0.05
    label_first="$NUMBER_ANSWER"

    ask_number "LABEL_STEP (0.1-1.0, default=0.5):" 0.1 1.0 0.5
    label_step="$NUMBER_ANSWER"

    ask_number "PRED_TOP_FRACTION (0.06-0.20, default=0.10):" 0.06 0.20 0.10
    top="$NUMBER_ANSWER"

    ask_number "BALANCING_RATIO (0-1, default=0.5):" 0 1 0.5
    balance="$NUMBER_ANSWER"

    echo "energy convergence:"
    ask_positive "  SUCC_TOL_MEV (meV, default=10 meV):" 10
    succ_tol="$NUMBER_ANSWER"

    {
        printf 'RARE_INITIAL_RANDOM_FRAC=%s\n' "$frac"
        printf 'RARE_LABEL_FIRST_FRAC=%s\n' "$label_first"
        printf 'RARE_LABEL_STEP=%s\n' "$label_step"
        printf 'RARE_PRED_TOP_FRACTION=%s\n' "$top"
        printf 'RARE_BALANCING_RATIO=%s\n' "$balance"
        printf 'RARE_SUCC_TOL_MEV=%s\n' "$succ_tol"
    } > "$WORK_DIR/rare_config.sh"
    echo "  wrote $WORK_DIR/rare_config.sh"

    if ask_yes "Run final trim? (y/n)"; then
        use_trim=1
    fi

    args+=(--rounds "$rounds")
    [ "$use_resume" -eq 1 ] && args+=(--resume)
    [ "$use_clean" -eq 1 ] && args+=(--clean)
    [ "$use_trim" -eq 1 ] && args+=(--trim)

    echo
    echo "Equivalent command:"
    if [ "${PROG}" = "run_atom" ]; then
        printf '%q' "$PROG"
    else
        printf 'bash %q' "$HERE/run_atom.sh"
    fi
    printf ' %q' "${args[@]}"
    printf '\n\n'

    if ask_yes "Run now? (y/n)"; then
        export RARE_INTRO_SHOWN=1
        exec bash "$HERE/run_atom.sh" "${args[@]}"
    fi
    echo "Nothing was run.  Copy the command above when ready."
    exit 0
}

enter_workdir() {
    cd "$WORK_DIR"
    WORK_DIR="$PWD"
    export RARE_CODE_DIR="$CODE_DIR" RARE_WORK_DIR="$WORK_DIR"
    if [ -f "$WORK_DIR/rare_config.sh" ]; then
        set -a
        . "$WORK_DIR/rare_config.sh"
        set +a
    fi
}

enter_workdir

if [ $# -eq 0 ] && [ -z "${ROUNDS:-}" ]; then
    if [ -t 0 ]; then
        interactive_setup
    else
        echo "ERROR: no options and no interactive terminal."
        echo "       pass at least --rounds N, or see --help."
        exit 2
    fi
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --rounds) ROUNDS="${2:?--rounds needs a number}"; shift 2 ;;
        --workdir) WORK_DIR="${2:?--workdir needs a path}"; shift 2 ;;
        --stop-on-converged) shift ;;   # always on; kept for old commands
        --resume) RESUME=1; shift ;;
        --clean)  CLEAN=1; shift ;;
        --trim)   DO_TRIM=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option $1"; usage; exit 2 ;;
    esac
done

enter_workdir

if [ -z "$ROUNDS" ]; then
    echo "ERROR: --rounds N is required for a new atom"
    echo "       choose the maximum number of RARE expansions, e.g. --rounds 10"
    exit 2
fi
if ! [[ "$ROUNDS" =~ ^[0-9]+$ ]] || [ "$ROUNDS" -lt 1 ]; then
    echo "ERROR: --rounds must be a positive integer"
    exit 2
fi

if [ "$RESUME" -eq 1 ] && [ "$CLEAN" -eq 1 ]; then
    echo "ERROR: --resume and --clean cannot be used together"
    exit 2
fi
if [ "$RESUME" -eq 1 ] && [ -z "$LOG_DIR" ]; then
    echo "ERROR: --resume needs log markers; set LOG_DIR (default: logs)"
    exit 2
fi
export RESUME

if [ "${RARE_INTRO_SHOWN:-0}" -ne 1 ]; then
    show_intro
fi

if [ "$CLEAN" -eq 1 ]; then
    echo "Cleaning generated files (inputs and scripts are kept)..."
    rm -rf save_init_random_v4 save_cutlog_* save_top_* save_qladder_* \
           save_final_trim_v4 \
           rcsf.npy rcsf_aug.npy rcsf_aug_v4.npy \
           rcsf_aug_*ch*.npy csf_blocks.npz csf_block_id.npy \
           reference_occupancy.npy reference_occupancy_blocks.npy \
           reference_info.txt orbital_energies.txt csf_gap_eV.npy \
           rcsf.inp csfwgt_rmcdhf_mpi.dat rmcdhf.sum tmp_mpi \
           rcsf.head rcsf.full rcsf.big rcsf.out \
           logs step*.log
fi

echo "============================================================"
echo "RARE workflow: $WORKFLOW_NAME"
echo "  workdir   : $WORK_DIR"
echo "  code      : $CODE_DIR"
echo "  python    : $PYTHON"
echo "  rounds    : $ROUNDS (step 3 plus $((ROUNDS - 1)) in step 4)"
echo "  trim      : $DO_TRIM"
echo "  stop early: $STOP_ON_CONVERGED"
echo "  resume    : $RESUME"
echo "============================================================"

step_done() {
    [ -f "$LOG_DIR/$1" ]
}

count_step4_done() {
    local f base n count=0
    for f in "$LOG_DIR"/step4_check_*.log "$LOG_DIR"/round_*/step4_check_*.log; do
        [ -e "$f" ] || continue
        base="${f##*/}"
        n="${base#step4_check_}"; n="${n%.log}"
        if [[ "$n" =~ ^[0-9]+$ ]]; then
            count=$((count + 1))
        fi
    done
    echo "$count"
}

if [ "$RESUME" -eq 1 ] && step_done step1.done; then
    echo "step 1 already done; skipping."
else
    bash "$HERE/steps/RARE_step1_prepare.sh"
fi

if [ "$RESUME" -eq 1 ] && step_done step2.done; then
    echo "step 2 already done; skipping."
else
    bash "$HERE/steps/RARE_step2_initial_features.sh"
fi

if [ "$RESUME" -eq 1 ] && step_done step3.done; then
    echo "step 3 already done; skipping."
else
    bash "$HERE/steps/RARE_step3_pick.sh"
fi

STEP4_ROUNDS=$((ROUNDS - 1))
if [ "$STEP4_ROUNDS" -le 0 ]; then
    echo
    echo "step 4 skipped (--rounds 1)"
elif [ "$RESUME" -eq 1 ] && step_done step4.done; then
    echo "step 4 already done; skipping."
elif [ "$STOP_ON_CONVERGED" -eq 1 ]; then
    START4=1
    CONVERGED4=0
    if [ "$RESUME" -eq 1 ]; then
        DONE4="$(count_step4_done)"
        START4=$((DONE4 + 1))
        echo "step 4 resumes after $DONE4 completed round(s)."
    fi
    if [ "$START4" -le "$STEP4_ROUNDS" ]; then
        CHECK_LOG="$(mktemp)"
        for i in $(seq "$START4" "$STEP4_ROUNDS"); do
            if [ -n "$LOG_DIR" ]; then
                ROUND_LOG="$LOG_DIR/round_$i"
            else
                ROUND_LOG=""
            fi
            STEP4_NO_DONE=1 LOG_DIR="$ROUND_LOG" bash "$HERE/steps/RARE_step4_iterate.sh" 1

            "$PYTHON" "$HERE/RARE_check_energy.py" 2>&1 | tee "$CHECK_LOG"
            if grep -q "all blocks within tolerance" "$CHECK_LOG" &&
               ! grep -q "cannot compare" "$CHECK_LOG" &&
               ! grep -q "no previous round" "$CHECK_LOG"; then
                CONVERGED4=1
                echo "  convergence reached after $i additional iteration(s); stopping."
                break
            fi
        done
        rm -f "$CHECK_LOG"
    fi
    if [ "$CONVERGED4" -eq 1 ]; then
        if [ -n "$LOG_DIR" ]; then
            : > "$LOG_DIR/step4.done"
        fi
    else
        echo "  not converged within --rounds $ROUNDS; increase --rounds to continue."
    fi
else
    RUN_ROUNDS="$STEP4_ROUNDS"
    if [ "$RESUME" -eq 1 ]; then
        DONE4="$(count_step4_done)"
        RUN_ROUNDS=$((STEP4_ROUNDS - DONE4))
        if [ "$RUN_ROUNDS" -le 0 ]; then
            echo "step 4 already has $DONE4 completed round(s); skipping."
            if [ -n "$LOG_DIR" ]; then
                : > "$LOG_DIR/step4.done"
            fi
        fi
    fi
    if [ "$RUN_ROUNDS" -gt 0 ]; then
        if [ "$RESUME" -eq 1 ]; then
            STEP4_START=$((DONE4 + 1)) bash "$HERE/steps/RARE_step4_iterate.sh" "$RUN_ROUNDS"
        else
            bash "$HERE/steps/RARE_step4_iterate.sh" "$RUN_ROUNDS"
        fi
    fi
fi

if [ "$DO_TRIM" -eq 1 ]; then
    if [ "$RESUME" -eq 1 ] && step_done step5.done; then
        echo "step 5 already done; skipping."
    else
        bash "$HERE/steps/RARE_step5_trim.sh"
    fi
else
    echo
    echo "step 5 skipped (use --trim to run it)"
fi

echo
if [ -n "$LOG_DIR" ]; then
    echo "Done.  Logs: $LOG_DIR/"
else
    echo "Done.  No log files were written (set LOG_DIR=logs to keep them)."
fi
echo "The workflow ends here.  For optional RCI, supply your own input and run steps/RARE_step6_rci.sh."
