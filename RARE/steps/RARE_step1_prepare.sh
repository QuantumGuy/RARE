#!/usr/bin/env bash
# RARE_step1_prepare.sh -- build rcsf.head and rcsf.full.
#
# General command (all step scripts):  bash steps/RARE_stepN_name.sh
# Produces: rcsf.head, rcsf.big, rcsf.full
# Requires: smallgen, biggen, rwfn.prim.inp, run_grasp.sh, isodata
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CODE_DIR="$(cd "$HERE/.." && pwd)"
ROOT="${RARE_WORK_DIR:-$CODE_DIR}"
cd "$ROOT"
. "$HERE/RARE_common.sh"

# Use the input decks from inputs/ unless the user supplied another path.
if [ ! -f "$SMALLGEN" ] && [ -f "$ROOT/smallgen" ]; then
    SMALLGEN="$ROOT/smallgen"
fi
if [ ! -f "$BIGGEN" ] && [ -f "$ROOT/biggen" ]; then
    BIGGEN="$ROOT/biggen"
fi

echo "== step 1: prepare CSF lists =="

require_cmd "$PYTHON"
require_cmd rcsfgenerate
require_cmd rcsfzerofirst
require_file "$SMALLGEN"
require_file "$BIGGEN"
require_file isodata
require_file rwfn.prim.inp
require_file run_grasp.sh

# smallgen -> rcsf.out -> rcsf.head
rcsfgenerate < "$SMALLGEN" 2>&1 | tee "$(logfile step1_smallgen.log)"
[ -s rcsf.out ] || die "rcsfgenerate did not write rcsf.out"
cp -f rcsf.out rcsf.head

# biggen -> rcsf.out -> rcsf.big
rcsfgenerate < "$BIGGEN" 2>&1 | tee "$(logfile step1_biggen.log)"
[ -s rcsf.out ] || die "rcsfgenerate did not write rcsf.out"
cp -f rcsf.out rcsf.big

# Put the principal CSFs first in every block: rcsf.head + rcsf.big -> rcsf.out
if ! rcsfzerofirst <<EOF 2>&1 | tee "$(logfile step1_rcsfzerofirst.log)"
rcsf.head
rcsf.big
EOF
then
    die "rcsfzerofirst failed; check its two input file names"
fi
[ -s rcsf.out ] || die "rcsfzerofirst did not write rcsf.out"
cp -f rcsf.out rcsf.full

# The block (J,pi) order must agree, and rcsf.full must contain each block of
# rcsf.head as its first records.
"$PYTHON" - <<'PY'
from RARE_grasp_blocks import scan_csf_file, parse_csf_blocks

head = scan_csf_file("rcsf.head")
full, meta = parse_csf_blocks("rcsf.full")

if [b.jp for b in head] != [b.jp for b in full]:
    raise SystemExit(
        "ERROR: (J,pi) blocks differ:\n"
        f"  rcsf.head: {[b.jp for b in head]}\n"
        f"  rcsf.full: {[b.jp for b in full]}")
for hb, fb in zip(head, full):
    if hb.n_csf > fb.n_csf:
        raise SystemExit(
            f"ERROR: block {hb.jp}: rcsf.head has {hb.n_csf} CSFs but "
            f"rcsf.full has only {fb.n_csf}")
if meta["stray_separators"]:
    raise SystemExit(f"ERROR: stray '*' separators at lines "
                     f"{meta['stray_separators']}")

print("  rcsf.full blocks: " +
      ", ".join(f"{b.jp}: {b.n_csf} CSF" for b in full))
print(f"  principal CSFs per block: "
      f"{[b.n_csf for b in head]}")
PY

echo "  wrote rcsf.head, rcsf.big, rcsf.full."
mark_done step1.done
echo "  next: bash steps/RARE_step2_initial_features.sh"
