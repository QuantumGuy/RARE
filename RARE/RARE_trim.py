"""
RARE_trim.py — optional final trim of the computed CSF set.
=============================================================================
Run after the last iteration and its GRASP:

    python RARE_trim.py                              # global FINAL_CUTLOG
    python RARE_trim.py --auto-cutlog                 # per-block last rung minus 0.3
    python RARE_trim.py --cutlog -11.4               # override the global value
    python RARE_trim.py --block 1:-11.4 --block 2:-11.8
    python RARE_trim.py --dry-run                    # report only, save nothing

Trims the already computed set (onoff) to |c|^2 > 10^cutlog, writes a compact
rcsf.inp, and saves to save_final_trim_v4/.  A per-block cutlog can be given
when the blocks have very different tails; unlisted blocks use FINAL_CUTLOG.

Use RARE_block_stats.py to choose a value: its "cutlog" column (log10 of
min |c|^2) is the value to pass here
that keeps the corresponding top fraction of that block.
=============================================================================
"""
from RARE_sieve import *
import numpy as np
import os
import glob
import re
import sys

filenames = {
    "full_basis_npy": "rcsf_aug_v4.npy",
    "full_grasp_inp": "rcsf.full",
    "head_grasp_inp": "rcsf.head",
    "curr_grasp_inp": "rcsf.inp",
    "radial_wf": "rwfn.prim.inp",
    "grasp_out_weights": "csfwgt_rmcdhf_mpi.dat",
    "rmcdhf_sum": "rmcdhf.sum",
    "grasp_script": "run_grasp.sh",
}

FINAL_CUTLOG = -11.6
# Optional per-block overrides, e.g. {1: -11.4, 2: -11.8, 5: -12.0}.
# Blocks not listed use FINAL_CUTLOG.
FINAL_CUTLOG_BY_BLOCK = {}

SAVE_DIR = "save_final_trim_v4"


def parse_args(argv):
    cutlog = FINAL_CUTLOG
    by_block = dict(FINAL_CUTLOG_BY_BLOCK)
    dry = False
    auto = False
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--dry-run":
            dry = True; i += 1; continue
        if a == "--auto-cutlog":
            auto = True; i += 1; continue
        if a == "--cutlog" and i + 1 < len(argv):
            cutlog = float(argv[i + 1]); auto = False; i += 2; continue
        if a == "--block" and i + 1 < len(argv):
            k, v = argv[i + 1].split(":")
            by_block[int(k)] = float(v); auto = False; i += 2; continue
        i += 1
    return cutlog, by_block, dry, auto


def _top_rung(path):
    """Numeric rung from save_top_rN_v4, so r10 sorts after r9."""
    m = re.search(r"save_top_r(\d+)_v4", path)
    return int(m.group(1)) if m else -1


def auto_cutlog(load_dir):
    """Per-block last top-rung threshold minus 0.3, from saved label state."""
    arr = os.path.join(load_dir, "arrays")
    try:
        base = np.load(os.path.join(arr, "label_base_thr.npy"))
        rnd = int(np.load(os.path.join(arr, "label_round.npy")).ravel()[0])
    except Exception as exc:
        raise RuntimeError(
            f"cannot read top-label state in {arr}: {exc}")
    good = np.isfinite(base) & (base > 0)
    if not good.any():
        raise RuntimeError("no finite label thresholds in the saved state")
    step = float(os.environ.get("RARE_LABEL_STEP", "0.5"))
    last = np.log10(base) - step * rnd
    last_by_block = {k + 1: float(last[k])
                     for k in range(len(last)) if good[k]}
    trim_by_block = {k: round(v - 0.3, 3)
                     for k, v in last_by_block.items()}
    cutlog = min(trim_by_block.values())
    return cutlog, trim_by_block, last_by_block, rnd, step


def _onoff_count(d):
    try:
        return int(np.load(os.path.join(d, "arrays", "onoff.npy"),
                           mmap_mode="r").sum())
    except Exception:
        return -1


def main():
    cutlog, by_block, dry, auto = parse_args(sys.argv)
    ngm = Sieve(filenames)
    ngm.print_logs()

    with open(filenames["grasp_out_weights"]) as f:
        n_csfwgt = sum(1 for _ in f)
    expect_onoff = n_csfwgt - ngm.prim_num

    top_dirs = sorted(glob.glob("save_top_*_v4"), key=_top_rung, reverse=True)
    load_dir = None
    for d in (top_dirs
              + sorted(glob.glob("save_cutlog_*_v4"))
              + sorted(glob.glob("save_qladder_*_v4"))
              + sorted(glob.glob("save_init_random_v4"))):
        if os.path.isdir(d) and _onoff_count(d) == expect_onoff:
            load_dir = d
            break
    if not load_dir:
        print(f"\nERROR: no save folder matches the current csfwgt ({expect_onoff}).")
        return
    print(f"  [trim] LOAD_DIR = {load_dir}  (onoff = {expect_onoff:,})")

    if auto:
        if not os.path.basename(load_dir).startswith("save_top_r"):
            print("ERROR: --auto-cutlog needs a save_top_r* state; "
                  "use --cutlog instead.")
            return
        try:
            cutlog, by_block, last_by_block, rnd, step = auto_cutlog(load_dir)
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            return
        print(f"  [trim] auto cutlog: round {rnd}, step {step:g}")
        for k in sorted(by_block):
            print(f"    block {k}: last {last_by_block[k]:.2f} "
                  f"-> trim {by_block[k]:.2f}")

    if cutlog >= 0 or any(v >= 0 for v in by_block.values()):
        print("ERROR: cutlog is log10(|c|^2) and must be <= 0. "
              "A positive value would remove nearly all CSFs; use the "
              "'cutlog' column of RARE_block_stats.py, not the raw 'min |c|^2'.")
        return

    ngm.load_arrays(os.path.join(load_dir, "arrays"))

    n_before = int(ngm.onoff.sum())
    ngm.final_trim_wf(cutlog, by_block=by_block, dry_run=dry)

    if dry:
        print("  [trim] DRY RUN -- nothing saved")
        ngm.print_logs()
        return

    n_after = int(ngm.onoff.sum())
    if by_block:
        desc = "per-block " + ", ".join(
            f"b{k}:{by_block.get(k, cutlog):g}"
            for k in range(1, ngm.n_blocks + 1))
    else:
        desc = f"kept w > 10^{cutlog:g}"
    print(f"  [trim] {n_before:,} -> {n_after:,} non-primary CSFs ({desc})")

    ngm.save_state(folder=SAVE_DIR)
    print(f"\nDone! Saved to: {SAVE_DIR}/")
    print("Next: sh run_grasp.sh   (rcsf.inp is already in this directory)")
    ngm.print_logs()


if __name__ == "__main__":
    main()
