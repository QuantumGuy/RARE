import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "run"))
from RARE_grasp_blocks import (detect_block_sizes_from_csfwgt,
                          parse_csf_blocks)

FRACTIONS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00]


def load(path):
    return np.array([float(x) for x in open(path, encoding="utf-8",
                                            errors="replace")])


def main(argv):
    wgt = argv[1] if len(argv) > 1 else "csfwgt_rmcdhf_mpi.dat"
    if not os.path.exists(wgt):
        print(f"ERROR: {wgt} not found."); return
    c = load(wgt)

    # Prefer the CSF list that produced this csfwgt: its block sizes are exact.
    # Fall back to the normalisation crossing when no list matches the row count.
    list_blocks, list_name = [], None
    for cand in ("rcsf.inp", "rcsf.full"):
        if os.path.exists(cand):
            blocks, _ = parse_csf_blocks(cand)
            if sum(b.n_csf for b in blocks) == len(c):
                list_blocks, list_name = blocks, cand
                break
            if not list_blocks:
                list_blocks, list_name = blocks, cand

    tail = 0
    if list_blocks and sum(b.n_csf for b in list_blocks) == len(c):
        sizes = [b.n_csf for b in list_blocks]
        labels = [b.jp for b in list_blocks]
        print(f"  block sizes from {list_name} (matches the csfwgt row count)")
    else:
        sizes, tail = detect_block_sizes_from_csfwgt(wgt)
        if not sizes:
            print("ERROR: could not find a single normalised block -- is this "
                  "a complete csfwgt (fixed csfwgt.f90)?")
            return
        labels = []
        if list_blocks:
            print(f"  note: {list_name} holds "
                  f"{sum(b.n_csf for b in list_blocks):,} CSFs, csfwgt has "
                  f"{len(c):,} rows -- using the csfwgt normalisation")
            if len(list_blocks) == len(sizes):
                labels = [b.jp for b in list_blocks]
        if tail:
            tail_e = float((c[-tail:] ** 2).sum())
            if tail_e <= 1e-9:
                sizes[-1] += tail
                print(f"  note: {tail} trailing rows carry only {tail_e:.1e} "
                      f"of the norm -- absorbed into the last block.")
                tail = 0
            else:
                print(f"!! {tail} trailing rows carry {tail_e:.3e} of the "
                      f"norm: the file is INCOMPLETE (part of the list, or a "
                      f"truncated write).  Numbers for a partial block are "
                      f"meaningless.\n")

    n_prim = []
    if labels and os.path.exists("rcsf.head"):
        hb, _ = parse_csf_blocks("rcsf.head")
        if len(hb) == len(sizes):
            n_prim = [b.n_csf for b in hb]

    print(f"csfwgt: {wgt}   rows = {len(c):,}   blocks = {len(sizes)}")
    print(f"block sizes: {sizes}   (sum {sum(sizes):,})")
    if labels:
        print(f"(J,pi)     : {labels[:len(sizes)]}")
    print()

    off = 0
    for k, n in enumerate(sizes, start=1):
        seg = c[off:off + n]
        off += n
        w2 = seg ** 2
        total = float(w2.sum())
        lab = labels[k - 1] if k - 1 < len(labels) else "?"
        prim = f"  n_prim={n_prim[k - 1]:,}" if k - 1 < len(n_prim) else ""
        print(f"--- block {k}  J={lab}   n_csf={n:,}{prim} ---")

        srt = np.sort(w2)[::-1]
        cum = np.cumsum(srt)
        print(f"    sum c^2 = {total:.6f}   max|c| = {np.abs(seg).max():.4f}"
              f"   leading CSF = {100.0 * srt[0] / total:.1f}% of the weight")
        print()
        print("    if you keep the top ...")
        print("      min |c|^2 is the raw threshold; cutlog = log10(min |c|^2)")
        print(f"      {'fraction':>9} {'CSFs':>9} {'weight':>9} "
              f"{'min |c|^2':>12} {'cutlog':>8}")
        for f in FRACTIONS:
            j = max(1, int(round(f * n)))
            cov = cum[j - 1] / total
            thr = srt[j - 1]
            print(f"      {100.0 * f:8.1f}% {j:9,} {100.0 * cov:8.3f}% "
                  f"{thr:12.3e} {np.log10(max(thr, 1e-300)):8.2f}")
        print("    note: weight=100.000% does not mean all CSFs are kept;")
        print("          use the 100.0% fraction row to keep the full set.")
        print(f"    use the cutlog column, e.g. python RARE_trim.py --block {k}:-X")
        print()


if __name__ == "__main__":
    main(sys.argv)
