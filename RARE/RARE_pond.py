import os
import sys

import numpy as np

try:
    from RARE_grasp_blocks import iter_csf_records, scan_csf_file
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from RARE_grasp_blocks import iter_csf_records, scan_csf_file

def chunkit(str, n):
    return [str[i:i+n] for i in range(0, len(str), n)]

def get_max_num(speclab):
    specsyms = 'spdfghiklmnoqrtuv'
    l = specsyms.index(speclab[0])
    plus_els = 0 if speclab[1].strip() else 2
    return 2 * l + plus_els

def readj2(lab_str, defj2):
    if lab_str.strip()=='':
        return defj2
    strspl = lab_str.split('/')
    j2 = int(strspl[0])
    if len(strspl)==1:
        j2 *= 2
    return j2

def lines_to_csf(orbs, csf_3lines, J2tot, j2_norm_mode="raw"):
    """Build the per-orbital feature vector for one CSF.

    Angular-momentum feature normalization (j2_norm_mode):
      "raw"       store raw 2*J and 2*J_coupling integers.  J=0-safe (no
                  division) — the network's LayerNorm handles the scale.
                  Matches the J-robust Yb pipeline (ai/pond.py).
      "capacity"  divide by the orbital's own capacity (2l+[2|0]).  J=0-safe
                  AND atom-independent scale — the transfer-friendly option.
      "j2tot"     original PRL code: J2/J2tot, J2cpl/J2tot.  DIVIDES BY ZERO
                  for a J=0 target level (J2tot=0) — kept only to reproduce
                  the original baseline; per-orbital fallback to "raw" when
                  J2tot == 0 so it cannot emit NaN.
    """
    cells = [0] * (3*len(orbs))

    num_line = csf_3lines[0].rstrip()
    J2nu_line = csf_3lines[1].rstrip().ljust(len(num_line))
    J2cpl_line = csf_3lines[2].rstrip()[5:-4].ljust(len(num_line))

    num_chunk = chunkit(num_line, 9)
    J2nu_chunk = chunkit(J2nu_line, 9)
    J2cpl_chunk = chunkit(J2cpl_line, 9)

    lenchunks = len(num_chunk)
    J2cpl_lst = 0
    for ich in range(0, lenchunks):
        orb = num_chunk[ich][:5]
        num = int(num_chunk[ich][6:8])
        maxnum = get_max_num(orb[3:5])
        J2nu = J2nu_chunk[ich].split(';')
        J2 = readj2(J2nu[-1], 0)
        if J2cpl_lst == 0:
            J2cpl_lst = J2
            J2cpl = J2
        elif J2 == 0:
            J2cpl = J2cpl_lst
        else:
            J2cpl = readj2(J2cpl_chunk[ich], J2cpl_lst) if ich < lenchunks-1 else J2tot
            J2cpl_lst = J2cpl

        iorb = 3 * orbs.index(orb)
        if j2_norm_mode == "raw":
            j2f, cplf = float(J2), float(J2cpl)
        elif j2_norm_mode == "capacity":
            cap = max(maxnum, 1)
            j2f, cplf = float(J2) / cap, float(J2cpl) / cap
        else:
            if J2tot > 0:
                j2f, cplf = float(J2) / J2tot, float(J2cpl) / J2tot
            else:
                j2f, cplf = float(J2), float(J2cpl)
        cells[iorb : iorb+3] = num/maxnum, j2f, cplf

    for ii, num in enumerate(cells[::3]):
        if (num == 0) and ii != 0:
            cellstart_this = ii * 3
            cellstart_last = (ii - 1) * 3
            Jcpl_lst = cells[cellstart_last + 2]
            if Jcpl_lst != 0:
                cells[cellstart_this + 2] = Jcpl_lst
                
    return cells

def line_to_orbs(line):
    orb_line = line.rstrip()
    orbs = chunkit(orb_line, 5)
    orbs[-1] = orbs[-1].ljust(5)
    return orbs

def extract_orbs(flnm_head):
    with open(flnm_head, "r") as f_head:
        for _ in range(0,3):
            f_head.readline()
        orbsline = f_head.readline()
        orbs = line_to_orbs(orbsline)
    return orbs

def count_prim_pool(flnm_full, flnm_head):

    with open(flnm_full, "r") as f_full:
        with open(flnm_head, "r") as f_head:
            for _ in range(0,5):
                f_head.readline()
                f_full.readline()

            csfs_prim_num = 0
            while True:
                ln = f_head.readline()
                if not ln:
                    break
                else:
                    f_head.readline()
                    f_head.readline()
                    f_full.readline()
                    f_full.readline()
                    f_full.readline()
                    csfs_prim_num += 1

        csfs_pool_num = 0
        while True:
            ln = f_full.readline()
            if not ln:
                break
            else:
                f_full.readline()
                f_full.readline()
                csfs_pool_num += 1

    return csfs_prim_num, csfs_pool_num

def produce_basis_npy(flnm_npy, flnm_full, flnm_head, J2tot=None, j2_norm_mode="raw"):
    """Base features [occ_frac, J2, J2cpl] for every NON-PRIMARY CSF of rcsf.full.

    Multi-(J,pi) aware.  The CSF list may hold several (J, parity) blocks,
    separated by a line containing a single '*'; within a block the primary
    CSFs (the ones listed in rcsf.head for that block) come first, the pool
    follows.  The pool array is built block by block, in file order.

    J2tot = None (default): each CSF's own total 2J is read from the last four
        characters of its coupling line -- the total J is written in the file,
        so no per-run constant is needed and a multi-J list "just works".
        Pass an explicit value only to reproduce the old forced-single-J
        behaviour.

    Side outputs (consumed by sieve / RARE_features.py):
        csf_blocks.npz    n_prim[k], n_pool[k], jp[k], j2[k]  -- per block
        csf_block_id.npy  (N,) int16, block number of each pool row (1-based)
    """
    orbs = extract_orbs(flnm_head)

    head_blocks = scan_csf_file(flnm_head)
    full_blocks = scan_csf_file(flnm_full)

    head_jp = [b.jp for b in head_blocks]
    full_jp = [b.jp for b in full_blocks]
    if head_jp != full_jp:
        raise ValueError(
            f"(J,pi) blocks of rcsf.head and rcsf.full differ:\n"
            f"  rcsf.head: {head_jp}\n"
            f"  rcsf.full: {full_jp}\n"
            f"For a multi-J list BOTH files must list the blocks in the same "
            f"order and be separated by a line containing a single '*'.")

    n_prim = [b.n_csf for b in head_blocks]
    n_pool = [fb.n_csf - np_ for fb, np_ in zip(full_blocks, n_prim)]
    if any(n < 0 for n in n_pool):
        raise ValueError(
            f"a block of rcsf.head is larger than the same block of rcsf.full "
            f"(n_prim={n_prim}, n_full={[b.n_csf for b in full_blocks]}) -- the "
            f"primary CSFs must be the FIRST records of their block in rcsf.full.")
    N = int(sum(n_pool))
    if N <= 0:
        raise ValueError("rcsf.full has no non-primary CSFs (empty pool)")

    csfs_np = np.zeros((N, 3 * len(orbs)), dtype=np.float32)
    block_id = np.zeros(N, dtype=np.int16)

    ii = 0
    for rec in iter_csf_records(flnm_full):
        k = rec.block_no - 1
        if rec.index_in_block <= n_prim[k]:
            continue
        J = rec.j2 if J2tot is None else J2tot
        csfs_np[ii, :] = lines_to_csf(orbs, rec.lines, J, j2_norm_mode)
        block_id[ii] = rec.block_no
        ii += 1
    if ii != N:
        raise ValueError(f"read {ii} pool CSFs, expected {N} -- rcsf.full changed?")

    if not np.isfinite(csfs_np).all():
        bad = int((~np.isfinite(csfs_np)).sum())
        raise ValueError(
            f"rcsf features contain {bad} NaN/inf values "
            f"(j2_norm_mode='{j2_norm_mode}'). "
            f"For a J=0 target level use j2_norm_mode='raw' or 'capacity'.")

    with open(flnm_npy, "wb") as f_npy:
        np.save(f_npy, csfs_np)

    np.savez("csf_blocks.npz",
             n_prim=np.array(n_prim, dtype=np.int64),
             n_pool=np.array(n_pool, dtype=np.int64),
             j2=np.array([b.j2 for b in full_blocks], dtype=np.float64),
             jp=np.array(full_jp, dtype=object),
             n_orbs=np.array([len(orbs)], dtype=np.int64))
    np.save("csf_block_id.npy", block_id)

    print(f"  [gen] {len(full_blocks)} (J,pi) block(s): "
          + ", ".join(f"{jp} {n}" for jp, n in zip(full_jp, n_pool))
          + f"  ->  pool {N} CSFs")
    if len(full_blocks) > 1:
        print("  [gen] multi-J list: per-block reference vectors will be used "
              "(reference_occupancy_blocks.npy)")

    return None
