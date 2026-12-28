"""
RARE_features.py — reference CSF and the 7-channel feature tensor, in one step
=============================================================================
Part 1 extracts the reference CSF of each (J, pi) block (the CSF carrying the
largest coefficient in the last GRASP run).  Part 2 encodes every pool CSF as
seven numbers per relativistic subshell, the last three relative to that block's
reference.

Inputs  (working directory):
    rcsf.full, rcsf.head        block-structured CSF lists
    csfwgt_rmcdhf_mpi.dat       coefficients from the last GRASP run
    rmcdhf.sum                  per-subshell DHF orbital energies

Outputs:
    reference_occupancy_blocks.npy
    rcsf_aug_v4.npy             (N, n_orb * 7): occ, J2, J2cpl, eps, e_i, dN, dE
    csf_gap_eV.npy              raw per-CSF energy gap (eV)
    reference_info.txt, orbital_energies.txt

Usage:
    python RARE_features.py
=============================================================================
"""

import numpy as np
import re
import os
import sys

from RARE_grasp_blocks import iter_csf_records, record_at, scan_csf_file

ORB_ORDER = 'spdfghiklmnoqrtuv'
ENERGY_CANDIDATES = ["rmcdhf.sum", "rmcdhf.txt"]

def primary_rows(run_inp, head_blocks):
    """{block_no: [0-based rows of that block's primary CSFs in run_inp]}, n_rows.

    write_atcomp_input writes each block as [primaries][selected pool], so the
    primaries of block k are the first n_prim[k] records of that block -- not a
    prefix of the whole file once there is more than one block.
    """
    out, n = {}, 0
    for rec in iter_csf_records(run_inp):
        k = rec.block_no - 1
        if k < len(head_blocks) and rec.index_in_block <= head_blocks[k].n_csf:
            out.setdefault(rec.block_no, []).append(n)
        n += 1
    return out, n

def read_prim_num(head_file="rcsf.head"):
    """Count primary CSFs from the CSF section of rcsf.head (same as sieve)."""
    with open(head_file) as f:
        while True:
            ln = f.readline()
            if not ln:
                return 0
            if "CSF" in ln:
                break
        cnt = 0
        while True:
            ln = f.readline()
            if not ln:
                break
            f.readline()
            f.readline()
            cnt += 1
    return cnt

def extract_orbs_raw(head_file="rcsf.head"):
    """Raw 5-char orbital labels from the 4th line of rcsf.head (basis order).

    The last chunk can lose trailing spaces to .rstrip(), so every chunk is
    ljust'ed back to 5 chars (get_max_num needs o[3:5] = l-letter + sign).
    """
    with open(head_file) as f:
        for _ in range(3):
            f.readline()
        line = f.readline().rstrip()
    orbs = []
    for i in range(0, len(line), 5):
        o = line[i:i + 5]
        if o.strip():
            orbs.append(o.ljust(5))
    return orbs

def get_max_num(speclab):
    """Max electrons in a jj subshell: speclab[0]=l letter, speclab[1]=sign/space."""
    l = ORB_ORDER.index(speclab[0])
    plus_els = 0 if speclab[1].strip() else 2
    return 2 * l + plus_els

def maxnum_label(tok):
    """Max electrons from a label token like '1s', '2p-' (for core parsing)."""
    l = None
    for ch in tok:
        if ch in ORB_ORDER:
            l = ORB_ORDER.index(ch)
            break
    if l is None:
        return 0
    return 2 * l + (0 if '-' in tok else 2)

def read_core_electrons(head_file="rcsf.head"):
    """Best-effort: frozen-core electron count from the 'Core subshells:' line.

    The 64 CSF orbitals are the PEEL space (starts at 3p- for Re); the core
    (1s 2s 2p 3s for Re) is listed separately and is NOT in the occupations.
    Returns None if the section cannot be parsed (caller falls back).
    """
    try:
        with open(head_file) as f:
            lines = f.readlines()
        for k, ln in enumerate(lines):
            if "Core subshells" in ln:
                core = 0
                for l2 in lines[k + 1:]:
                    if not l2.strip():
                        break
                    for tok in l2.split():
                        if re.match(r'^[0-9]+[spdfghiklmn](-?)$', tok):
                            core += maxnum_label(tok)
                return core if core > 0 else None
    except Exception:
        return None
    return None

def read_csf_block(full_file, idx):
    """3 lines of the idx-th CSF in rcsf.full (5 header lines + 3*idx block skip)."""
    with open(full_file) as f:
        for _ in range(5 + 3 * idx):
            f.readline()
        return f.readline().rstrip(), f.readline().rstrip(), f.readline().rstrip()

def occupation_from_block(orbs_raw, ln1):
    """Occupancy per basis orbital (int) from a CSF occupation line.

    Each occupied orbital is a 9-char field:  [0:5] label  [6:8] occupation,
    e.g. '  1s ( 2)'.  Empty (non-occupied) orbitals are absent from the line.
    """
    nums = np.zeros(len(orbs_raw), dtype=np.int32)
    for i in range(0, len(ln1), 9):
        ch = ln1[i:i + 9]
        lab = ch[:5]
        if not lab.strip() or lab not in orbs_raw:
            continue
        s = ch[6:8].strip()
        if s:
            nums[orbs_raw.index(lab)] = int(s)
    return nums

def parse_coeff(line):
    """GRASP writes the LARGE coefficients as plain decimals
    ('  0.55837500911978766', no exponent) and the small ones as E-notation
    ('4.39E-003').  Both must parse — the dominant CSF is a plain decimal.
    """
    m = re.search(r'([+-]?[0-9]+\.[0-9]+)(?:[eEdD]([+-]?[0-9]+))?', line)
    if not m:
        return 0.0
    mant = float(m.group(1))
    exp = int(m.group(2)) if m.group(2) else 0
    return mant * 10 ** exp

def extract_reference():
    for fn in ["rcsf.head", "csfwgt_rmcdhf_mpi.dat"]:
        if not os.path.exists(fn):
            print(f"ERROR: {fn} not found. Run this in the directory holding the GRASP files.")
            return

    run_inp = "rcsf.inp" if os.path.exists("rcsf.inp") else "rcsf.full"

    orbs_raw = extract_orbs_raw("rcsf.head")
    n_orbs = len(orbs_raw)
    head_blocks = scan_csf_file("rcsf.head")
    prim_num = int(sum(b.n_csf for b in head_blocks))
    print(f"  orbitals     : {n_orbs}")
    print(f"  (J,pi) blocks: {len(head_blocks)}   "
          + ", ".join(f"{b.jp} (n_prim={b.n_csf})" for b in head_blocks))
    print(f"  primary CSFs : {prim_num}")
    print(f"  run CSF list : {run_inp}")

    with open("csfwgt_rmcdhf_mpi.dat") as f:
        coeffs = np.array([parse_coeff(ln) for ln in f], dtype=np.float64)
    print(f"  csfwgt rows  : {len(coeffs)}")

    rows_of_block, n_run_rows = primary_rows(run_inp, head_blocks)
    if n_run_rows != len(coeffs):
        print(f"  ERROR: {run_inp} holds {n_run_rows} CSFs but csfwgt has "
              f"{len(coeffs)} rows -- not the same run.")
        return

    prim_set = {r for rs in rows_of_block.values() for r in rs}
    order = np.argsort(-np.abs(coeffs))
    print("\n  top-5 |coeff| (sanity check):")
    for k in range(min(5, len(order))):
        j = int(order[k])
        print(f"    row {j:>6}  {'PRIMARY' if j in prim_set else 'non-prim'}  "
              f"|c|={abs(coeffs[j]):.6f}  w={coeffs[j]**2:.6f}")

    ref_rows = {}
    for b in head_blocks:
        rows = rows_of_block.get(b.no, [])
        if not rows:
            print(f"  WARNING: block {b.jp} has no primary CSF in {run_inp}; "
                  f"reusing the first block's reference.")
            ref_rows[b.no] = None
        else:
            ref_rows[b.no] = rows[int(np.argmax(np.abs(coeffs[rows])))]
    first_valid = next((r for r in ref_rows.values() if r is not None), None)
    if first_valid is None:
        print("ERROR: no primary CSF found at all -- check rcsf.head / rcsf.inp.")
        return
    for b in head_blocks:
        if ref_rows[b.no] is None:
            ref_rows[b.no] = first_valid

    maxnum = np.array([get_max_num(o[3:5]) for o in orbs_raw], dtype=np.float32)
    ls = np.array([ORB_ORDER.index(o[3]) for o in orbs_raw], dtype=np.int32)
    core_e = read_core_electrons("rcsf.head")
    norm_sq = float((coeffs ** 2).sum())

    frac_blocks, info_lines = [], []
    for b in head_blocks:
        row = ref_rows[b.no]
        nums = occupation_from_block(orbs_raw, record_at(run_inp, row + 1)[0])
        frac = (nums.astype(np.float32) / maxnum).astype(np.float32)
        frac_blocks.append(frac)

        ne = int(nums.sum())
        parity = 1 if (int((nums * ls).sum()) % 2) == 0 else -1
        w_ref = float(coeffs[row] ** 2)
        n_tot = ne + core_e if core_e else None
        occ = [f"{o.strip()}({int(n)})" for o, n in zip(orbs_raw, nums) if n > 0]
        if w_ref < 0.01:
            print(f"  WARNING: block {b.jp}: dominant primary weight is only "
                  f"{w_ref:.4f} -- is this csfwgt from the run of this rcsf.inp?")

        info_lines.append(
            f"block {b.no}   J = {b.jp}\n"
            f"  reference CSF row (0-based in {run_inp}): {row}\n"
            f"  |c| = {abs(coeffs[row]):.8f}   weight = {w_ref:.8f}\n"
            f"  active electrons = {ne}"
            + (f"  + core {core_e} = {n_tot}" if core_e else "") +
            f"   parity = {'even' if parity > 0 else 'odd'}\n"
            f"  occupied: {' '.join(occ)}\n"
            f"  frac vector (num/maxnum):\n"
            + "".join(f"    {o.strip():6s} {fr:+.4f}\n"
                      for o, fr in zip(orbs_raw, frac)) + "\n")

        print(f"\n  block {b.no}   J = {b.jp}   ref row {row}"
              f"   |c| = {abs(coeffs[row]):.8f}   w = {w_ref:.8f}")
        print(f"    electrons {ne}"
              + (f" + core {core_e} = {n_tot}" if core_e else "")
              + f"   parity {'even' if parity > 0 else 'odd'}")
        print(f"    occupied: {' '.join(occ)}")

    frac_blocks = np.vstack(frac_blocks)
    np.save("reference_occupancy.npy", frac_blocks[0])
    np.save("reference_occupancy_blocks.npy", frac_blocks)
    with open("reference_info.txt", "w") as f:
        f.write(f"run CSF list : {run_inp}\n")
        f.write(f"sum w^2 over computed = {norm_sq:.4f}  "
                f"(== number of levels if the csfwgt is complete)\n\n")
        f.write("\n".join(info_lines))

    print(f"\n  sum w^2 over computed  : {norm_sq:.4f}")
    print(f"\n  wrote reference_occupancy.npy         ({n_orbs} floats, block 1)")
    print(f"  wrote reference_occupancy_blocks.npy  "
          f"({frac_blocks.shape[0]} x {n_orbs})")
    print(f"  wrote reference_info.txt")
    print("\n  >> check the reference CSF(s) above; part 2 (the 7 channels) runs next")

def find_energy_file():
    for name in ENERGY_CANDIDATES:
        if os.path.exists(name):
            return name
    return None

def parse_rmcdhf_energies(rmcdhf_file):
    """Return {label: eps_Hartree} from the 'Radial wavefunction summary'."""
    eps = {}
    in_table = False
    with open(rmcdhf_file, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if "Radial wavefunction summary" in ln:
                in_table = True
                continue
            if in_table and ("Generalised" in ln or ("Subshell" in ln and "<  r  >" in ln)):
                in_table = False
                continue
            if not in_table:
                continue
            m = re.match(r"\s*(\d+)([spdfghiklmnoqrtuv])(-?)\s+([0-9]+\.[0-9]+D[+-][0-9]+)", ln)
            if m:
                lab = m.group(1) + m.group(2) + (m.group(3) if m.group(3) else "")
                eps[lab] = float(m.group(4).replace("D", "E"))
    return eps

def parse_orbitals(head_file="rcsf.head"):
    """Return list of orbital labels in basis order (4th line, 5-char chunks)."""
    with open(head_file) as f:
        for _ in range(3):
            f.readline()
        line = f.readline().rstrip()
    orbs = [line[i:i + 5].strip() for i in range(0, len(line), 5)]
    return [o for o in orbs if o]

def orb_l(label):
    """Angular momentum l of a stripped label like '2p' or '2p-'."""
    for ch in label:
        if ch in ORB_ORDER:
            return ORB_ORDER.index(ch)
    return 0

def maxnum_from_label(label):
    """Max electrons in a jj subshell: '2p' (j=l+1/2) holds 2l+2, '2p-' holds 2l."""
    l = orb_l(label)
    return 2 * l + (0 if '-' in label else 2)

def load_reference(orbs):
    """Reference occupancy fracs, or None -> V3 fallback.

    Returns
      (n_orbs,)          one reference for the whole pool  (single-J run)
      (n_blocks, n_orbs) one reference per (J,pi) block    (multi-J run)
    A multi-J run MUST use the second form: the reference-relative channels
    e_i / dN / dE are only meaningful when each block is measured against its
    own dominant CSF.
    """
    n = len(orbs)
    if os.path.exists("reference_occupancy_blocks.npy"):
        ref = np.load("reference_occupancy_blocks.npy")
        if ref.ndim == 2 and ref.shape[1] == n and ref.shape[0] > 1:
            print(f"  reference used: reference_occupancy_blocks.npy "
                  f"({ref.shape[0]} blocks -- one reference per (J,pi) block)")
            return ref.astype(np.float32)
    if os.path.exists("reference_occupancy.npy"):
        ref = np.load("reference_occupancy.npy")
        if ref.shape != (n,):
            print(f"  ERROR: reference_occupancy.npy shape {ref.shape}, "
                  f"expected ({n},). Re-run RARE_features.py.")
            return None
        print("  reference used: reference_occupancy.npy (auto-extracted)")
        return ref.astype(np.float32)
    if os.path.exists("reference_occupancy.txt"):
        ref_num = {}
        with open("reference_occupancy.txt") as f:
            for ln in f:
                ln = ln.split('#')[0].strip()
                if not ln:
                    continue
                parts = ln.split()
                if len(parts) >= 2:
                    ref_num[parts[0]] = int(parts[1])
        ref = np.zeros(n, dtype=np.float32)
        found = 0
        for i, o in enumerate(orbs):
            if o in ref_num:
                ref[i] = ref_num[o] / maxnum_from_label(o)
                found += 1
        if found == 0:
            print("  ERROR: reference_occupancy.txt present but no orbital matched.")
            return None
        print(f"  reference used: reference_occupancy.txt ({found} orbitals)")
        return ref
    print("  [V3 mode] no reference found — run python RARE_features.py "
          "to enable the V4 features.")
    return None

def augment():
    if not os.path.exists("rcsf.head"):
        print("ERROR: rcsf.head not found (needed for the orbital order)."); return
    if not os.path.exists("rcsf.npy"):
        print("ERROR: rcsf.npy not found. Run RARE_gen_rcsf.py first."); return
    energy_file = find_energy_file()
    if energy_file is None:
        print("ERROR: energy file not found (looked for rmcdhf.sum / rmcdhf.txt).")
        print("  Run GRASP first so rmcdhf.sum exists, then retry.")
        return

    orbs = parse_orbitals("rcsf.head")
    eps = parse_rmcdhf_energies(energy_file)
    print(f"  energy file used         : {energy_file}")
    print(f"  orbitals from rcsf.head  : {len(orbs)}")
    print(f"  subshell energies parsed : {len(eps)}")

    missing = [o for o in orbs if o not in eps]
    if missing:
        print(f"  ERROR: no energy found for orbitals: {missing}")
        print("  (rcsf.head orbitals must be a subset of the rmcdhf subshells)")
        return

    eps_vec = np.array([eps[o] for o in orbs], dtype=np.float32)
    eps_eV = eps_vec * 27.2114
    epsl = np.log10(np.maximum(eps_vec, 1e-4))
    lo_e, hi_e = float(epsl.min()), float(epsl.max())
    eps_norm = np.clip(
        (epsl - lo_e) / max(hi_e - lo_e, 1e-9), 0.0, 1.0)

    basis = np.load("rcsf.npy", mmap_mode="r")
    N = basis.shape[0]
    X = np.asarray(basis, dtype=np.float32).reshape(N, -1, 3)

    # Raw GRASP 2J integers are stored in rcsf.npy.  Min-max normalize the
    # two angular-momentum channels to [0,1] over the whole pool, like all
    # other input channels.
    j2_lo, j2_hi = float(X[:, :, 1].min()), float(X[:, :, 1].max())
    j2c_lo, j2c_hi = float(X[:, :, 2].min()), float(X[:, :, 2].max())
    j2_span = max(j2_hi - j2_lo, 1e-9)
    j2c_span = max(j2c_hi - j2c_lo, 1e-9)
    print(f"  J2/J2cpl range: J2 [{j2_lo:g},{j2_hi:g}]  "
          f"J2cpl [{j2c_lo:g},{j2c_hi:g}] -> [0,1]")

    ref_frac = load_reference(orbs)

    ref_rows = None
    if ref_frac is not None and ref_frac.ndim == 2:
        bid_file = "csf_block_id.npy"
        if not os.path.exists(bid_file):
            print(f"  ERROR: {bid_file} not found but {ref_frac.shape[0]} block "
                  f"references exist.  Re-run RARE_gen_rcsf.py (it writes the "
                  f"row->block map).")
            return
        block_id = np.load(bid_file)
        if block_id.shape[0] != N:
            print(f"  ERROR: {bid_file} has {block_id.shape[0]} rows, rcsf.npy "
                  f"has {N}.  Re-run RARE_gen_rcsf.py.")
            return
        ref_rows = ref_frac[block_id - 1]
        print(f"  per-block reference applied to {N} pool CSFs "
              f"(blocks {sorted(set(block_id.tolist()))})")
    if ref_frac is None:

        Xn = np.array(X, dtype=np.float32, copy=True)
        Xn[:, :, 1] = np.clip(
            (Xn[:, :, 1] - j2_lo) / j2_span, 0.0, 1.0)
        Xn[:, :, 2] = np.clip(
            (Xn[:, :, 2] - j2c_lo) / j2c_span, 0.0, 1.0)
        E = np.broadcast_to(eps_norm[None, :, None],
                            (N, len(orbs), 1)).astype(np.float32)
        Xaug = np.concatenate([Xn, E], axis=-1).reshape(N, -1)
        np.save("rcsf_aug.npy", Xaug)
        print(f"  wrote rcsf_aug.npy        ({N} CSFs x {Xaug.shape[1]} features)")
        print("  feature layout per orbital: [occ_frac, J2, J2cpl, eps_norm]  (all [0,1])")
    else:

        maxnum = np.array([maxnum_from_label(o) for o in orbs], dtype=np.float32)
        occ = X[:, :, 0]
        occ_num = np.rint(occ * maxnum[None, :]).astype(np.int32)

        if ref_rows is None:
            ref_num = np.rint(ref_frac * maxnum).astype(np.int32)
            d_occ = occ_num - ref_num[None, :]
        else:
            ref_num = np.rint(ref_rows * maxnum[None, :]).astype(np.int32)
            d_occ = occ_num - ref_num

        dn_all = (np.abs(d_occ).sum(axis=1) / 2.0).astype(np.float32)
        de_all = (eps_vec[None, :] * d_occ).sum(axis=1) * 27.2114
        del d_occ
        de_log = (np.sign(de_all) * np.log10(1.0 + np.abs(de_all))).astype(np.float32)

        np.save("csf_gap_eV.npy", de_all.astype(np.float32))
        del occ_num, ref_num, de_all

        dn_norm = dn_all / max(float(dn_all.max()), 1.0)
        de_lo, de_hi = float(de_log.min()), float(de_log.max())
        de_norm = np.clip(
            (de_log - de_lo) / max(de_hi - de_lo, 1e-9), 0.0, 1.0)
        del dn_all, de_log

        from numpy.lib.format import open_memmap
        out = open_memmap("rcsf_aug_v4.npy", mode="w+", dtype=np.float32,
                          shape=(N, len(orbs) * 7))
        CH = 1_000_000
        for lo in range(0, N, CH):
            hi = min(lo + CH, N)
            B = np.asarray(basis[lo:hi], dtype=np.float32).reshape(hi - lo, len(orbs), 3)
            block = np.empty((hi - lo, len(orbs), 7), dtype=np.float32)
            block[:, :, 0] = B[:, :, 0]
            block[:, :, 1] = np.clip(
                (B[:, :, 1] - j2_lo) / j2_span, 0.0, 1.0)
            block[:, :, 2] = np.clip(
                (B[:, :, 2] - j2c_lo) / j2c_span, 0.0, 1.0)
            block[:, :, 3] = eps_norm[None, :]
            if ref_rows is None:
                block[:, :, 4] = np.abs(B[:, :, 0] - ref_frac[None, :])
            else:
                block[:, :, 4] = np.abs(B[:, :, 0] - ref_rows[lo:hi])
            block[:, :, 5] = dn_norm[lo:hi, None]
            block[:, :, 6] = de_norm[lo:hi, None]
            out[lo:hi] = block.reshape(hi - lo, -1)
        del out
        print(f"  wrote rcsf_aug_v4.npy      ({N} CSFs x {len(orbs) * 7} features)")
        print("  feature layout per orbital: [occ_frac, J2, J2cpl, "
              "eps_norm, e_i, dN, dE]  (all [0,1])")

    with open("orbital_energies.txt", "w") as f:
        f.write("# orbital  eps_Hartree   eps_eV        norm\n")
        for o, h, ev, n in zip(orbs, eps_vec, eps_eV, eps_norm):
            f.write(f"  {o:6s} {h:14.6e} {ev:14.4f} {n:+.4f}\n")
    print(f"  wrote orbital_energies.txt")

def main():
    extract_reference()
    augment()

if __name__ == "__main__":
    main()
