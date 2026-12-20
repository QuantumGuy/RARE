"""
RARE_check_energy.py — current GRASP energy, its round-to-round change, and the gap
to an experimental (or full-CI) reference.
=============================================================================
Usage (in the run directory):

    python RARE_check_energy.py                       # read ./rmcdhf.sum
    python RARE_check_energy.py other.sum
    python RARE_check_energy.py --ref-sum big.sum     # complete-SDT reference
    python RARE_check_energy.py --csv results.txt
    python RARE_check_energy.py --exp -454661.1637    # reference for block 1
    python RARE_check_energy.py --exp-block 1:-454661.16 --exp-block 2:-454660.98
    python RARE_check_energy.py --tol X               # override both thresholds (meV)

The script reads the current rmcdhf.sum, then searches every *.sum file
under the working directory (recursively, including save_*/ and training
folders) for the earlier rounds, orders them chronologically, and reports
for every (J,pi) block:

    E            current energy
    dE(prev)     change since the previous round       (+ = more bound)
    dE(initial)  change since the random initial set   (+ = more bound)
    dE(exp)      gap to the reference                  (+ = still above it)

With no reference set, convergence is judged from |dE(prev)| (default
threshold 0.05 meV): the energy has stopped moving.  With a reference, it is
judged from |dE(exp)| (default threshold 0.5 meV).  --tol overrides both.

A complete-SDT .sum file placed in the working directory as big.sum is used
automatically as the reference.  Use --ref-sum FILE for a different name;
--exp / --exp-block override it.  Without big.sum, no reference is available
and only successive changes are reported.

Set the reference once below (same sign as GRASP prints):

    EXP_ENERGY_EV          single level / block 1
    EXP_ENERGY_BY_BLOCK    {1: ..., 2: ...} for a multi-(J,pi) run

The CLI options --exp / --exp-block override these constants for one call.
=============================================================================
"""
import json
import os
import re
import sys


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def _env_energy(name):
    value = os.environ.get(name)
    if value is None or value == "" or value.lower() == "none":
        return None
    return float(value)


# ---------------------------------------------------------------------------
# Reference energy, eV.  None = no experimental / full-CI value available.
# The gap is computed from magnitudes, so a negative number (as GRASP prints)
# and its positive magnitude give the same result.
# ---------------------------------------------------------------------------
EXP_ENERGY_EV = _env_energy("RARE_EXP_ENERGY_EV")
_raw_blocks = os.environ.get("RARE_EXP_ENERGY_BY_BLOCK", "").strip()
if _raw_blocks:
    EXP_ENERGY_BY_BLOCK = {
        int(k): float(v) for k, v in json.loads(_raw_blocks).items()
    }
else:
    EXP_ENERGY_BY_BLOCK = {}

# Default convergence thresholds (meV): 0.5 against a reference, 0.05
# between successive iterations.  --tol overrides both.
REF_TOL_MEV = _env_float("RARE_REF_TOL_MEV", 0.5)
SUCC_TOL_MEV = _env_float("RARE_SUCC_TOL_MEV", 0.05)


def _levels_from_section(sec):
    levels = []
    for ln in sec.splitlines()[4:]:
        parts = ln.split()
        if len(parts) < 6 or not parts[0].isdigit():
            break
        try:
            levels.append((parts[1], parts[2],
                           float(parts[-1].replace("D", "E"))))
        except ValueError:
            break
    return levels


def parse_sum(fn="rmcdhf.sum"):
    """-> (n_csf, [(J label, parity, E_eV), ...])

    A packaged big.sum may be several GRASP .sum files concatenated; every
    'Eigenenergies:' section is read so that all blocks get a reference.
    """
    txt = open(fn, encoding="utf-8", errors="replace").read()
    m = re.search(r"in\s+([0-9]+)\s+relativistic CSFs", txt)
    n = int(m.group(1)) if m else -1

    levels = []
    for sec in txt.split("Eigenenergies:")[1:]:
        levels.extend(_levels_from_section(sec))
    return n, levels


def _same(a, b):
    """Same number of levels and the same energies (n_csf, levels)."""
    if a[0] != b[0] or len(a[1]) != len(b[1]):
        return False
    return all(abs(x[2] - y[2]) < 1e-6 for x, y in zip(a[1], b[1]))


def _order_key(path):
    """Chronological key from the save-folder name."""
    folder = os.path.basename(os.path.dirname(path))
    if folder == "arrays":
        folder = os.path.basename(os.path.dirname(os.path.dirname(path)))
    if "init_random" in folder:
        return (0, 0.0)
    m = re.search(r"(?:top|qladder)_r(\d+)", folder)
    if m:
        return (1, float(m.group(1)))
    m = re.search(r"cutlog_([-+]?\d+(?:\.\d+)?)", folder)
    if m:
        return (2, -float(m.group(1)))       # -8.6 before -9.2 ...
    if "final_trim" in folder:
        return (3, 0.0)
    return (2.5, 0.0)


def find_sums(root="."):
    """Every *.sum file under root, recursively (training folders included)."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(".") and d != "__pycache__"]
        for name in filenames:
            if name.endswith(".sum"):
                found.append(os.path.join(dirpath, name))
    found.sort(key=lambda p: (_order_key(p), os.path.getmtime(p)))
    return found


def find_reference_sum(explicit=None):
    """big.sum in the working directory, or an explicit --ref-sum path."""
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    for p in ("big.sum", os.path.join("tmp_mpi", "000", "big.sum")):
        if os.path.isfile(p):
            return p
    hits = [p for p in find_sums() if os.path.basename(p) == "big.sum"]
    return hits[0] if hits else None


def reference_levels(path):
    """{(J, parity): E_eV} from a complete-SDT .sum file."""
    _n, levels = parse_sum(path)
    return {(jl, par): ev for jl, par, ev in levels}


def build_history(current_path, skip=()):
    """[(n_csf, levels)] from all saved/current *.sum files, deduplicated."""
    seq = []
    seen = set()
    skip = {os.path.abspath(p) for p in skip}
    for p in find_sums():
        if os.path.abspath(p) == os.path.abspath(current_path):
            continue
        if os.path.abspath(p) in skip:
            continue
        n, levels = parse_sum(p)
        if not levels:
            continue
        key = (n, tuple(round(x[2], 9) for x in levels))
        if key in seen:
            continue
        seen.add(key)
        seq.append((n, levels))

    n, levels = parse_sum(current_path)
    # A saved copy of the current run is not a separate round.
    seq = [x for x in seq if not _same(x, (n, levels))]
    seq.append((n, levels))
    return seq


def reference_for(block, jl, par, exp_single, exp_blocks, auto_ref):
    if block in exp_blocks:
        return exp_blocks[block]
    if block == 1 and exp_single is not None:
        return exp_single
    return auto_ref.get((jl, par))


def main(argv):
    fn = "rmcdhf.sum"
    exp = EXP_ENERGY_EV
    exp_blocks = dict(EXP_ENERGY_BY_BLOCK)
    tol = None
    csv = None
    ref_sum = None

    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--exp" and i + 1 < len(argv):
            exp = float(argv[i + 1]); i += 2; continue
        if a == "--exp-block" and i + 1 < len(argv):
            kb, ev = argv[i + 1].split(":")
            exp_blocks[int(kb)] = float(ev); i += 2; continue
        if a == "--ref-sum" and i + 1 < len(argv):
            ref_sum = argv[i + 1]; i += 2; continue
        if a == "--tol" and i + 1 < len(argv):
            tol = float(argv[i + 1]); i += 2; continue
        if a == "--csv" and i + 1 < len(argv):
            csv = argv[i + 1]; i += 2; continue
        fn = a; i += 1

    try:
        n_cur, cur = parse_sum(fn)
    except OSError:
        print(f"ERROR: {fn} not found."); return
    if not cur:
        print(f"ERROR: no 'Eigenenergies:' table in {fn} -- did GRASP finish?")
        return

    ref_path = find_reference_sum(ref_sum)
    if ref_sum and not ref_path:
        print(f"  warning     : --ref-sum {ref_sum} not found")
    auto_ref = reference_levels(ref_path) if ref_path else {}
    hist = build_history(fn, skip=(ref_path,) if ref_path else ())
    prev = hist[-2] if len(hist) >= 2 else None
    initial = hist[0] if len(hist) >= 2 else None
    multi = len(cur) > 1

    print(f"  file        : {fn}")
    print(f"  CSFs        : {n_cur:,}")
    print(f"  levels      : {len(cur)}" + ("   (multi-J run)" if multi else ""))
    sources = []
    if ref_path:
        sources.append(f"sum={ref_path}")
    if exp is not None:
        sources.append(f"exp={exp:.6f} (EXP_ENERGY_EV/--exp)")
    if exp_blocks:
        sources.append("EXP_ENERGY_BY_BLOCK/--exp-block")
    ref_label = (", ".join(sources) if sources
                 else "none (successive changes only)")
    print(f"  sum files   : {len(find_sums())} found (recursive)")
    print(f"  reference   : {ref_label}")
    if ref_path:
        missing = [(jl, par) for (jl, par, _ev) in cur
                   if (jl, par) not in auto_ref]
        if missing:
            print(f"  warning     : {ref_path} has no reference for "
                  f"(J,parity) {missing}; those blocks use |dE(prev)|")
    print()

    # ---- history ----------------------------------------------------------
    print("  history (all *.sum + current):")
    nlev = len(cur)
    head = f"    {'step':<18}{'CSFs':>10}"
    for k in range(nlev):
        head += f"{f'b{k+1} (eV)':>16}"
    print(head)
    for j, (nh, lv) in enumerate(hist):
        if j == len(hist) - 1:
            label = "current"
        elif j == 0:
            label = "start (random)"
        else:
            label = f"round {j}"
        row = f"    {label:<18}{nh:>10,}"
        for k in range(nlev):
            ev = lv[k][2] if k < len(lv) else None
            row += f"{ev:>16.6f}" if ev is not None else f"{'--':>16}"
        print(row)
    print()

    # ---- differences ------------------------------------------------------
    def shift(cur_ev, old_ev):
        """Positive = the current energy is more bound."""
        return (abs(cur_ev) - abs(old_ev)) * 1000.0

    cols = []
    for k, (jl, par, ev) in enumerate(cur, start=1):
        d_prev = shift(ev, prev[1][k - 1][2]) if prev and k <= len(prev[1]) else None
        d_init = shift(ev, initial[1][k - 1][2]) if initial and k <= len(initial[1]) else None
        ref = reference_for(k, jl, par, exp, exp_blocks, auto_ref)
        d_exp = (abs(ref) - abs(ev)) * 1000.0 if ref is not None else None
        cols.append((k, f"{jl}{par}", d_prev, d_init, d_exp))

    print("  dE (meV):")
    head = f"    {'comparison':<18}"
    for _, tag, _, _, _ in cols:
        head += f"{tag:>16}"
    print(head)
    for row_name, idx in (("vs previous", 2), ("vs initial", 3), ("vs experiment", 4)):
        row = f"    {row_name:<18}"
        for c in cols:
            row += f"{c[idx]:>+16.3f}" if c[idx] is not None else f"{'--':>16}"
        print(row)
    print("    (+ = more bound than the round compared / still above the reference)")
    print()

    # ---- convergence ------------------------------------------------------
    thr_ref = tol if tol is not None else REF_TOL_MEV
    thr_prev = tol if tol is not None else SUCC_TOL_MEV
    print(f"  convergence (reference {thr_ref:g} meV, successive {thr_prev:g} meV):")
    n_bad = n_unknown = 0
    for k, tag, d_prev, _d_init, d_exp in cols:
        if d_exp is not None:
            use, name, thr = d_exp, "exp", thr_ref
        else:
            use, name, thr = d_prev, "prev", thr_prev
        if use is None:
            print(f"    b{k} ({tag}): no previous round -- cannot compare")
            n_unknown += 1
            continue
        ok = abs(use) <= thr
        n_bad += 0 if ok else 1
        print(f"    b{k} ({tag}): |dE({name})| = {abs(use):8.3f} meV  ->  "
              + ("converged" if ok else "not converged"))
    if n_unknown == len(cols):
        print("  -> only one round found; cannot judge convergence yet")
    elif n_bad == 0:
        print("  -> all blocks within tolerance")
    else:
        print(f"  -> {n_bad} of {len(cols) - n_unknown} blocks above tolerance")
    print()

    # ---- optional csv -----------------------------------------------------
    if csv:
        new = not os.path.exists(csv)
        with open(csv, "a", encoding="utf-8") as f:
            if new:
                f.write("step\tn_csf\tblock\tJ/parity\tE_eV\t"
                        "dE_prev_meV\tdE_initial_meV\tdE_exp_meV\n")
            for k, tag, d_prev, d_init, d_exp in cols:
                ev = cur[k - 1][2]
                f.write(f"current\t{n_cur}\t{k}\t{tag}\t{ev:.6f}\t"
                        + ("\t".join("" if x is None else f"{x:.3f}"
                                     for x in (d_prev, d_init, d_exp)))
                        + "\n")
        print(f"  appended to {csv}")


if __name__ == "__main__":
    main(sys.argv)
