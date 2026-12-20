"""RARE_grasp_blocks.py — (J, pi) block bookkeeping for multi-J CSF lists and csfwgt.

A multi-J rcsf.out / rcsf.inp / rcsf.full holds the CSFs of several (J, parity)
sectors, laid out block by block, with a line containing a single '*' BETWEEN
blocks.  Within the file the total J and parity of every CSF are written as the
last four characters of the CSF's third (coupling) line -- '  0+' or ' 5/2-'.

csfwgt is one line per CSF, blocks concatenated in the same order, so

    csfwgt line number  ==  global CSF index (1-based)

provided the file is complete.  Completeness is checkable without any other
file: each ASF's coefficients are normalised, so sum(c^2) over the whole file
must equal the number of ASFs (= number of (J,pi) blocks).

Two independent handles on the block boundaries:

  scan_csf_file(path)                 -- from the CSF list itself
  detect_block_sizes_from_csfwgt(path)-- from the normalisation of csfwgt

They must agree.  If they do not, the run is inconsistent (wrong file, or a
csfwgt that only holds part of the list -- the failure mode that is otherwise
completely silent).

Everything here is streaming: rcsf.full for a production system holds millions
of CSFs, so records are yielded one at a time and never materialised.
"""
from dataclasses import dataclass
import re
import sys

import numpy as np

_OCC_RE = re.compile(r"^\s*\S+\s*\(\s*\d+\)")
_LABEL_RE = re.compile(r"(\d+(?:/\d+)?)\s*([+-])\s*$")

def j2_of(j_label, parity):
    """('5/2', '+') -> 5.0 ; ('0', '+') -> 0.0"""
    if "/" in j_label:
        num, den = j_label.split("/")
        return 2.0 * float(num) / float(den)
    return 2.0 * float(j_label)

@dataclass
class Block:
    no: int
    j_label: str
    parity: str
    n_csf: int
    first_line: int
    last_line: int

    @property
    def j2(self):
        return j2_of(self.j_label, self.parity)

    @property
    def jp(self):
        return f"{self.j_label}{self.parity}"

    def __repr__(self):
        return (f"Block({self.no}: {self.jp}, n_csf={self.n_csf}, "
                f"lines {self.first_line}-{self.last_line})")

@dataclass
class Record:
    block_no: int
    index_in_block: int
    j_label: str
    parity: str
    line_no: int
    lines: tuple

    @property
    def j2(self):
        return j2_of(self.j_label, self.parity)

    @property
    def jp(self):
        return f"{self.j_label}{self.parity}"

def read_header_lines(path):
    """The header of a CSF list: every line up to and including 'CSF(s):'."""
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            out.append(ln)
            if ln.strip().startswith("CSF"):
                return out
    raise ValueError(f"{path}: no 'CSF(s):' header found -- not a CSF list file")

def iter_csf_records(path):
    """Yield Record objects in file order, skipping the '*' block separators.

    Handles the two things a fixed-3-lines-per-CSF reader gets wrong:
      * '*' separator lines are extra lines that must not be read as a CSF;
      * a CSF whose intermediate-coupling line is entirely blank (all subshells
        closed) is still a three-line record, so blank lines must NOT be skipped.
    """
    block_no, idx = 1, 0
    pending = []
    line_no = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, ln in enumerate(f, start=1):
            if ln.strip().startswith("CSF"):
                break
        else:
            raise ValueError(f"{path}: no 'CSF(s):' header found")

        for ln in f:
            line_no += 1
            if ln.strip() == "*":
                block_no += 1
                idx = 0
                pending = []
                continue
            pending.append(ln)
            if len(pending) < 3:
                continue
            occ, _l2, l3 = pending
            if not _OCC_RE.match(occ):
                raise ValueError(
                    f"{path}:{line_no - 2}: not an occupation line: {occ!r}\n"
                    f"  (a record walk misaligned -- 2-line record, or a header "
                    f"that was not stripped)")
            m = _LABEL_RE.search(l3.rstrip())
            if not m:
                raise ValueError(
                    f"{path}:{line_no}: no total J/parity at the end of the "
                    f"coupling line: {l3!r}")
            idx += 1
            yield Record(block_no=block_no, index_in_block=idx,
                         j_label=m.group(1), parity=m.group(2),
                         line_no=line_no - 2, lines=(occ, pending[1], l3))
            pending = []

    if pending:
        raise ValueError(f"{path}: file ends in the middle of a CSF record")

def write_grasp_csf_list(full_path, head_path, out_path, n_prim, selected,
                         active_blocks=None, separator=" *\n"):
    """Write rcsf.inp = header + per block [primaries][selected pool].

    This is the per-iteration HOT PATH: it streams rcsf.full (millions of
    records) once, so it deliberately avoids the Record objects and the regex
    of iter_csf_records -- measured 1.5 us/record against 4.3 us/record, i.e.
    ~6 s instead of ~18 s for a 4.3M-CSF pool.  The primaries come from
    rcsf.head, which is small, so that side may use the rich walker.

    Each block must stay contiguous and consecutive blocks are separated by
    `separator` -- GRASP cannot tell where one J block ends otherwise.  For a
    single-block list no separator is emitted (identical to the old file).

    n_prim         list, primaries per block (n_prim[k-1] for block k)
    selected       bool array over the POOL rows, block by block
    active_blocks  optional iterable of 1-based block numbers to write

    Returns (n_prim_written, n_pool_written).
    """
    active = set(active_blocks) if active_blocks else None

    prim = {}
    for r in iter_csf_records(head_path):
        prim.setdefault(r.block_no, []).extend(r.lines)

    n_prim_written = n_pool_written = 0
    written_block = None
    with open(out_path, "w", encoding="utf-8") as out, \
            open(full_path, "r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            out.write(ln)
            if ln.strip().startswith("CSF"):
                break

        block_no, idx, pool_i = 1, 0, 0
        while True:
            l1 = f.readline()
            if not l1:
                break
            if l1.strip() == "*":
                block_no += 1
                idx = 0
                continue
            l2 = f.readline()
            l3 = f.readline()
            idx += 1

            if active is not None and block_no not in active:

                if idx > n_prim[block_no - 1]:
                    pool_i += 1
                continue

            if block_no != written_block:
                if written_block is not None:
                    out.write(separator)
                for t in prim.get(block_no, ()):
                    out.write(t)
                n_prim_written += len(prim.get(block_no, ())) // 3
                written_block = block_no

            if idx <= n_prim[block_no - 1]:
                continue
            if selected[pool_i]:
                out.write(l1)
                out.write(l2)
                out.write(l3)
                n_pool_written += 1
            pool_i += 1

    return n_prim_written, n_pool_written

def scan_csf_file(path):
    """One full pass; return the list of Blocks (sizes and (J,pi) per block)."""
    blocks = []
    for r in iter_csf_records(path):
        if blocks and blocks[-1].no == r.block_no:
            blocks[-1].n_csf += 1
            blocks[-1].last_line = r.line_no
        else:
            blocks.append(Block(no=r.block_no, j_label=r.j_label,
                                parity=r.parity, n_csf=1,
                                first_line=r.line_no, last_line=r.line_no))
    return blocks

def parse_csf_blocks(path):
    """scan_csf_file + the separator sanity check.

    Returns (blocks, meta); meta['separator_lines'] lists the 1-based line
    numbers of the '*' lines, meta['stray_separators'] those that do not sit
    exactly between two blocks.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        seps = [i for i, ln in enumerate(f, start=1) if ln.strip() == "*"]
    blocks = scan_csf_file(path)
    bounds = {b.last_line for b in blocks}
    return blocks, {
        "separator_lines": seps,
        "stray_separators": [s for s in seps if (s - 3) not in bounds],
        "n_csf_total": sum(b.n_csf for b in blocks),
    }

def detect_block_sizes_from_csfwgt(path, tol=1e-9, max_blocks=64):
    """Recover block sizes from csfwgt alone, via the ASF normalisation.

    Returns (sizes, tail); a non-zero `tail` means the file is truncated, or is
    only part of the list (e.g. a single MPI rank's share).
    """
    v = np.array([float(x) for x in open(path, "r", encoding="utf-8", errors="replace")])
    c2 = np.cumsum(v ** 2)
    sizes, idx = [], 0
    while idx < len(v) and len(sizes) < max_blocks:
        target = float(len(sizes) + 1)

        j = int(np.argmin(np.abs(c2[idx:] - target))) + idx
        if abs(c2[j] - target) > tol:
            break
        sizes.append(j - idx + 1)
        idx = j + 1
    return sizes, len(v) - idx

class CsfIndex:
    """global CSF index (1-based)  <->  (block no., index within block)."""

    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.offsets = np.cumsum([0] + [b.n_csf for b in self.blocks])
        self.n_total = int(self.offsets[-1])

    def block_of(self, g):
        if not 1 <= g <= self.n_total:
            raise IndexError(f"global CSF index {g} outside 1..{self.n_total}")
        k = int(np.searchsorted(self.offsets, g, side="right")) - 1
        return self.blocks[k]

    def local_of(self, g):
        b = self.block_of(g)
        return b.no, g - int(self.offsets[b.no - 1])

    def global_of(self, block_no, local):
        return int(self.offsets[block_no - 1]) + local

    def csfwgt_line(self, g):
        self.block_of(g)
        return g

    def jp_of(self, g):
        return self.block_of(g).jp

def record_at(path, row):
    """The 3 raw lines of the `row`-th CSF (1-based, counted over the whole file)."""
    if row < 1:
        raise ValueError(f"row must be >= 1, got {row}")
    n = 0
    for r in iter_csf_records(path):
        n += 1
        if n == row:
            return r.lines
    raise IndexError(f"{path}: fewer than {row} CSFs")

def _main(argv):
    if len(argv) < 2:
        print(__doc__)
        print("usage: python RARE_grasp_blocks.py <rcsf.out> [csfwgt.dat]")
        return 1

    blocks, meta = parse_csf_blocks(argv[1])
    print(f"--- CSF list: {argv[1]} ---")
    print(f"  total CSFs      : {meta['n_csf_total']}")
    print(f"  '*' separators  : {meta['separator_lines']}"
          + ("   !! stray (not between blocks)" if meta["stray_separators"] else ""))
    for b in blocks:
        print(f"  {b}   2J = {b.j2:g}")
    idx = CsfIndex(blocks)
    print(f"  block offsets (0-based, into csfwgt): "
          f"{[int(o) for o in idx.offsets[:-1]]}")

    if len(argv) > 2:
        sizes, tail = detect_block_sizes_from_csfwgt(argv[2])
        print(f"--- csfwgt: {argv[2]} ---")
        print(f"  blocks closed by normalisation : {sizes}")
        print(f"  trailing lines closing no block: {tail}")
        rcsf_sizes = [b.n_csf for b in blocks]
        if sizes == rcsf_sizes and tail == 0:
            print("  OK: csfwgt block sizes == CSF-list block sizes "
                  "-> csfwgt line number == global CSF index.")
        else:
            print("  MISMATCH:")
            print(f"    CSF list  : n_blocks={len(rcsf_sizes)} sizes={rcsf_sizes} "
                  f"total={sum(rcsf_sizes)}")
            print(f"    csfwgt    : n_blocks={len(sizes)} sizes={sizes} "
                  f"complete={sum(sizes)} (+{tail} unclosed)")
            print("    -> csfwgt does NOT correspond to this CSF list, or is "
                  "truncated / a part of the list.  DO NOT index it.")
    return 0

if __name__ == "__main__":
    sys.exit(_main(sys.argv))
