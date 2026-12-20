"""
RARE_gen_rcsf.py — generate rcsf.npy base features from rcsf.full + rcsf.head
=============================================================================
Usage (in ~/Re, where rcsf.full and rcsf.head live):
    python RARE_gen_rcsf.py                      # J2tot = 5  (Re187 J=5/2)
    python RARE_gen_rcsf.py --j2tot 0            # J=0 target (Ca I / Sr I 1S0, Yb I 1S0 ...)
    python RARE_gen_rcsf.py --j2norm capacity    # atom-independent J scaling (transfer)
    python RARE_gen_rcsf.py --j2norm j2tot       # original PRL normalization (J>0 only)

j2tot  = 2*J of the target level. 0 for a J=0 state.
j2norm = "raw" (default, J=0-safe, matches the Yb pipeline) |
         "capacity" (J=0-safe + atom-independent, for cross-atom transfer) |
         "j2tot" (original PRL J2/J2tot, kept as baseline; auto-guards J=0).
=============================================================================
"""
import argparse
from RARE_pond import *

filenames = {
    "full_basis_npy": "rcsf.npy",
    "full_grasp_inp": "rcsf.full",
    "head_grasp_inp": "rcsf.head",
}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--j2tot", type=int, default=None,
                    help="2*J of the target level.  DEFAULT (omitted): each "
                         "CSF's own total 2J is read from the last four "
                         "characters of its coupling line, which is where GRASP "
                         "writes it -- so a single-J list and a multi-J list "
                         "(several '*' separated blocks) both work with no "
                         "argument.  Pass a number only to FORCE one value for "
                         "every CSF (old single-J behaviour, e.g. 5 = Re187 "
                         "J=5/2, 0 = a J=0 state).")
    ap.add_argument("--j2norm", default="raw", choices=["raw", "capacity", "j2tot"],
                    help="Angular-momentum feature normalization. "
                         "'raw' (default) is J=0-safe; 'capacity' is J=0-safe and "
                         "atom-independent (transfer-friendly); 'j2tot' reproduces "
                         "the original PRL code and breaks at J=0.")
    args = ap.parse_args()

    print(f"  [gen] J2tot = {args.j2tot}  |  j2_norm_mode = '{args.j2norm}'")
    produce_basis_npy(
        filenames["full_basis_npy"],
        filenames["full_grasp_inp"],
        filenames["head_grasp_inp"],
        args.j2tot,
        j2_norm_mode=args.j2norm,
    )
    print("  -> rcsf.npy written (J-robust features).")

if __name__ == "__main__":
    main()
