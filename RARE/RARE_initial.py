from RARE_sieve import *
import numpy as np
import os

filenames = {
    "full_basis_npy": "rcsf.npy",

    "full_grasp_inp": "rcsf.full",
    "head_grasp_inp": "rcsf.head",
    "curr_grasp_inp": "rcsf.inp",
    "radial_wf": "rwfn.prim.inp",
    "grasp_out_weights": "csfwgt_rmcdhf_mpi.dat",
    "rmcdhf_sum": "rmcdhf.sum",
    "grasp_script": "run_grasp.sh",
}

INITIAL_RANDOM_FRAC = float(
    os.environ.get("RARE_INITIAL_RANDOM_FRAC", "0.05"))
SEED = None
SAVE_DIR = "save_init_random_v4"

def main():
    pct = 100.0 * INITIAL_RANDOM_FRAC
    print("=" * 70)
    print(f"RARE — clean restart (random {pct:g}% initial state)")
    print(f"  basis: rcsf.npy  |  random fraction: {pct:g}%  |  seed: {SEED}")
    print("=" * 70)

    ngm = Sieve(filenames)
    ngm.print_logs()

    smp = np.asarray(ngm.basis_params[:50000], dtype=np.float32)
    if float(np.abs(smp).sum()) / max(smp.size, 1) < 1e-9:
        print("\nERROR: rcsf.npy is all zeros. Run `python RARE_gen_rcsf.py` first.")
        return
    print("  [init] basis file OK")

    # Warn about missing inputs but do not stop: rcsf.inp can still be
    # written from the files that are present.
    outputs = {"curr_grasp_inp", "grasp_out_weights", "rmcdhf_sum"}
    for key, f_check in filenames.items():
        if key in outputs:
            continue
        if not os.path.exists(f_check):
            print(f"  WARNING: {f_check} missing; continuing "
                  f"(rcsf.inp will still be written).")

    np.random.seed(SEED)
    ngm.initialize_arrays()
    ngm.prepare_first_atcomp_rand(random_frac=INITIAL_RANDOM_FRAC)

    ngm.save_arrays(os.path.join(SAVE_DIR, "arrays"))
    print(f"\nDone! Saved to: {SAVE_DIR}/arrays/")
    print(f"Next: sh run_grasp.sh   (rcsf.inp already written to this directory)")
    print("      -> RARE_check_energy.py  ->  RARE_features.py  ->  RARE_pick.py")
    ngm.print_logs()

if __name__ == "__main__":
    main()
