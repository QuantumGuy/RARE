import tensorflow as tf
from RARE_sieve import *
from RARE_model import *
import numpy as np
import os
import glob
import random

def _env_float(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)

_TF_THREADS = int(os.environ.get("TF_THREADS", str(os.cpu_count() or 0)))

def _setup_tf_threads():
    if _TF_THREADS > 0:
        tf.config.threading.set_intra_op_parallelism_threads(_TF_THREADS)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    return _TF_THREADS

_TF_THREADS_APPLIED = _setup_tf_threads()

def _safe_apply_batch(num_orbitals, filters=96, mem_limit_gb=8.0):
    """Chunk size for nn_apply_to_pool: the conv-stem activations dominate.

    bytes/sample ~= n_orb * filters * float32 * a few live buffers.  The
    [100, 10000] clamp is the one the attention-era estimator used, so the
    production chunk size did not change when the attention block was removed.
    """
    bytes_per_sample = num_orbitals * filters * 4 * 3
    safe_bytes = mem_limit_gb * 1e9 * 0.3
    return max(100, min(10000, int(safe_bytes / bytes_per_sample)))

def _pick_basis_file():
    """Use whichever feature file is present: V4 (7ch) > V3 (4ch) > base (3ch).
    The same driver therefore runs Re (rcsf_aug_v4.npy), Re V3 (rcsf_aug.npy),
    or Yb/base (rcsf.npy) unchanged."""
    for cand in ("rcsf_aug_v4.npy", "rcsf_aug.npy", "rcsf.npy"):
        if os.path.exists(cand):
            return cand
    return "rcsf_aug_v4.npy"

filenames = {
    "full_basis_npy": _pick_basis_file(),
    "full_grasp_inp": "rcsf.full",
    "head_grasp_inp": "rcsf.head",
    "curr_grasp_inp": "rcsf.inp",
    "radial_wf": "rwfn.prim.inp",
    "grasp_out_weights": "csfwgt_rmcdhf_mpi.dat",
    "rmcdhf_sum": "rmcdhf.sum",
    "grasp_script": "run_grasp.sh",
}

LOAD_DIR = "save_init_random_v4"

LABEL_MODE = os.environ.get("RARE_LABEL_MODE", "top")  # "top" or "cutlog"
CUTLOG = _env_float("RARE_CUTLOG", -8.6)               # cutlog mode only
LABEL_FIRST_FRAC = _env_float("RARE_LABEL_FIRST_FRAC", 0.05)
LABEL_STEP = _env_float("RARE_LABEL_STEP", 0.5)

BALANCING_RATIO = _env_float("RARE_BALANCING_RATIO", 0.6)
PRED_THRESHOLD = 0.5
PRED_TOP_FRACTION = _env_float("RARE_PRED_TOP_FRACTION", 0.10)
BALANCE_POS_FRAC = None
CLASS_WEIGHT = None
SEED = None
# Reproducible tutorial/debug runs.  For production set SEED = None (or
# comment out this block) so that each run samples independently.
if SEED is not None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

APPL_MAX_AT_ONCE = 40000
SAVE_DIR = f"save_cutlog_{CUTLOG:.1f}_v4"

def _autodetect_input_features(default=7):
    """Derive input_features from the ACTUAL feature file columns / rcsf.head
    orbital count, so one driver handles any layout (Yb 3ch, Re V3 4ch, RARE
    7ch).  Falls back to `default` if the files are not present yet."""
    try:
        if not os.path.exists("rcsf.head"):
            return default
        with open("rcsf.head") as f:
            for _ in range(3):
                f.readline()
            line = f.readline().rstrip()
        norb = len([c for c in (line[i:i + 5] for i in range(0, len(line), 5))
                    if c.strip()])
        if norb <= 0:
            return default
        for cand in ("rcsf_aug_v4.npy", "rcsf_aug.npy", "rcsf.npy"):
            if os.path.exists(cand):
                cols = int(np.load(cand, mmap_mode="r").shape[1])
                if cols % norb == 0:
                    return cols // norb
        return default
    except Exception as e:
        print(f"  [autodetect] INPUT_FEATURES fallback to {default}: {e}")
        return default

INPUT_FEATURES = _autodetect_input_features()

EPOCHS = 100

BATCH_SIZE = 32

VALIDATION_SPLIT = 0.2

EARLY_STOPPING_PATIENCE = 8
EARLY_STOPPING_MIN_DELTA = 0.001

LEARNING_RATE = 0.001

WARM_START = False

def get_new_model(num_params):
    num_orbitals = num_params // INPUT_FEATURES
    print(f"\n[RARE] building csf_net model, "
          f"input={num_orbitals}x{INPUT_FEATURES}")
    return build_csf_net(
        num_params=num_params,
        input_features=INPUT_FEATURES,
        conv_filters=(96, 16),
        dropout=0.1,
        focal_loss_gamma=2.0,
        focal_loss_alpha=0.75,
        learning_rate=LEARNING_RATE,
        task="classify",
        cutlog=CUTLOG,
    )

LOSS_FN = "categorical_crossentropy"
LOSS_DESC = "categorical_crossentropy"
METRICS = ["accuracy",
           tf.keras.metrics.AUC(name="auc"),
           tf.keras.metrics.Precision(class_id=1, name="precision1"),
           tf.keras.metrics.Recall(class_id=1, name="recall1")]
ES_MONITOR = "val_auc"

def _warm_start_incompatible(model, num_orbitals, n_out):
    """Why a saved model cannot be reused, or None if it can.

    tf.keras.models.load_model() rebuilds the architecture FROM THE FILE, so a
    configuration change does NOT make it raise -- it silently hands back the
    OLD architecture, and because every round saves the model it just trained,
    the change would be undone forever.  In particular an archive written by
    the older convformer build carries a MultiHeadAttention block that this
    version no longer creates: continuing from one would resurrect the
    attention model and make the architecture change look like it did nothing.
    So check what came back before trusting it.
    """
    try:
        in_shape = model.input_shape
        if isinstance(in_shape, list):
            in_shape = in_shape[0]
        if tuple(in_shape[1:]) != (num_orbitals, INPUT_FEATURES):
            return (f"its input is {tuple(in_shape[1:])}, the configured one is "
                    f"{(num_orbitals, INPUT_FEATURES)}")
        out_shape = model.output_shape
        if isinstance(out_shape, list):
            out_shape = out_shape[0]
        if int(out_shape[-1]) != n_out:
            return f"it has {int(out_shape[-1])} output(s), not {n_out}"

        if any("mha" in layer.name for layer in model.layers):
            return ("it was built with self-attention, which this version no "
                    "longer creates (point LOAD_DIR at a clean start, or "
                    "delete the stale save_*/model/)")
    except Exception as e:
        return f"it could not be inspected ({type(e).__name__}: {e})"
    return None

def main():
    bfile = _pick_basis_file()
    if LABEL_MODE == "top":
        labels = (f"top {100.0*LABEL_FIRST_FRAC:.0f}% of each block, then "
                  f"x10^-{LABEL_STEP:g} per round")
    else:
        labels = f"fixed cutlog {CUTLOG}"
    selection = (f"top {100.0*PRED_TOP_FRACTION:.1f}% of the pool"
                 if PRED_TOP_FRACTION else f"P(important) >= {PRED_THRESHOLD}")
    features = f"{INPUT_FEATURES}/orbital from {bfile}"
    if INPUT_FEATURES == 7:
        features += "   (occ, J2, J2cpl, eps, e_i, dN, dE)"
    print("=" * 72)
    print("RARE - reference-anchored active learning, one round")
    print(f"  labels     : {labels}")
    print(f"  selection  : {selection}   balancing ratio: {BALANCING_RATIO}")
    print(f"  features   : {features}")
    print(f"  model      : csf_net (CNN)   loss: {LOSS_DESC}")
    print(f"  training   : batch {BATCH_SIZE}, lr {LEARNING_RATE}, "
          f"epochs<={EPOCHS}, early stop on {ES_MONITOR} "
          f"(patience {EARLY_STOPPING_PATIENCE})")
    print(f"  seed       : {SEED}   warm start: {WARM_START}")
    print("=" * 72)

    gpus = tf.config.list_physical_devices('GPU')
    print(f"Device: {'GPU' if gpus else 'CPU'}")

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=ES_MONITOR,
        patience=EARLY_STOPPING_PATIENCE,
        min_delta=EARLY_STOPPING_MIN_DELTA,
        restore_best_weights=True,
        verbose=1,
        mode='max',
    )
    fit_params = {
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'verbose': 2,
        'validation_split': VALIDATION_SPLIT,
        'callbacks': [early_stopping],
    }

    ngm = Sieve(filenames)
    ngm.print_logs()

    for f_check in [filenames["grasp_out_weights"], filenames["rmcdhf_sum"]]:
        if not os.path.exists(f_check):
            print(f"\nERROR: {f_check} not found! Run GRASP first: sh run_grasp.sh")
            return

    smp = np.asarray(ngm.basis_params[:50000], dtype=np.float32)
    sig = float(np.abs(smp).sum()) / max(smp.size, 1)
    if sig < 1e-9:
        print("\nERROR: rcsf_aug_v4.npy is all zeros — the last run of")
        print("       RARE_features.py crashed before writing data.")
        print("       Re-copy the FIXED RARE_features.py, re-run it, then")
        print("       verify non-zero:")
        print("         python -c \"import numpy as np; a=np.load('rcsf_aug_v4.npy',")
        print("           mmap_mode='r'); print(float(np.abs(np.asarray(a[:100000])).sum()))\"")
        return
    print(f"  [RARE] feature file OK (mean |x| over sample = {sig:.4g})")

    if INPUT_FEATURES < 7:
        print(f"  WARNING: {bfile} holds only {INPUT_FEATURES} channels/orbital; "
              f"RARE uses 7. Re-run RARE_features.py to write rcsf_aug_v4.npy.")

    with open(filenames["grasp_out_weights"]) as f:
        n_csfwgt = sum(1 for _ in f)
    expect_onoff = n_csfwgt - ngm.prim_num

    def _onoff_count(d):
        try:
            return int(np.load(os.path.join(d, "arrays", "onoff.npy"),
                               mmap_mode="r").sum())
        except Exception:
            return -1

    load_dir = LOAD_DIR
    if load_dir and os.path.isdir(os.path.join(load_dir, "arrays")) \
            and _onoff_count(load_dir) == expect_onoff:
        pass
    else:
        load_dir = None
        for d in sorted(glob.glob("save_cutlog_*_v3")) \
                 + sorted(glob.glob("save_cutlog_*_v4")) \
                 + sorted(glob.glob("save_top_*_v4")) \
                 + sorted(glob.glob("save_qladder_*_v4")):
            if os.path.isdir(d) and _onoff_count(d) == expect_onoff:
                load_dir = d
                break
    if not load_dir:
        print(f"\nERROR: no save folder matches the current csfwgt "
              f"({expect_onoff} non-primary CSFs).  Searched, in this order: "
              f"save_cutlog_*_v3, save_cutlog_*_v4, save_top_*_v4, "
              f"save_qladder_*_v4.")
        print("       Grading is by onoff count only, so a matching state exists")
        print("       only AFTER GRASP has run for the selection that produced it.")
        print("       Fix: cp <that state>/arrays/rcsf.inp . && sh run_grasp.sh")
        print("       (or restore the arrays + csfwgt of the largest-onoff state).")
        return
    print(f"  [RARE] LOAD_DIR = {load_dir}  (onoff = {expect_onoff} matches csfwgt)")
    ngm.load_arrays(os.path.join(load_dir, "arrays"))
    if int(ngm.onoff.sum()) != expect_onoff:
        print(f"\nERROR: {load_dir}/arrays/onoff.npy has {int(ngm.onoff.sum())} "
              f"non-primary CSFs, but the current csfwgt has {expect_onoff}.")
        print("       Do NOT proceed — restore the matching arrays + csfwgt first.")
        return

    if WARM_START:

        wpath = os.path.join(load_dir, "model")
        try:
            saved = tf.keras.models.load_model(wpath, compile=False)
            why = _warm_start_incompatible(
                saved, ngm.params_num // INPUT_FEATURES,
                2)
            if why is None:
                ngm.model = saved
                print(f"\n  [RARE] WARM START from {wpath} "
                      f"(params_num={ngm.params_num})")

                ngm.logbuffer.write(
                    f"WARM START from {wpath} (params_num={ngm.params_num})\n")
            else:
                ngm.model = get_new_model(ngm.params_num)
                print(f"\n  [RARE] warm start SKIPPED: {wpath} does not match the "
                      f"current configuration\n         ({why}).\n"
                      f"         Training a fresh model: THIS round is cold, the "
                      f"next one can warm-start.")
        except Exception as e:
            ngm.model = get_new_model(ngm.params_num)
            print(f"\n  [RARE] warm start failed ({type(e).__name__}: {e}); "
                  f"training a fresh model instead")
    else:
        ngm.model = get_new_model(ngm.params_num)
        print(f"\n  [RARE] Fresh model on the reference-relative basis "
              f"(params_num={ngm.params_num})")
    ngm.fit_params = fit_params

    ngm.es_monitor = ES_MONITOR
    ngm.early_patience = EARLY_STOPPING_PATIENCE
    print(f"         inheriting confirmed weights from {load_dir}/arrays "
          f"({ngm.onoff.sum()} non-primary CSFs)")

    ngm.model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=LOSS_FN,
        metrics=METRICS,
    )

    ngm.pred_threshold = PRED_THRESHOLD
    ngm.pred_top_fraction = PRED_TOP_FRACTION
    ngm.imp_weight = 10.0

    if LABEL_MODE == "top":
        ngm.set_top_labels(LABEL_FIRST_FRAC, LABEL_STEP)
    elif LABEL_MODE != "cutlog":
        print(f"\nERROR: unknown LABEL_MODE '{LABEL_MODE}' "
              f"(use 'cutlog' or 'top'). Aborting.")
        return

    num_orbitals = ngm.params_num // INPUT_FEATURES
    safe_batch = _safe_apply_batch(num_orbitals)
    apply_batch = min(APPL_MAX_AT_ONCE, safe_batch)
    print(f"\n[Memory] Apply batch: {apply_batch}")

    ngm.prepare_next_atcomp_nn(CUTLOG, BALANCING_RATIO, apply_batch,
                               pos_target_frac=BALANCE_POS_FRAC, seed=SEED,
                               class_weight=CLASS_WEIGHT)

    save_dir = SAVE_DIR
    if LABEL_MODE == "top":
        save_dir = f"save_top_r{int(getattr(ngm, 'label_round', 0))}_v4"
    ngm.save_state(folder=save_dir)
    print(f"\nDone! Saved to: {save_dir}/")
    print("Next: sh run_grasp.sh   (rcsf.inp is already in this directory)")
    ngm.print_logs()
    return ngm

if __name__ == "__main__":
    main()
