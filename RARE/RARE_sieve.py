import time
import io
import os
import sys
import numpy as np

try:
    from RARE_grasp_blocks import scan_csf_file, write_grasp_csf_list
except ImportError:

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from RARE_grasp_blocks import scan_csf_file, write_grasp_csf_list
    except ImportError as e:
        raise ImportError(
            "RARE_grasp_blocks.py must sit next to RARE_sieve.py (or on "
            "PYTHONPATH) -- keep RARE_grasp_blocks.py next to RARE_sieve.py.\n"
            f"  (looked in {os.path.dirname(os.path.abspath(__file__))} too)"
        ) from e

class Sieve:

    def print_logs(self):
        print(self.logbuffer.getvalue())
        return None

    def load_basis_npy(self):
        self.basis_params = np.load(self.filenames["full_basis_npy"], mmap_mode='r')
        self.basis_size, self.params_num = self.basis_params.shape
        return None

    def read_prim_num(self):
        """Per-(J,pi)-block bookkeeping of the primary CSFs.

        Single block (the original Re187 situation): every CSF of rcsf.head is
        a primary and the whole pool belongs to that one block -- identical to
        the original behaviour.

        Several blocks: the map is read from csf_blocks.npz, written once by
        pond.produce_basis_npy.  Attributes set here:

            n_prim_blocks[k]  number of primary CSFs of block k
            n_pool_blocks[k]  number of pool CSFs of block k
            block_jp[k]       '5/2+', ...
            pool_block_start  (n_blocks+1,) pool-index offset of each block
            prim_num          TOTAL primaries over all blocks
        """
        sidecar = self.filenames.get("csf_blocks_npz", "csf_blocks.npz")
        if os.path.exists(sidecar):
            d = np.load(sidecar, allow_pickle=True)
            self.n_prim_blocks = [int(x) for x in d["n_prim"]]
            self.n_pool_blocks = [int(x) for x in d["n_pool"]]
            self.block_jp = [str(x) for x in d["jp"]]
        else:
            head_blocks = scan_csf_file(self.filenames["head_grasp_inp"])
            self.n_prim_blocks = [b.n_csf for b in head_blocks]
            self.block_jp = [b.jp for b in head_blocks]
            if len(head_blocks) > 1:
                raise ValueError(
                    f"rcsf.head holds {len(head_blocks)} (J,pi) blocks but "
                    f"{sidecar} is missing, so the pool cannot be split per "
                    f"block.  Run RARE_gen_rcsf.py first (it writes the block map).")
            self.n_pool_blocks = [self.basis_size]

        self.n_blocks = len(self.n_prim_blocks)
        self.prim_num = int(sum(self.n_prim_blocks))
        self.pool_block_start = np.cumsum([0] + list(self.n_pool_blocks))

        self.pool_blk = np.searchsorted(
            self.pool_block_start, np.arange(self.basis_size), side="right")
        if int(self.pool_block_start[-1]) != self.basis_size:
            raise ValueError(
                f"block map says {int(self.pool_block_start[-1])} pool CSFs but "
                f"{self.filenames['full_basis_npy']} has {self.basis_size} rows "
                f"-- regenerate the features with RARE_gen_rcsf.py.")
        return None

    def __init__(self, filenames):
        self.filenames=filenames
        self.load_basis_npy()
        self.read_prim_num()

        self.logbuffer = io.StringIO()
        self.logbuffer.write("\n**************************\n")
        self.logbuffer.write(f"RARE manager created.\n")
        self.logbuffer.write(f"Full basis contains {self.basis_size} non-primary states\n")
        self.logbuffer.write(f"\tcharacterized by {self.params_num} parameters.\n")
        self.logbuffer.write(f"Number of primary states: {self.prim_num}\n")
        return None

    def initialize_arrays(self):
        self.onoff = np.zeros(self.basis_size, dtype=bool)

        self.wgts = np.zeros(self.basis_size,
                             dtype=getattr(np, "float128", np.float64))
        self.mark_bal = np.zeros(self.basis_size, dtype=bool)
        self.logbuffer.write("Arrays initialized.\n")
        return None

    def initialize_nnsetup(self, get_new_model, fit_params):
        self.model = get_new_model(self.params_num)
        self.fit_params = fit_params
        self.logbuffer.write("NN-setup initialized.\n")
        return None

    def initialize_state(self, get_new_model, fit_params):
        self.logbuffer.write("Initialization...\n")
        self.initialize_arrays()
        self.initialize_nnsetup(get_new_model, fit_params)
        return None

    def save_arrays(self, folder):

        if not os.path.exists(folder):
            os.makedirs(folder)

        arrays_to_save = {}
        arrays_to_save["onoff"] = self.onoff
        arrays_to_save["wgts"] = self.wgts
        arrays_to_save["mark_train"] = self.mark_train
        arrays_to_save["mark_apply"] = self.mark_apply
        arrays_to_save["mark_bal"] = getattr(
            self, "mark_bal", np.zeros(self.basis_size, dtype=bool))

        if getattr(self, "label_base_thr", None) is not None:
            arrays_to_save["label_base_thr"] = np.asarray(
                self.label_base_thr, dtype=np.float64)
            arrays_to_save["label_round"] = np.asarray(
                [int(getattr(self, "label_round", 0))], dtype=np.int64)

        for arr_name, arr_npy in arrays_to_save.items():
            arr_path = os.path.join(folder, f"{arr_name}.npy")
            with open(arr_path, "bw") as f:
                np.save(f, arr_npy)

        if os.path.exists(self.filenames["grasp_out_weights"]):
            os.system(f'cp {self.filenames["grasp_out_weights"]} {folder}')

        if os.path.exists(self.filenames["rmcdhf_sum"]):
            os.system(f'cp {self.filenames["rmcdhf_sum"]} {folder}')

        if os.path.exists(self.filenames["curr_grasp_inp"]):
            os.system(f'cp {self.filenames["curr_grasp_inp"]} {folder}')

        self.logbuffer.write("Arrays saved.\n")
        return None

    def save_nnsetup(self, folder):
        self.model.save(folder)
        self.logbuffer.write("NN-setup saved (model only).\n")
        return None

    def save_state(self, folder):
        self.logbuffer.write("Saving...\n")
        arrays_folder = os.path.join(folder, "arrays")
        self.save_arrays(arrays_folder)

        if getattr(self, "model", None) is not None:
            nnsetup_folder = os.path.join(folder, "model")
            self.save_nnsetup(nnsetup_folder)
        else:
            self.logbuffer.write("No NN model to save (post-processing run).\n")

        try:
            with open(os.path.join(folder, "run_log.txt"), "w",
                      encoding="utf-8") as f:
                f.write(self.logbuffer.getvalue())
        except OSError as e:
            self.logbuffer.write(f"WARNING: could not write run_log.txt ({e})\n")
        return None

    def load_arrays(self, folder):
        arrays_loaded = {}
        for arr_name in "onoff wgts mark_train mark_apply".split():
            arr_path = os.path.join(folder, f"{arr_name}.npy")
            with open(arr_path, "rb") as f:
                arrays_loaded[arr_name] = np.load(f)

        self.onoff = arrays_loaded["onoff"]
        self.wgts = arrays_loaded["wgts"]
        self.mark_train = arrays_loaded["mark_train"]
        self.mark_apply = arrays_loaded["mark_apply"]

        try:
            with open(os.path.join(folder, "mark_bal.npy"), "rb") as f:
                self.mark_bal = np.load(f)
        except FileNotFoundError:
            self.mark_bal = np.zeros(self.basis_size, dtype=bool)

        try:
            with open(os.path.join(folder, "label_base_thr.npy"), "rb") as f:
                self.label_base_thr = np.load(f)
            with open(os.path.join(folder, "label_round.npy"), "rb") as f:
                self.label_round = int(np.load(f)[0])
            self.logbuffer.write(
                f"TOP labels state loaded (rung {self.label_round}).\n")
        except FileNotFoundError:
            self.label_base_thr = None
            self.label_round = 0

        self.logbuffer.write("Arrays loaded.\n")
        return None

    def load_nnsetup(self, folder, fit_params):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(folder)
        self.fit_params = fit_params
        self.logbuffer.write("NN-setup loaded.\n")
        return None

    def load_state(self, folder, fit_params):
        self.logbuffer.write("Loading...\n")
        arrays_folder = os.path.join(folder, "arrays")
        self.load_arrays(arrays_folder)
        nnsetup_folder = os.path.join(folder, "model")
        self.load_nnsetup(nnsetup_folder, fit_params)
        return None

    def _active_block_list(self):
        return getattr(self, "active_blocks", None) or list(range(1, self.n_blocks + 1))

    def _active_pool_sel(self):
        """Ascending pool indices that are marked AND inside an active block.

        With `active_blocks` set, the CSFs of the other blocks are not written
        to rcsf.inp at all, so they must not be looked for in csfwgt either.
        """
        sel = np.where(self.onoff)[0]
        act = self._active_block_list()
        if len(act) == self.n_blocks:
            return sel
        blk = np.searchsorted(self.pool_block_start, sel, side="right")
        keep = np.isin(blk, act)
        if not keep.all():
            self.logbuffer.write(
                f"\tNOTE: {int((~keep).sum())} marked CSFs lie in inactive "
                f"blocks and are ignored (active_blocks={act}).\n")
        return sel[keep]

    def write_atcomp_input(self):
        """rcsf.inp = header + per block [primaries][selected pool CSFs].

        Each (J,pi) block must stay CONTIGUOUS and consecutive blocks must be
        separated by a line holding a single '*' -- without it GRASP cannot
        tell where one J block ends and the next begins.  For a single-block
        list this is exactly the original file (no '*' is emitted).

        `active_blocks` (optional, 1-based) restricts the run to a subset of
        the blocks; by default every block is computed.
        """
        active = getattr(self, "active_blocks", None) or list(range(1, self.n_blocks + 1))

        t0 = time.perf_counter()
        _n_prim_written, n_pool_written = write_grasp_csf_list(
            self.filenames["full_grasp_inp"],
            self.filenames["head_grasp_inp"],
            self.filenames["curr_grasp_inp"],
            self.n_prim_blocks,
            self.onoff,
            active_blocks=active,
        )
        self.t_write = time.perf_counter() - t0

        n_marked = len(self._active_pool_sel())
        if n_pool_written != n_marked:
            raise ValueError(
                f"wrote {n_pool_written} pool CSFs but onoff marks {n_marked} "
                f"(within the active blocks) -- the block map is out of sync "
                f"with the pool.")

        os.system('cp ' + self.filenames["radial_wf"] + ' rwfn.inp')
        return None

    def csfwgt_layout(self):
        """Where the selected pool CSFs sit in csfwgt.

        write_atcomp_input lays rcsf.inp out block by block as
        [primaries][selected pool], so the pool entries are NOT one contiguous
        run at the end of the file once there is more than one (J,pi) block.
        Returns (rows, n_rows_expected), both 0-based pool-CSF ordering.
        """
        sel_idx = self._active_pool_sel()
        act = self._active_block_list()
        blk = np.searchsorted(self.pool_block_start, sel_idx, side="right") - 1
        rows = np.empty(sel_idx.shape[0], dtype=np.int64)
        n_total = 0
        for k in range(self.n_blocks):
            if (k + 1) not in act:
                continue
            m = (blk == k)
            n_sel = int(m.sum())
            if n_sel:
                rows[m] = n_total + self.n_prim_blocks[k] + np.arange(n_sel)
            n_total += self.n_prim_blocks[k] + n_sel
        return rows, n_total

    def read_atcomp_output(self):

        t0 = time.perf_counter()
        with open(self.filenames["grasp_out_weights"], 'r') as f:
            txt = f.read()

        if 'D' in txt:
            txt = txt.replace('D', 'E')
        if 'd' in txt:
            txt = txt.replace('d', 'e')
        csfwgts = np.array(txt.split(), dtype=np.float64)

        rows, n_expect = self.csfwgt_layout()
        if csfwgts.shape[0] != n_expect:
            raise ValueError(
                f"{self.filenames['grasp_out_weights']} has {csfwgts.shape[0]} "
                f"rows but the current rcsf.inp ({self.prim_num} primaries + "
                f"{int(self.onoff.sum())} selected pool) needs {n_expect}.\n"
                f"  Either GRASP has not been re-run since the selection changed, "
                f"or the csfwgt was written by a run with a different CSF list "
                f"(check that every (J,pi) block of your rcsf.inp is separated "
                f"by a line holding a single '*' and that wc -l csfwgt equals "
                f"the total CSF count).")

        self.wgts[self._active_pool_sel()] = csfwgts[rows] ** 2
        self.t_read = time.perf_counter() - t0
        return None

    def set_quantile_labels(self, frac):
        """Per-(J,pi)-block RANK labels: the top `frac` of EACH block is important.

        Replaces the single absolute |c|^2 threshold by a per-block one, taken as
        the (1-frac) quantile of that block's weights among the CSFs marked for
        training.  The label rate is then IDENTICAL in every block by
        construction, so a block with a fatter tail can no longer dominate the
        training set -- and no per-block cutoffs have to be chosen by hand:
        `frac` is the only knob (the CUTLOG ladder becomes a ladder of fracs).

        Motivation, measured on a 4-block run: with a fixed cutlog = -8.6 the
        same rung kept 10.6% of a 648-CSF block but only 3.5% of a 1729-CSF one;
        equalising at 10% would need log10 thresholds of -8.44 and -10.27.

        At the CSF level this is well defined precisely BECAUSE a jj-coupled CSF
        belongs to exactly one (J,pi) block, so its weight has a single source --
        the aggregation problem a configuration-level representation has to
        patch with max_k does not arise here.
        """
        self.label_mode = "quantile"
        self.label_frac = float(frac)
        self.logbuffer.write(
            f"Quantile labels ENABLED: top {100.0*frac:.2f}% of EACH (J,pi) block "
            f"counts as important (per-block threshold, not one cutlog).\n")
        return None

    def set_top_labels(self, first_frac, step=0.5):
        """Per-block TOP labels: data-driven start + fixed ladder afterwards.

        Round 0 (the first screening) keeps the top `first_frac` of each block,
        so the run starts at a per-block, distribution-aware point instead of
        an arbitrary cutlog.  Every later round loosens all blocks by the SAME
        amount:

            thr_k(n) = thr_k(0) * 10 ** (-step * n)

        so the relative offsets between blocks (measured at round 0) are kept
        for the whole trajectory, and the ladder itself stays a single number --
        the same picture as the author's -8.5 -> -10.5 ladder, but with the
        starting rung taken from the data rather than guessed.

        thr_k(0) and the round counter are stored in the saved state, so the
        ladder is reproducible across the per-iteration restarts.

        In this mode CUTLOG no longer drives the labels or the exclusion; the
        ladder is advanced automatically once per iteration.
        """
        self.label_mode = "top"
        self.label_frac0 = float(first_frac)
        self.cutlog_step = float(step)

        if getattr(self, "label_base_thr", None) is None:
            self.label_round = 0
        self.logbuffer.write(
            f"TOP labels ENABLED: start at the top "
            f"{100.0*first_frac:.2f}% of each block, loosened by x10^-{step:g} "
            f"per round.\n")
        return None

    def _block_quantile_thresholds(self, frac, base_mask, tag):
        """Per-block (1-frac) quantile of self.wgts over `base_mask`."""
        thr = np.full(self.n_blocks, np.inf)
        for k in range(self.n_blocks):
            m = (self.pool_blk == k + 1) & base_mask
            if not m.any():
                self.logbuffer.write(
                    f"\t[labels] block {k + 1} ({self.block_jp[k]}): no {tag} "
                    f"CSFs -- threshold left at +inf (nothing labelled important).\n")
                continue
            thr[k] = float(np.quantile(self.wgts[m], 1.0 - frac))
        return thr

    def importance_thresholds(self, cutlog, over="train", log=False, exclude=False):
        """Per-CSF importance threshold, an array aligned with self.wgts.

        label_mode 'weight'   -> the constant 10**cutlog (original recipe)
                   'quantile' -> per block, the (1-label_frac) quantile of that
                                 block's weights over `over` ("train" = the CSFs
                                 marked for training, "onoff" = all computed)
        """
        mode = getattr(self, 'label_mode', 'weight')
        if mode not in ("quantile", "top"):
            return np.full(self.basis_size, 10.0 ** cutlog)

        base = self.mark_train if over == "train" else self.onoff

        if mode == "quantile":
            frac = float(getattr(self, 'label_frac', 0.05))
            per_block = self._block_quantile_thresholds(frac, base, over)
            tag = f"top {100.0*frac:.1f}% of the block"
        else:
            step = float(getattr(self, 'cutlog_step', 0.5))
            if getattr(self, 'label_base_thr', None) is None:

                frac0 = float(getattr(self, 'label_frac0', 0.15))
                self.label_base_thr = self._block_quantile_thresholds(frac0, base, over)
                self.label_round = 0
                self.logbuffer.write(
                    f"\t[labels] TOP START: per-block thresholds from the top "
                    f"{100.0*frac0:.1f}% of each block, log10 = "
                    + ", ".join(f"b{k+1}:{np.log10(max(t, 1e-30)):.2f}"
                                for k, t in enumerate(self.label_base_thr)) + "\n")
            n = int(getattr(self, 'label_round', 0))
            per_block = self.label_base_thr * 10.0 ** (-step * n)
            tag = (f"round-0 (top {100.0*float(getattr(self, 'label_frac0', 0.15)):.1f}%)"
                   if n == 0 else f"top rung {n} (x10^-{step * n:g})")

        thr = per_block[self.pool_blk - 1]
        if log:
            for k in range(self.n_blocks):
                in_blk = (self.pool_blk == k + 1)
                kept = int((in_blk & (self.wgts > thr)).sum())
                self.logbuffer.write(
                    f"\t[labels] block {k + 1} ({self.block_jp[k]}) {tag}: "
                    f"|c|^2 >= {per_block[k]:.3e} "
                    f"(log10 = {np.log10(max(per_block[k], 1e-30)):.2f}), "
                    f"{kept} CSFs\n")
        return thr

    def prepare_first_atcomp_rand(self, random_frac):
        self.logbuffer.write("\n**************************\n")
        self.logbuffer.write("RARE: preparing the first atomic computation on random states...\n")

        init_num = int(self.basis_size * random_frac)
        self.logbuffer.write(f"Chosen random fraction: {random_frac}\n")
        self.logbuffer.write(f"\tresulting in {init_num} non-primary initial basis states.\n")

        part_ind = np.random.choice(self.basis_size, init_num, replace=False)
        self.onoff[part_ind] = True
        self.mark_train = self.onoff.copy()
        self.mark_apply = ~self.onoff
        self.mark_bal = np.zeros(self.basis_size, dtype=bool)
        self.mark_bal[part_ind] = True

        self.write_atcomp_input()
        self.logbuffer.write("Ready for the atomic computation.\n")
        return None

    def adjust_features_to_nn(self, X):
        nn_inp_shape = self.model.input_shape
        if len(nn_inp_shape) > 2:
            nn_channels_shape = nn_inp_shape[2:]
            return X.reshape(X.shape[0], -1, *nn_channels_shape)
        else:
            return X

    def adjust_answers_to_nn(self, y):
        """One-hot labels whose WIDTH comes from the model, not from the data.

        tf.keras.utils.to_categorical() infers num_classes = max(y) + 1, so a
        label set that happens to be all-negative comes back as an (N, 1) array
        and the model then dies inside its own loss with

            ValueError: slice index 1 of dimension 1 out of bounds
            ... 'focal_loss/strided_slice' with input shapes: [?,1]

        which says nothing about labels.  Passing the output-layer width makes
        the label shape independent of the data; a degenerate pool is then
        caught where it belongs (see the n_pos_all check in nn_train_on_cutlog).
        """
        import tensorflow as tf
        n_out = None
        try:
            shape = self.model.output_shape
            if isinstance(shape, (list, tuple)) and shape \
                    and isinstance(shape[0], (list, tuple)):
                shape = shape[0]
            n_out = int(shape[-1])
        except Exception:
            n_out = None
        if n_out and n_out > 1:
            return tf.keras.utils.to_categorical(y, num_classes=n_out)
        return tf.keras.utils.to_categorical(y)

    def nn_prediction_to_importance(self, y):

        if y.shape[1] == 1:
            threshold = getattr(self, 'pred_threshold', -8.6)
            return (y[:, 0] >= threshold)
        frac = getattr(self, 'pred_top_fraction', None)
        if frac is not None and 0.0 < frac < 1.0:
            n_sel = max(1, int(round(len(y) * frac)))
            order = np.argsort(y[:, 1])[::-1]
            sel = np.zeros(len(y), dtype=bool)
            sel[order[:n_sel]] = True
            return sel
        threshold = getattr(self, 'pred_threshold', 0.5)
        return (y[:, 1] >= threshold)

    def nn_train_on_cutlog(self, cutlog, pos_target_frac=None, seed=None,
                           class_weight="auto"):
        """
        Train on the marked CSFs.

        Default (V2.4): train on the FULL marked pool (all CSFs), matching
        the original CNN recipe.  V2.3's balanced subsample used only ~6k of
        42k CSFs and the selected CSFs captured far less energy than the
        paper's — so subsampling is now OFF by default.

        pos_target_frac: if set (0 < frac < 1), OPTIONALLY keep all important
          CSFs and subsample unimportant ones so that "important" is
          `pos_target_frac` of the training set (V2.3 behaviour).

        class_weight: "auto" -> weight the minority class by n_neg/n_pos so
          the full imbalanced pool is learned robustly (the original CNN uses
          plain CE with no weighting and also works; auto is strictly safer).
          None -> plain cross-entropy, exactly like the original CNN.
          Selection is rank-based, so the calibration shift from class
          weighting does not affect the top-fraction selection.
        """
        import tensorflow as tf

        mode = getattr(self, 'label_mode', 'weight')
        if mode == "quantile":
            self.logbuffer.write(
                f"NN-training with PER-BLOCK QUANTILE labels: top "
                f"{100.0*getattr(self, 'label_frac', 0.05):.2f}% of each (J,pi) "
                f"block is important\n")
        elif mode == "top":
            n = int(getattr(self, 'label_round', 0))
            step = float(getattr(self, 'cutlog_step', 0.5))
            detail = (f"round-0 top {100.0*float(getattr(self, 'label_frac0', 0.15)):.0f}%"
                      if n == 0 else f"thresholds x10^-{step*n:g} from round 0")
            self.logbuffer.write(
                f"NN-training with per-block TOP labels: "
                f"rung {n} ({detail})\n")
        else:
            self.logbuffer.write(f"NN-training on cutlog: {cutlog}\n")

        imp = self.wgts
        X_train = self.basis_params[self.mark_train, :]
        w_train = imp[self.mark_train]
        thr = self.importance_thresholds(
            cutlog, over="train", log=(mode in ("quantile", "top")))
        y_train_bool = (w_train > thr[self.mark_train])

        n_pos_all = int(y_train_bool.sum())
        n_neg_all = int((~y_train_bool).sum())
        if n_pos_all == 0:
            thr_tr = float(np.max(thr[self.mark_train])) if self.mark_train.any() else 0.0
            wmax = float(np.max(w_train)) if len(w_train) else 0.0
            raise SystemExit(
                "\nERROR: not a single CSF in the training pool is above the "
                "importance threshold -- there is nothing to learn from.\n"
                f"       label_mode = {mode!r}   threshold = {thr_tr:.3e} "
                f"(log10 = {np.log10(max(thr_tr, 1e-300)):.2f})\n"
                f"       pool = {len(w_train)} CSFs, largest |c|^2 in it = {wmax:.3e}\n"
                + ("       The weights are ALL ZERO in this pool.  Either it was\n"
                   "       marked for the NEXT GRASP run and has not been computed\n"
                   "       yet -- read the coefficient file first, which is what a\n"
                   "       real round does before training -- or the state predates\n"
                   "       any coefficient file entirely.\n"
                   if wmax <= 0.0 else
                   "       The weights are real but sit below the threshold: the label\n"
                   "       mode or ladder rung does not match this state.\n"))
        self.logbuffer.write(f"\tTraining pool: {len(y_train_bool)} CSFs "
                             f"({n_pos_all} important, {n_neg_all} not; "
                             f"{100*n_pos_all/max(len(y_train_bool),1):.2f}% important)\n")

        _bs = int((self.fit_params or {}).get("batch_size", 0) or 0)
        _ep = int((self.fit_params or {}).get("epochs", 0) or 0)
        if _bs > 0:
            self.logbuffer.write(
                f"\tBatch {_bs}: {len(y_train_bool)} samples -> "
                f"{int(np.ceil(len(y_train_bool)/_bs))} steps/epoch "
                f"(max {_ep} epochs, patience "
                f"{getattr(self, 'early_patience', '?')})\n")

        rng = np.random.RandomState(seed) if seed is not None else np.random

        if (pos_target_frac is not None and 0.0 < pos_target_frac < 1.0
                and n_pos_all > 0 and n_neg_all > 0):
            n_neg_target = int(n_pos_all * (1.0 - pos_target_frac) / pos_target_frac)
            n_neg_target = max(n_neg_target, n_pos_all)
            n_neg_target = min(n_neg_target, n_neg_all)
            if n_neg_target < n_neg_all:
                neg_inds = np.where(~y_train_bool)[0]
                keep_neg = rng.choice(neg_inds, size=n_neg_target, replace=False)
                keep = np.sort(np.concatenate([np.where(y_train_bool)[0], keep_neg]))
                X_train = X_train[keep]
                w_train = w_train[keep]
                y_train_bool = y_train_bool[keep]
                self.logbuffer.write(f"\tBalanced subsample: training on {len(keep)} CSFs "
                                     f"({100*y_train_bool.mean():.1f}% important)\n")

        X_train = self.adjust_features_to_nn(X_train)

        is_regress = (self.model.output_shape[-1] == 1)
        if is_regress and mode == "quantile":
            raise ValueError(
                "label_mode='quantile' is only implemented for the "
                "classification head (2 outputs): the regression head predicts "
                "log10(weight) and is compared against a single cutlog, which a "
                "per-block threshold cannot replace.  Use the classifier, or "
                "keep CUTLOG labels.")
        if is_regress:
            qty = "log10(weight)"
            self.logbuffer.write(f"\tTask: REGRESSION on {qty}  "
                                 f"(selection: predicted {qty} >= {cutlog})\n")
        else:
            self.logbuffer.write("\tTask: CLASSIFICATION important vs not\n")

        if is_regress:

            y_train = np.log10(np.maximum(w_train, 1e-25)).astype(np.float32)
            y_train = y_train.reshape(-1, 1)

            imp = y_train_bool.astype(np.float32)
            imp_w = float(getattr(self, 'imp_weight', 10.0))
            sample_weight = 1.0 + imp_w * imp
            self.logbuffer.write(f"\tSample weights: 1 + {imp_w:g} x important  "
                                 f"(tail-focused regression)\n")
        else:
            y_train = self.adjust_answers_to_nn(y_train_bool)
            sample_weight = None

        iperm = rng.permutation(X_train.shape[0])
        X_train = X_train[iperm]
        y_train = y_train[iperm]
        if sample_weight is not None:
            sample_weight = sample_weight[iperm]

        y_train_bool = y_train_bool[iperm]

        fit_kwargs = dict(self.fit_params) if self.fit_params else {}

        if sample_weight is not None:
            fit_kwargs['sample_weight'] = sample_weight
        elif class_weight == "auto" and pos_target_frac is None and n_pos_all > 0:

            cw = {0: 1.0, 1: float(n_neg_all) / n_pos_all}
            self.logbuffer.write(f"\tClass weights: {cw} (full-pool training)\n")
            fit_kwargs['class_weight'] = cw

        time_nntrain_start = time.perf_counter()
        hist = self.model.fit(X_train, y_train, **fit_kwargs)
        time_nntrain_finish = time.perf_counter()
        duration_nntrain = time_nntrain_finish - time_nntrain_start
        rep_xtrain_size = X_train.shape[0]
        rep_ytrain_sum = int(y_train_bool.sum())

        gpus = tf.config.list_physical_devices('GPU')
        train_device = "GPU" if len(gpus) > 0 else "CPU"

        mon = getattr(self, 'es_monitor', None) or ("val_loss" if is_regress else "val_auc")
        hist_mon = list(hist.history.get(mon, []))
        n_run = len(hist.history.get("loss", []))
        if hist_mon:
            maximize = mon.endswith(("auc", "accuracy", "recall1"))
            best_ep = int(np.argmax(hist_mon) if maximize else np.argmin(hist_mon)) + 1
        else:
            best_ep = 0

        self.logbuffer.write(f"NN trained on: {rep_xtrain_size}\n")
        self.logbuffer.write(f"\tof which important: {rep_ytrain_sum};\n")
        self.logbuffer.write(f"\tepochs run: {n_run}  (best {mon} at epoch {best_ep}; "
                             f"patience {getattr(self, 'early_patience', '?')})\n")
        self.logbuffer.write(f"\ttraining time: {duration_nntrain:.2f} sec"
                             f"  ({duration_nntrain/max(n_run,1):.2f} s/epoch)\n")
        self.logbuffer.write(f"\ton device: {train_device}.\n")
        self.logbuffer.write("NN training history:\n")
        for key in ("val_loss", "val_mae", "val_sel_recall",
                    "val_accuracy", "val_auc", "val_recall1"):
            if key in hist.history:
                vals = hist.history[key]
                self.logbuffer.write("\t" + key + ": "
                                     + ", ".join(f"{v:.4f}" for v in vals) + "\n")
        if "val_auc" in hist.history:
            self.best_val_auc = float(max(hist.history['val_auc']))
            self.logbuffer.write(f"\tbest val_auc: {self.best_val_auc:.4f}\n")
            if self.best_val_auc < 0.55:
                self.logbuffer.write(
                    "\t*** WARNING: model barely beat random (val_auc < 0.55) — it did\n"
                    "\t*** not learn.  Usually the feature file (rcsf_aug_v4.npy) is\n"
                    "\t*** corrupt/all-zeros from a crashed augment run, or the label\n"
                    "\t*** cutoff is too loose.  Do NOT run GRASP on this selection.\n")
        else:
            self.best_val_auc = None
        if "val_sel_recall" in hist.history:
            self.logbuffer.write(f"\tbest val_sel_recall: {max(hist.history['val_sel_recall']):.4f}\n")
        if "val_recall1" in hist.history:
            self.logbuffer.write(f"\tfinal val_recall1: {hist.history['val_recall1'][-1]:.4f}\n")

        return None

    def nn_apply_to_pool(self, max_at_once_inp=None):
        max_at_once = max_at_once_inp or self.basis_size

        score_idx = np.where(self.mark_apply)[0]
        n_score = int(score_idx.shape[0])
        if n_score == 0:
            raise ValueError("nothing to apply the NN to: mark_apply is empty")

        gather = n_score <= 0.9 * self.basis_size
        n_chunks = int(np.ceil((n_score if gather else self.basis_size)
                               / max_at_once))

        duration_nnapply = 0
        num_nnapply = 0
        t_apply_start = time.perf_counter()

        refresh_every = max(1, n_chunks // 100)
        last_msg_len = 0
        y_parts = []
        for ichunk, lo in enumerate(range(0, max_at_once * n_chunks, max_at_once)):
            hi = min(lo + max_at_once,
                     n_score if gather else self.basis_size)
            if hi <= lo:
                break
            if gather:
                block = self.basis_params[score_idx[lo:hi], :]
                keep = None
            else:
                block = self.basis_params[lo:hi, :]
                keep = self.mark_apply[lo:hi]
            X_apply = self.adjust_features_to_nn(block)
            time_nnapply_start = time.perf_counter()
            if getattr(self, "apply_use_predict", False):

                y_new = self.model.predict_on_batch(X_apply)
            else:
                y_new = self.model(X_apply).numpy()
            duration_nnapply += time.perf_counter() - time_nnapply_start
            if keep is not None:
                y_new = y_new[keep]
            y_parts.append(y_new)
            num_nnapply += X_apply.shape[0]
            done = ichunk + 1
            if done == n_chunks or done % refresh_every == 0:
                frac = min(done / max(n_chunks, 1), 1.0)
                t_elapsed = time.perf_counter() - t_apply_start
                t_eta = t_elapsed * (n_chunks - done) / max(done, 1)
                width = 24
                filled = int(width * frac)
                bar = "#" * filled + "-" * (width - filled)
                msg = (f"\r    [apply] {100.0*frac:5.1f}% [{bar}] "
                       f"chunk {done}/{n_chunks} | {t_elapsed:.0f}s | "
                       f"ETA {t_eta:.0f}s")

                pad = " " * max(0, last_msg_len - len(msg))
                last_msg_len = len(msg)
                if done == n_chunks:
                    print(msg + pad, flush=True)
                else:
                    print(msg + pad, end="", flush=True)

        y_apply = np.vstack(y_parts) if len(y_parts) > 1 else y_parts[0]
        if y_apply.shape[0] != n_score:
            raise ValueError(
                f"NN apply produced {y_apply.shape[0]} rows for {n_score} "
                f"CSFs marked for application -- the contiguous-run walk lost "
                f"alignment.")
        predicted_impt = self.nn_prediction_to_importance(y_apply)
        predicted_impt_inds = np.where(self.mark_apply)[0][predicted_impt]
        predicted_notimpt_inds = np.where(self.mark_apply)[0][~predicted_impt]
        rep_predimpt_sum = predicted_impt.sum()

        is_regress = (y_apply.shape[1] == 1)
        if is_regress:
            thr = float(getattr(self, 'pred_threshold', -8.6))
            self.logbuffer.write(f"\tSelection: predicted log10(weight) >= {thr} "
                                 f"(= {rep_predimpt_sum} states)\n")
        else:
            top_frac = getattr(self, 'pred_top_fraction', None)
            if top_frac is not None:
                self.logbuffer.write(
                    f"\tSelection: top {100.0*top_frac:.1f}% of the pool by "
                    f"P(important) (= {rep_predimpt_sum} states)\n")
            else:
                self.logbuffer.write(
                    f"\tSelection: P(important) >= "
                    f"{getattr(self, 'pred_threshold', 0.5)} "
                    f"(= {rep_predimpt_sum} states)\n")

        self.logbuffer.write(f"NN applied to: {num_nnapply};\n")
        if max_at_once_inp:
            self.logbuffer.write(f"\tlimited to {max_at_once} states at once;\n")
        self.logbuffer.write(f"\tpredicted to be important: {rep_predimpt_sum};\n")
        self.logbuffer.write(f"\tapplication time: {duration_nnapply:.2f} sec.\n")

        return predicted_impt_inds, predicted_notimpt_inds

    def prepare_next_atcomp_nn(self, cutlog, balancing_ratio, appl_max_at_once=None,
                               pos_target_frac=None, seed=None, class_weight="auto"):

        self.logbuffer.write("\n**************************\n")
        self.logbuffer.write("RARE: preparing the next atomic computation...\n")
        t_start_all = time.perf_counter()

        if getattr(self, 'label_mode', '') == "top" \
                and getattr(self, 'label_base_thr', None) is not None:
            self.label_round = int(getattr(self, 'label_round', 0)) + 1

        t0 = time.perf_counter()
        self.read_atcomp_output()
        t_read = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.nn_train_on_cutlog(cutlog, pos_target_frac=pos_target_frac, seed=seed,
                                class_weight=class_weight)
        t_train = time.perf_counter() - t0

        t0 = time.perf_counter()
        predicted_impt_inds, predicted_notimpt_inds = self.nn_apply_to_pool(appl_max_at_once)
        t_apply = time.perf_counter() - t0

        imp = self.wgts

        cutoff = self.importance_thresholds(cutlog, over="train", exclude=True)
        n_before = int(self.onoff.sum())
        self.onoff[self.onoff & (imp < cutoff)] = False
        n_after = int(self.onoff.sum())
        if getattr(self, 'label_mode', '') == "top":
            # The first rung keeps exactly the top LABEL_FIRST_FRAC of each
            # block, so dropping the rest is the intended truncation.
            if n_before > 0 and n_after == 0:
                self.logbuffer.write(
                    "WARNING: the ladder exclusion removed every computed CSF; "
                    "the saved rung does not match this state.\n")
        elif n_before > 0 and n_after < 0.25 * n_before:
            self.logbuffer.write(
                f"WARNING: cutoff exclusion removed {n_before - n_after} of "
                f"{n_before} onoff CSFs (>75%). If unexpected, CUTLOG is too "
                f"tight for this iteration of the loosening schedule.\n")
        self.mark_train[:] = False

        if not hasattr(self, 'mark_bal') or self.mark_bal.shape[0] != self.basis_size:
            self.mark_bal = np.zeros(self.basis_size, dtype=bool)
        self.mark_bal[:] = False

        n_impt = predicted_impt_inds.shape[0]
        n_tot = n_impt + predicted_notimpt_inds.shape[0]
        if n_impt == 0:
            n_fb = max(1, int(0.01 * n_tot))
            self.logbuffer.write(f"WARNING: NN predicted 0 important states. "
                                 f"Falling back to {n_fb} random states to keep the workflow alive.\n")
            predicted_impt_inds = np.random.choice(predicted_notimpt_inds, n_fb, replace=False)
            self.mark_bal[predicted_impt_inds] = True
        elif n_impt > 0.25 * n_tot:
            self.logbuffer.write(f"WARNING: NN predicted {n_impt}/{n_tot} "
                                 f"({100*n_impt/n_tot:.0f}%) states important. "
                                 f"Model may be under-confident — consider raising PRED_THRESHOLD.\n")

        self.mark_train[predicted_impt_inds] = True
        self.mark_apply[:] = ~self.onoff
        self.mark_apply[predicted_impt_inds] = False

        if balancing_ratio:
            num_bal_req = int(balancing_ratio * predicted_impt_inds.shape[0])

            bal_pool = np.setdiff1d(predicted_notimpt_inds, predicted_impt_inds)
            num_bal_max = bal_pool.shape[0]
            if num_bal_req > num_bal_max:
                self.logbuffer.write(f"WARNING: balancing requested {num_bal_req} random states "
                                     f"but only {num_bal_max} available — capping.\n")
                num_bal_req = num_bal_max
            if num_bal_req > 0:
                bal_inds = np.random.choice(bal_pool, num_bal_req, replace=False)
                self.mark_train[bal_inds] = True
                self.mark_apply[bal_inds] = False
                self.mark_bal[bal_inds] = True

            self.logbuffer.write(f"Chosen balancing ratio: {balancing_ratio}\n")
            self.logbuffer.write("\t[defined as (num. of extra random states)/(num. of NN-selected states)]\n")

        self.onoff[self.mark_train] = True

        self.write_atcomp_input()

        t_write = getattr(self, 't_write', 0.0)
        t_other = time.perf_counter() - t_start_all - t_read - t_train - t_apply - t_write
        self.logbuffer.write("\t---- timing breakdown ----\n")
        for name, val in (("read  csfwgt ", t_read), ("train NN     ", t_train),
                          ("apply NN     ", t_apply), ("write rcsf.inp", t_write),
                          ("other        ", max(t_other, 0.0))):
            self.logbuffer.write(f"\t  {name}: {val:8.1f} s\n")
        self.logbuffer.write(f"\t  TOTAL        : {time.perf_counter() - t_start_all:8.1f} s\n")

        self.logbuffer.write(f"Marked for NN training in next iteration: {self.mark_train.sum()}\n")
        self.logbuffer.write(f"Marked for NN application in next iteration: {self.mark_apply.sum()}\n")
        self.logbuffer.write(f"Prepared in total {self.onoff.sum()} non-primary states.\n")
        self.logbuffer.write("Ready for the atomic computation.\n")

        return None

    def final_trim_wf(self, cutlog, by_block=None, dry_run=False):
        """Trim the computed set to |c|^2 above a threshold.

        cutlog:   global log10(|c|^2) threshold.
        by_block: optional {block_no: cutlog} overrides; unlisted blocks use
                  the global value.
        dry_run:  report the per-block effect, leave self.onoff untouched.
        """
        by_block = {int(k): float(v) for k, v in (by_block or {}).items()}
        for k in by_block:
            if not 1 <= k <= self.n_blocks:
                raise ValueError(f"block {k} does not exist (1..{self.n_blocks})")

        self.logbuffer.write("\n**************************\n")
        self.logbuffer.write("RARE: final wave-function trimming...\n")
        if by_block:
            self.logbuffer.write(
                "Cutlog per block: "
                + ", ".join(f"b{k}:{by_block.get(k, cutlog):g}"
                            for k in range(1, self.n_blocks + 1)) + "\n")
        else:
            self.logbuffer.write(f"Chosen cutlog: {cutlog}\n")

        self.read_atcomp_output()

        cutoff = self.importance_thresholds(cutlog, over="onoff")
        for k, c in by_block.items():
            cutoff[self.pool_blk == k] = 10.0 ** c

        for k in range(1, self.n_blocks + 1):
            on = self.onoff & (self.pool_blk == k)
            n_k = int(on.sum())
            rm = int((on & (self.wgts < cutoff)).sum())
            vals = cutoff[self.pool_blk == k]
            cval = float(vals[0]) if vals.size else float("nan")
            self.logbuffer.write(
                f"\tblock {k} ({self.block_jp[k - 1]}): cutlog "
                f"{np.log10(max(cval, 1e-300)):6.2f}   "
                f"{n_k:,} -> {n_k - rm:,}  (removed {rm:,})\n")

        if dry_run:
            self.logbuffer.write("DRY RUN: state not changed, rcsf.inp not written.\n")
            return None

        self.onoff[self.onoff & (self.wgts < cutoff)] = False

        self.write_atcomp_input()

        self.logbuffer.write(f"Obtained in total {self.onoff.sum()} non-primary states.\n")
        self.logbuffer.write("Computation finished.\n")
        self.logbuffer.write("\n**************************\n")

        return None

    def launch_atcomp(self):
        self.logbuffer.write(f"Running atomic computation...")

        time_atcomp_start = time.perf_counter()
        os.system(f'sh {self.filenames["grasp_script"]}')
        time_atcomp_finish = time.perf_counter()
        duration_atcomp = time_atcomp_finish - time_atcomp_start

        levels = self.read_eigenenergies(self.filenames["rmcdhf_sum"])
        self.level_energies = levels
        target = int(getattr(self, "target_block", 1)) - 1
        if not levels:
            raise ValueError(
                f"no level found in the 'Eigenenergies:' section of "
                f"{self.filenames['rmcdhf_sum']} -- did GRASP finish?")
        if target >= len(levels):
            raise ValueError(
                f"target_block={target + 1} but rmcdhf.sum reports "
                f"{len(levels)} level(s).  Blocks present: "
                f"{[f'{j}{p}' for j, p, _ in levels]}")

        energy = abs(levels[target][2])

        self.logbuffer.write(f"Atomic computation finished.")
        if len(levels) > 1:
            self.logbuffer.write(f"\t{len(levels)} levels computed (multi-J run):\n")
            for k, (jl, par, ev) in enumerate(levels, start=1):
                mark = "  <- target" if k - 1 == target else ""
                self.logbuffer.write(f"\t  block {k}  J={jl}{par}   E = {ev:.6f} eV{mark}\n")
        self.logbuffer.write(f"\tenergy: {energy}\n")
        self.logbuffer.write(f"\tcomputation time: {duration_atcomp:.2f} sec\n")

        return energy

    @staticmethod
    def read_eigenenergies(sum_file):
        """All rows of the 'Eigenenergies:' table -> [(J label, parity, eV), ...].

        Rows look like
            1       0 +    -9.218391870468D+03  -2.023203157597D+09  -2.508452196525D+05
        (level, J, parity, Hartree, Kaysers, eV).  For a single-block list this
        returns exactly one entry, i.e. the value the old parser picked.
        """
        out = []
        with open(sum_file, 'r', encoding="utf-8", errors="replace") as f:
            while True:
                ln = f.readline()
                if not ln:
                    return out
                if ln.startswith('Eigenenergies:'):
                    break
            f.readline()
            f.readline()
            f.readline()
            for ln in f:
                parts = ln.split()
                if len(parts) < 6 or not parts[0].isdigit():
                    break
                try:
                    ev = float(parts[-1].replace('D', 'E'))
                except ValueError:
                    break
                out.append((parts[1], parts[2], ev))
        return out
