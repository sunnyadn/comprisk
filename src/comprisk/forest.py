"""Public CompetingRiskForest class."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Literal

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from comprisk._binning import apply_bins, fit_bin_edges, value_edges
from comprisk._estimators import _finish_cif
from comprisk._gpu_detect import detect_cuda
from comprisk._hist_tree import predict_tree_hist, predict_tree_hist_chf
from comprisk._importance import (
    _OOB_REQUIREMENT,
    _compute_importance_impl,
    _mean_integrated_risk,
)
from comprisk._shap import shap_values as _shap_values_impl
from comprisk._sklearn_compat import (
    Surv,
    is_structured_survival_y,
    resolve_time_event,
    unpack_structured_y,
)
from comprisk._time_grid import coarsen_time_grid, fit_time_grid
from comprisk._tree import build_tree, predict_tree, predict_tree_chf
from comprisk._validation import (
    as_array,
    cause_code,
    check_cause_weights,
    check_inputs,
    check_time_event,
    prediction_indices,
    record_feature_names,
    validate_forest_X,
)
from comprisk.metrics import concordance_index_cr

DEFAULT_SPLIT_NTIME = 10


@functools.lru_cache(maxsize=1)
def _detect_cuda_cached() -> tuple[bool, str]:
    """One-shot CUDA probe; cached for the lifetime of the process."""
    return detect_cuda()


_RISK_KINDS = ("integrated_cif", "integrated_chf", "cif_last")


class CompetingRiskForest(BaseEstimator):
    """Competing risks random forest.

    Both training and prediction require finite features. Trees have no
    fitted direction for missing values. Query times must not contain NaN.

    Both modes store compact per-cause event / at-risk counts at leaves
    and materialize CIF (Aalen-Johansen) / CHF (Nelson-Aalen) tables
    lazily on first predict. ``mode="default"`` uses histogram split
    search with uint8-binned features; ``mode="reference"`` uses
    pure-NumPy exact splitting with raw (unbinned) thresholds.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    max_depth : int or None, default=15
        Maximum tree depth (``None``: no limit, as in randomForestSRC). Depth
        can change held-out discrimination noticeably, in either direction
        depending on the data: on two clinical cohorts, removing the limit
        raised the C-index on one and lowered it on the other (see the
        benchmarks page, "Tree depth"). Worth tuning per cohort on the
        training data, for example by cross-validation or :meth:`oob_score`.
    min_samples_split : int, default=6
        Minimum samples required to attempt a split at an internal node.
    min_samples_leaf : int, default=3
        Minimum samples in each child node after a split.
    max_features : {"sqrt", "log2", None}, int, or float, default="sqrt"
        Number of features considered at each split. "sqrt" and "log2"
        are rounded up; a float is interpreted as a fraction of
        ``n_features``; None uses all features.
    samptype : {"swor", "swr"}, default="swor"
        Per-tree sampling scheme. ``"swor"`` draws ``sampsize`` rows
        *without* replacement (subsampling); ``"swr"`` draws ``sampsize``
        rows *with* replacement (classic bootstrap). The default matches
        randomForestSRC's default (``samptype="swor"``).
    sampsize : int, float in (0, 1], callable, or None, default=None
        Per-tree sample size. ``None`` resolves to the type default:
        ``round(0.632 * n)`` for ``"swor"`` (the randomForestSRC default
        ``sampsize = x * .632``) and ``n`` for ``"swr"`` (classic full
        bootstrap). A ``float`` in ``(0, 1]`` is a fraction of ``n``; an
        ``int`` is an absolute count; a ``callable(n) -> int`` mirrors
        rfsrc's functional form. For ``"swor"`` the size is capped at
        ``n``; a full-``n`` ``"swor"`` draw uses every row once in
        original order (deterministic, no RNG consumed) and so produces
        empty OOB sets — the configuration for bit-identical trees vs
        rfSRC (``samp=matrix(1L, ...)``).

        Out-of-bag rows are those not drawn for a tree; OOB-dependent
        methods (:meth:`predict_oob_risk`, :meth:`oob_score`, OOB
        :meth:`compute_importance`) require an OOB set, i.e. ``"swr"`` or
        ``"swor"`` with ``sampsize < n``.
    random_state : int or None, default=None
        Seed for per-tree sampling and mtry draws. If None, results are
        nondeterministic.
    mode : {"default", "reference"}, default="default"
        ``"default"`` uses the numba-jitted histogram split kernel with
        uint8-binned features (recommended for production fits).
        ``"reference"`` uses a pure-NumPy exact split search over raw
        feature values (slower).
    n_bins : int, default=256
        Number of histogram bins per feature; ignored in reference mode and
        under ``equivalence="rfsrc"``, which keeps every distinct value.
        Must be in [2, 256].
    time_grid : int, default=200
        Max points on the shared event-time grid for compact leaf storage;
        ignored in reference mode.
    n_jobs : int or None, default=-1
        Number of threads for parallel tree building. ``-1`` uses all
        available CPUs (as reported by joblib), ``1`` runs serially.
        ``None`` is accepted and treated as ``1`` (joblib convention).
        Output is bit-identical across ``n_jobs`` values for a fixed
        ``random_state``.

        Speedup applies only to ``mode="default"``, whose split kernel
        is numba-jitted and releases the GIL. ``mode="reference"`` is
        pure-Python recursion and GIL-bound; ``n_jobs > 1`` will not
        parallelize it.

        Joblib dispatch has sub-millisecond overhead per tree. For
        ``n_estimators`` under ~20 on small datasets, ``n_jobs=1`` may
        be faster than ``n_jobs=-1``.
    splitrule : {"logrankCR", "logrank"}, default="logrankCR"
        Split criterion. ``"logrankCR"`` is the composite competing-risks
        log-rank (pooled across causes with Lau-inclusive at-risk);
        randomForestSRC's ``logrankCR``. ``"logrank"`` is the
        cause-specific log-rank (standard at-risk — competing-cause
        events remove the subject from the target-cause risk set);
        randomForestSRC's ``logrank``. Without ``cause_weights`` and
        outside ``equivalence="rfsrc"``, every mode and device compares the
        candidates on the exact statistic of the counts: when two
        candidates tie exactly, the one tried first wins, and a node whose
        best statistic is exactly zero is a leaf. Under
        ``equivalence="rfsrc"`` the forest follows randomForestSRC's own
        rules instead (docs/equivalence-vs-rfsrc.md).
    cause : int or None, default=None
        1-based cause of interest, of any integer type. ``predict_risk``,
        ``score``, ``oob_score`` and the importances use it when they are
        not given one. ``splitrule="logrank"`` splits on it, exactly as with
        the one-hot ``cause_weights``. ``splitrule="logrankCR"`` splits do
        not use it, and ``cause_weights`` replaces it for splitting.
        ``None`` means cause 1. Under ``equivalence="rfsrc"`` it acts like
        randomForestSRC's ``cause``: ``None`` weights every cause by 1 when
        splitting, and a cause given here splits on that cause alone under
        both split rules.
    cause_weights : array-like of float or None, default=None
        Finite, non-negative per-cause weight vector of length
        ``n_causes``, with at least one positive weight. It weights the
        causes in the composite out-of-bag importance under either split
        rule. For ``splitrule="logrank"`` in ``mode="reference"`` it also
        weights the split statistic ``(Σ_k w_k num_k)² / (Σ_k w_k² var_k)``
        and ``cause`` is ignored; each weight is used at its exact binary
        value, so exactly proportional weights select the same splits. A
        decimal weight is its nearest float: ``[0.3, 0.1]`` is not exactly
        3:1; for an exact ratio pass whole numbers such as ``[3, 1]``. Under
        ``equivalence="rfsrc"`` it is randomForestSRC's ``cause`` vector for
        both split rules and enters its floating-point statistic. Outside
        that preset, ``splitrule="logrankCR"`` splits do not use it, and
        ``splitrule="logrank"`` with it in ``mode="default"`` raises
        ``NotImplementedError``.
    nsplit : int or None, default=None
        Number of random split-point draws per feature at each node.
        ``nsplit=0`` evaluates every candidate threshold exhaustively;
        ``nsplit>0`` samples that many distinct candidate split points
        without replacement from the observed unique values at the current
        node (excluding the maximum, which would leave an empty right
        child) — matches rfSRC's split-candidate sampling semantics.
        ``None`` resolves to ``10`` in ``mode="default"`` (rfSRC default)
        and ``0`` in ``mode="reference"`` (preserves exactness for CI
        ground truth).
    split_ntime : int or None, default=10
        Coarse time bins for split-search log-rank evaluation in
        ``mode="default"``. Leaves keep full ``time_grid_`` stats for
        CIF/CHF output. ``None`` disables coarsening (full time grid for
        splits). Ignored in ``mode="reference"``. For very small cohorts
        (n≲500) prefer ``50`` or ``None``: undersampling dominates
        coarsening loss when there are few unique event times.
    equivalence : {None, "rfsrc"}, default=None
        Preset for cross-library predictive alignment. ``"rfsrc"`` sets
        ``rng_mode="rfsrc_aligned"``, disables split-scoring time-grid
        coarsening (``split_ntime=None``), and removes the ``time_grid``
        cap so all unique event times are used — matching rfSRC's default
        behaviour.
        Requires an explicit ``random_state``. Conflicts with explicit
        ``rng_mode`` / ``split_ntime`` raise at fit time.

        To achieve **bit-identical trees** vs rfSRC under a full-data fit,
        use these parameter mappings::

            rfSRC parameter       comprisk parameter
            -----------------     --------------------------------
            nodesize=K         -> min_samples_split=2*K, min_samples_leaf=1
            samp=matrix(1L,...) -> samptype="swor", sampsize=1.0
            ntime=0            -> handled internally (all event times used)
            (no max-depth)     -> max_depth=None

        randomForestSRC splits a node of at least ``2*K`` rows and puts no
        floor on the daughters; ``min_samples_split=2*K`` and
        ``min_samples_leaf=1`` reproduce this. A daughter can therefore hold
        fewer than ``K`` rows. randomForestSRC does not bin features, so the
        preset ignores ``n_bins`` and keeps every distinct value.

        Under subsampling, pass ``forest.inbag_`` to randomForestSRC as
        ``bootstrap="by.user", samp=forest.inbag_``: comprisk draws its
        samples with NumPy, not randomForestSRC's own sampling stream.
        ``validation/alignment/rfsrc_nodes.py`` checks the trees node by
        node, with and without subsampling ``"swor"``; ``"swr"`` has not
        been compared this way.
    rfsrc_rng_version : {"3.10.0", "3.2.3"}, default="3.10.0"
        Which randomForestSRC seed protocol ``equivalence="rfsrc"`` (and
        ``rng_mode="rfsrc_aligned"``) follows when it turns
        ``random_state`` into one seed per tree. ``"3.10.0"`` is
        randomForestSRC's default since 3.10.0; ``"3.2.3"`` matches its
        earlier releases and ``rfsrc.RNGversion("3.2.3")``. Ignored
        otherwise. Forests pickled before this option existed refit with
        ``"3.2.3"``, the protocol they were grown with.
    device : {"auto", "cpu", "cuda"}, default="auto"
        Compute backend for the flat-tree path. ``"auto"`` resolves
        to ``"cpu"`` — the cuda backend is shipped as a preview and is
        faster only at low feature count (p ≲ 20); at typical clinical
        workloads (p ≈ 58) it is ~1.15x slower than cpu on the same machine
        because host orchestration dominates the single-tree wall. Pass
        ``device="cuda"`` explicitly to opt into the GPU path; the full
        GPU rewrite is scheduled for v1.1. ``"cuda"`` requires the optional
        ``comprisk[gpu]`` install and is incompatible with
        ``equivalence="rfsrc"`` / ``rng_mode="rfsrc_aligned"``.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 3))
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import CompetingRiskForest
    >>> forest = CompetingRiskForest(n_estimators=20, random_state=0).fit(X, time, event)
    >>> cif = forest.predict_cif(X[:5])  # cumulative incidence per cause on the time grid
    >>> cif.shape[:2]
    (5, 2)
    >>> risk = forest.predict(X[:5])  # cause-1 risk score, higher means earlier event
    >>> risk.shape
    (5,)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 15,
        min_samples_split: int = 6,
        min_samples_leaf: int = 3,
        max_features: str | int | float | None = "sqrt",
        samptype: Literal["swor", "swr"] = "swor",
        sampsize: int | float | Callable[[int], int] | None = None,
        random_state: int | None = None,
        mode: str = "default",
        n_bins: int = 256,
        time_grid: int = 200,
        n_jobs: int = -1,
        splitrule: str = "logrankCR",
        cause: int | None = None,
        cause_weights: np.ndarray | None = None,
        nsplit: int | None = None,
        split_ntime: int | None = DEFAULT_SPLIT_NTIME,
        rng_mode: str = "numpy",
        equivalence: str | None = None,
        rfsrc_rng_version: str = "3.10.0",
        device: Literal["auto", "cpu", "cuda"] = "auto",
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.samptype = samptype
        self.sampsize = sampsize
        self.random_state = random_state
        self.mode = mode
        self.n_bins = n_bins
        self.time_grid = time_grid
        self.n_jobs = n_jobs
        self.splitrule = splitrule
        self.cause = cause
        self.cause_weights = cause_weights
        self.nsplit = nsplit
        self.split_ntime = split_ntime
        self.rng_mode = rng_mode
        self.equivalence = equivalence
        self.rfsrc_rng_version = rfsrc_rng_version
        self.device = device

    # Raise when a release changes the predictions of saved forests. Importance
    # cached by an earlier release no longer matches them and is dropped on load.
    _PICKLE_VERSION = 1

    def __getstate__(self):
        """Mark the pickle with the version of its predictions."""
        return {**super().__getstate__(), "_pickle_version": self._PICKLE_VERSION}

    def __setstate__(self, state):
        """Drop importance cached by a release that predicted differently."""
        state = dict(state)
        if state.pop("_pickle_version", None) != self._PICKLE_VERSION:
            state.pop("_feature_importances_cache", None)
        state.setdefault("rfsrc_rng_version", "3.2.3")
        super().__setstate__(state)

    def fit(self, X, time=None, event=None, *, y=None):
        """Grow the forest on competing-risks training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Covariates. A pandas DataFrame records its column names in
            ``feature_names_in_``.
        time : array-like of shape (n_samples,), or structured array
            Observed follow-up times. For scikit-learn style calls, pass a
            structured array with ``time`` and ``event`` fields here and
            leave ``event`` as ``None``.
        event : array-like of shape (n_samples,), optional
            Event codes: ``0`` is censoring, ``1..K`` are the competing causes.
        y : structured array, optional
            The same structured array passed by keyword, ``fit(X, y=...)``.

        Returns
        -------
        self : CompetingRiskForest
            The fitted forest.

        Examples
        --------
        The scikit-learn form takes one structured ``y``:

        >>> import numpy as np
        >>> from comprisk import CompetingRiskForest, Surv
        >>> rng = np.random.default_rng(0)
        >>> X = rng.normal(size=(200, 3))
        >>> y = Surv.from_arrays(event=rng.integers(0, 3, 200), time=rng.exponential(1.0, 200))
        >>> forest = CompetingRiskForest(n_estimators=10, random_state=0).fit(X, y)
        >>> forest.predict(X[:2]).shape
        (2,)
        """
        time, event = resolve_time_event(time, event, y)
        if self.mode not in ("default", "reference"):
            raise ValueError(f"mode must be 'default' or 'reference'; got {self.mode!r}")
        if self.splitrule not in ("logrankCR", "logrank"):
            raise ValueError(f"splitrule must be 'logrankCR' or 'logrank'; got {self.splitrule!r}")
        if self.samptype not in ("swor", "swr"):
            raise ValueError(f"samptype must be 'swor' or 'swr'; got {self.samptype!r}")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"device must be one of 'auto'/'cpu'/'cuda'; got {self.device!r}")
        # Resolve `equivalence` preset into the per-fit effective rng_mode /
        # split_ntime / time_grid_max. Validates against explicit conflicting
        # values; the public attributes stay untouched so a second .fit() with
        # the same constructor args is reproducible.
        (
            self._rng_mode_eff_,
            self._split_ntime_eff_,
            self._time_grid_max_eff_,
        ) = self._resolve_equivalence()
        if self.mode == "reference" and self._rng_mode_eff_ == "rfsrc_aligned":
            raise ValueError(
                "mode='reference' cannot be combined with equivalence='rfsrc' or "
                "rng_mode='rfsrc_aligned'; use mode='default', where they already "
                "try every distinct value"
            )
        if self.nsplit is None:
            self._resolved_nsplit_ = 10 if self.mode == "default" else 0
        else:
            if self.nsplit < 0:
                raise ValueError(f"nsplit must be >= 0; got {self.nsplit}")
            self._resolved_nsplit_ = int(self.nsplit)
        # Record column names before check_inputs' np.asarray discards them.
        record_feature_names(self, X)
        self.__dict__.pop("_feature_importances_cache", None)  # belongs to the previous fit
        X, time, event, n_causes = check_inputs(X, time, event)
        cause_code(self._default_cause(), n_causes)
        self.n_causes_ = n_causes
        self.n_features_in_ = X.shape[1]
        self._resolved_sampsize_ = self._resolve_sampsize(X.shape[0])
        # OOB rows exist when sampling is not a full-data swor draw.
        self._oob_available_ = self.samptype == "swr" or self._resolved_sampsize_ < X.shape[0]
        max_features = self._resolve_max_features(self.n_features_in_)

        if self.cause_weights is not None:
            cw = check_cause_weights(self.cause_weights, n_causes)
            self._cause_weights_arr = cw.copy()  # the caller may change theirs later
        else:
            self._cause_weights_arr = None

        if self.mode == "reference":
            self._fit_reference(X, time, event, max_features)
        else:
            self._fit_default(X, time, event, max_features)
        if self._oob_available_:
            # Keep the validated training rows, even if the caller reuses X.
            self._X_train_oob_ = X.copy()
            self._y_train_oob_ = Surv.from_arrays(event=event, time=time)
        else:
            self._X_train_oob_ = None
            self._y_train_oob_ = None
        return self

    def _fit_reference(self, X, time, event, max_features):
        self._effective_device_ = "cpu"
        n = X.shape[0]
        self.unique_times_ = np.sort(np.unique(time))

        def build_one(idx, tree_rng):
            return build_tree(
                X[idx],
                time[idx],
                event[idx],
                n_causes=self.n_causes_,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                unique_times=self.unique_times_,
                max_features=max_features,
                rng=tree_rng,
                splitrule=self.splitrule,
                cause=int(self._default_cause()),
                cause_weights=self._cause_weights_arr,
                nsplit=self._resolved_nsplit_,
            )

        self.trees_, self.oob_indices_ = self._build_ensemble(n, build_one)
        return self

    def _fit_default(self, X, time, event, max_features):
        if (
            self.splitrule == "logrank"
            and self._cause_weights_arr is not None
            and self._rng_mode_eff_ != "rfsrc_aligned"
        ):
            raise NotImplementedError(
                "splitrule='logrank' with cause_weights is only available in "
                "mode='reference'; the weighted histogram kernel is not yet implemented."
            )
        if self.n_causes_ > 255:
            raise ValueError(
                f"comprisk supports up to 255 competing causes in histogram mode; "
                f"got n_causes={self.n_causes_}. Please file an issue if you need higher."
            )
        if self.time_grid > 65_535:
            raise ValueError(
                f"time_grid={self.time_grid} exceeds maximum supported time bins "
                "(65,535). Reduce the `time_grid` parameter."
            )
        n = X.shape[0]
        if self.equivalence == "rfsrc":
            self.bin_edges_ = value_edges(X)
        else:
            self.bin_edges_ = fit_bin_edges(X, n_bins=self.n_bins)
        X_binned = apply_bins(X, self.bin_edges_)
        # Under equivalence='rfsrc', _time_grid_max_eff_ is None → no cap on the
        # event-time grid (rfSRC uses all unique event times). A cap here would
        # produce coarser split candidates → different best splits → non-identical
        # trees.  For the normal path, _time_grid_max_eff_ == self.time_grid (an int).
        _tg_max = self._time_grid_max_eff_ if self._time_grid_max_eff_ is not None else 2**31
        self.time_grid_ = fit_time_grid(time, event, max_points=_tg_max)
        self.unique_times_ = self.time_grid_
        n_time_bins_full = len(self.time_grid_)
        # Index of the last grid time <= time. A subject censored before the
        # first grid time (the first event time) gets -1: it is at risk at no
        # grid time, so the tallies below skip it, as Aalen-Johansen does.
        t_idx_full = (np.searchsorted(self.time_grid_, time, side="right") - 1).astype(np.int32)

        if self._split_ntime_eff_ is None or self._split_ntime_eff_ >= n_time_bins_full:
            t_idx_split = t_idx_full
            n_time_bins_split = n_time_bins_full
        else:
            full_to_split = coarsen_time_grid(self.time_grid_, self._split_ntime_eff_)
            t_idx_split = np.where(t_idx_full >= 0, full_to_split[t_idx_full], -1).astype(np.int32)
            n_time_bins_split = int(self._split_ntime_eff_)

        rng_mode = self._rng_mode_eff_

        # rng_mode="numpy" builds flat trees; "rfsrc_aligned" grows its own.
        use_flat_path = rng_mode == "numpy"

        # Validate device against the resolved path BEFORE backend resolution
        # so the error message names the actual conflict (rng_mode/equivalence)
        # rather than later silently falling through to cpu on the legacy path.
        # Symmetric with how _select_backend raises when device='cuda' but cuda
        # is unavailable.
        if self.device == "cuda" and not use_flat_path:
            raise ValueError(
                "device='cuda' requires the flat-tree path "
                "(rng_mode='numpy' / no equivalence='rfsrc'); "
                f"got rng_mode={self._rng_mode_eff_!r}, equivalence={self.equivalence!r}"
            )

        if use_flat_path:
            backend = self._select_backend()
            self._effective_device_ = backend
            if backend == "cuda":
                from comprisk._gpu_kernels import build_flat_tree_gpu as _flat_builder

                # Default n_jobs=-1 silently coerces to 1 (single-GPU is serial).
                # Only warn when the user *explicitly* asked for multi-core CPU
                # parallelism (>1) — that's a real intent mismatch worth surfacing.
                if self.n_jobs not in (None, 1, -1):
                    warnings.warn(
                        "n_jobs ignored on cuda backend (single GPU = serial trees)",
                        stacklevel=2,
                    )
                n_jobs_local = 1
            else:
                from comprisk._flat_tree_builder import build_flat_tree as _flat_builder

                n_jobs_local = self.n_jobs

            splitrule_code = 0 if self.splitrule == "logrankCR" else 1
            # max_features=None means "use all features" in the flat-tree path
            # (numba can't type None). Hoist event-cast outside the closure so
            # the per-tree fancy index doesn't re-allocate the event array.
            _flat_max_features = X_binned.shape[1] if max_features is None else max_features
            _event_i32 = event if event.dtype == np.int32 else event.astype(np.int32, copy=False)

            def build_one_flat(idx, seed):
                # Split kernel uses the coarse grid (n_time_bins_split) for speed;
                # leaf accumulation uses the full grid (n_time_bins_full) so that
                # leaf CIFs align with time_grid_ for prediction.
                return _flat_builder(
                    X_binned[idx],
                    t_idx_split[idx],
                    t_idx_full[idx],
                    _event_i32[idx],
                    bootstrap_indices=np.arange(len(idx), dtype=np.int32),
                    n_bins=self.n_bins,
                    n_causes=self.n_causes_,
                    n_time_bins_split=n_time_bins_split,
                    n_time_bins_full=n_time_bins_full,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    max_depth=-1 if self.max_depth is None else self.max_depth,
                    max_features=_flat_max_features,
                    nsplit=self._resolved_nsplit_,
                    splitrule_code=splitrule_code,
                    cause=int(self._default_cause()),
                    seed=int(seed),
                )

            builder = build_one_flat
        else:
            self._effective_device_ = "cpu"
            n_jobs_local = self.n_jobs
            from comprisk._rfsrc_tree import build_tree_rfsrc

            if self._cause_weights_arr is not None:
                split_weights = self._cause_weights_arr
            elif self.cause is None:
                split_weights = np.ones(self.n_causes_)
            else:
                split_weights = np.eye(self.n_causes_)[int(self.cause) - 1]

            def build_one(idx, seed):
                return build_tree_rfsrc(
                    X_binned[idx],
                    t_idx_split[idx],
                    event[idx],
                    seed=seed,
                    n_causes=self.n_causes_,
                    n_time_bins=n_time_bins_split,
                    time_indices_full=t_idx_full[idx],
                    n_time_bins_full=n_time_bins_full,
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=max_features,
                    nsplit=self._resolved_nsplit_,
                    splitrule=self.splitrule,
                    cause_weights=split_weights,
                )

            builder = build_one

        self.trees_, self.oob_indices_ = self._build_ensemble(
            n, builder, use_flat_path=use_flat_path, n_jobs=n_jobs_local
        )
        return self

    def _build_ensemble(
        self, n, build_one, *, use_flat_path: bool = False, n_jobs: int | None = None
    ):
        if self._rng_mode_eff_ not in ("numpy", "rfsrc_aligned"):
            raise ValueError(
                f"rng_mode must be 'numpy' or 'rfsrc_aligned'; got {self._rng_mode_eff_!r}"
            )
        rng = np.random.RandomState(self.random_state)
        # In rfsrc_aligned mode each tree has a seed derived from random_state
        # alone. In numpy mode the tree seed is drawn in the loop below, between
        # the per-tree sample draws; moving it would change the sampled rows.
        rfsrc_seeds: list[int] | None = None
        if self._rng_mode_eff_ == "rfsrc_aligned":
            if self.random_state is None:
                raise ValueError(
                    "rng_mode='rfsrc_aligned' requires an explicit random_state "
                    "(rfSRC derives per-tree seeds deterministically from the user seed)."
                )
            from comprisk._aligned_rng import derive_per_tree_seeds

            rfsrc_seeds = derive_per_tree_seeds(
                int(self.random_state), self.n_estimators, self.rfsrc_rng_version
            ).tolist()

        prepared = []
        # NumPy draws the samples in both modes, so rng_mode="rfsrc_aligned"
        # changes only the draws inside the trees.
        for i in range(self.n_estimators):
            idx, oob = self._sample_indices(rng, n)
            tree_seed = int(rng.randint(0, 2**31))
            if rfsrc_seeds is not None:
                tree_arg = rfsrc_seeds[i]
            else:
                tree_arg = tree_seed if use_flat_path else np.random.RandomState(tree_seed)
            prepared.append((idx, oob, tree_arg))

        effective_n_jobs = self.n_jobs if n_jobs is None else n_jobs
        trees = Parallel(n_jobs=effective_n_jobs, prefer="threads")(
            delayed(build_one)(idx, tree_rng) for idx, _, tree_rng in prepared
        )
        oob_indices = [oob for _, oob, _ in prepared]
        # Per-tree inbag counts (n, ntree) int32 — feeds rfSRC's
        # bootstrap="by.user", samp=<this matrix> for cross-lib paired fits.
        # Only populated under equivalence="rfsrc" to keep pickle size bounded
        # for users who don't need cross-lib parity.
        if self.equivalence == "rfsrc" and self._oob_available_:
            self.inbag_ = np.column_stack(
                [np.bincount(idx, minlength=n).astype(np.int32) for idx, _, _ in prepared]
            )
        else:
            self.inbag_ = None
        return trees, oob_indices

    def _select_backend(self) -> str:
        """Resolve ``device`` to ``'cpu'`` or ``'cuda'``. ``auto`` → cpu (see class docstring)."""
        if self.device == "cuda":
            available, reason = _detect_cuda_cached()
            if not available:
                raise RuntimeError(f"device='cuda' but {reason}")
            return "cuda"
        return "cpu"

    def _resolve_equivalence(self) -> tuple[str, int | None, int | None]:
        """Resolve the ``equivalence`` preset into effective rng_mode + split_ntime + time_grid_max.

        Returns
        -------
        rng_mode_eff : str
        split_ntime_eff : int or None
        time_grid_max_eff : int or None
            Maximum grid points passed to ``fit_time_grid``. ``None`` means no cap
            (use all unique event times), which rfSRC does by default.
        """
        if self.equivalence is None:
            return self.rng_mode, self.split_ntime, self.time_grid
        if self.equivalence != "rfsrc":
            raise ValueError(f"equivalence must be None or 'rfsrc'; got {self.equivalence!r}")
        if self.rng_mode not in ("numpy", "rfsrc_aligned"):
            raise ValueError(
                f"equivalence='rfsrc' is incompatible with rng_mode={self.rng_mode!r}; "
                "either drop equivalence or set rng_mode='rfsrc_aligned'"
            )
        if self.split_ntime not in (None, DEFAULT_SPLIT_NTIME):
            raise ValueError(
                f"equivalence='rfsrc' requires split_ntime in "
                f"{{None, {DEFAULT_SPLIT_NTIME} (default)}} "
                "so the preset can disable time-grid coarsening; "
                f"got split_ntime={self.split_ntime!r}"
            )
        # None = no cap: rfSRC uses all unique event times; cap to 200 would cause
        # coarser splits → different best-split decisions → non-identical trees.
        return "rfsrc_aligned", None, None

    def _resolve_sampsize(self, n: int) -> int:
        """Resolve ``sampsize`` to a concrete per-tree row count for ``n`` rows.

        ``None`` -> ``round(0.632 * n)`` for ``"swor"`` (rfsrc default
        ``sampsize = x * .632``) or ``n`` for ``"swr"``. A ``float`` in
        ``(0, 1]`` is a fraction of ``n``; an ``int`` is an absolute count;
        a ``callable(n) -> int`` mirrors rfsrc's functional form. The result
        is clamped to ``[1, n]`` for ``"swor"`` (cannot draw more unique rows
        than exist) and to ``>= 1`` for ``"swr"``.
        """
        s = self.sampsize
        if s is None:
            size = n if self.samptype == "swr" else round(0.632 * n)
        elif isinstance(s, bool):  # guard first: bool is an int subclass
            raise ValueError(f"sampsize must be int/float/callable/None; got bool {s!r}")
        elif callable(s):
            size = int(s(n))
        elif isinstance(s, float):
            if not (0.0 < s <= 1.0):
                raise ValueError(f"float sampsize must be in (0, 1]; got {s!r}")
            size = round(s * n)
        elif isinstance(s, (int, np.integer)):
            size = int(s)
        else:
            raise ValueError(f"sampsize must be int/float/callable/None; got {s!r}")
        if size < 1:
            raise ValueError(f"resolved sampsize must be >= 1; got {size} (n={n})")
        if self.samptype == "swor":
            size = min(size, n)
        return size

    def _sample_indices(self, rng: np.random.RandomState, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw in-bag and out-of-bag indices for one tree.

        Returns ``(idx, oob)``. A full-``n`` ``"swor"`` draw uses every row
        once in original order without consuming the RNG (so it stays
        bit-identical to rfSRC's ``samp=matrix(1L, ...)``) and yields an
        empty OOB set.
        """
        size = self._resolved_sampsize_
        if self.samptype == "swr":
            idx = rng.choice(n, size=size, replace=True)
        elif size >= n:  # full-data swor: every row once, deterministic
            return np.arange(n), np.empty(0, dtype=np.int32)
        else:
            idx = rng.choice(n, size=size, replace=False)
        # int32 keeps the per-tree OOB lists (which persist on the estimator
        # and land in every pickle) at half size; index values are unchanged.
        oob = np.setdiff1d(np.arange(n), idx, assume_unique=False).astype(np.int32)
        return idx, oob

    def save(self, path, *, compress: bool = True) -> None:
        """Write the fitted forest to ``path`` in comprisk's pickle-free zip
        format; reload with :func:`comprisk.load` (bit-identical predictions,
        no code execution on load). Default flat-tree path only."""
        from comprisk._serialize import save_estimator

        save_estimator(self, path, compress=compress)

    def predict_cif(self, X, times=None) -> np.ndarray:
        """Predict cause-specific cumulative incidence (Aalen-Johansen), averaged across trees.

        Returns
        -------
        cif : ndarray, shape (n_samples, n_causes, n_times), float64
            Ensemble mean of per-tree leaf Aalen-Johansen CIFs. When ``times``
            is provided, values are step-forward interpolated onto the
            requested grid (right-continuous step function; 0 before the
            first observed event time).
        """
        cif = self._predict_quantity(X, times, predict_tree, predict_tree_hist)
        # Also covers stored leaf tables from earlier versions.
        return _finish_cif(cif, self.unique_times_.size, len(self.trees_))

    def predict_chf(self, X, times=None) -> np.ndarray:
        """Predict cause-specific cumulative hazard (Nelson-Aalen), averaged across trees.

        Returns
        -------
        chf : ndarray, shape (n_samples, n_causes, n_times), float64
            Ensemble mean of per-tree leaf Nelson-Aalen CHFs. When ``times``
            is provided, values are step-forward interpolated onto the
            requested grid (right-continuous step function; 0 before the
            first observed event time). On the default flat-tree path the
            CHF leaf table is materialised lazily on first call from raw
            counts persisted at fit time, then cached on the tree.
        """
        return self._predict_quantity(X, times, predict_tree_chf, predict_tree_hist_chf)

    def _prepare_predict_inputs(self, X, ref_fn, hist_fn):
        """Validate X, bin if needed, and pick the per-tree predictor for ``mode``."""
        check_is_fitted(self, "trees_")
        X = validate_forest_X(self, X)
        if self.mode == "default":
            return apply_bins(X, self.bin_edges_), hist_fn
        return X, ref_fn

    def _ensemble_mean(self, X_input, predict_fn, project) -> np.ndarray:
        """Apply ``project`` to each tree's prediction, sum, divide by ntree.

        ``project`` is invoked per tree so the accumulator only ever holds
        the projected shape — letting callers shrink ``(n, n_causes, n_time)``
        scratch to ``(n, n_causes, len(times))`` or ``(n,)`` without
        materialising the full ensemble tensor.
        """
        total = project(predict_fn(self.trees_[0], X_input)).astype(np.float64)
        for tree in self.trees_[1:]:
            total += project(predict_fn(tree, X_input))
        return total / len(self.trees_)

    def _predict_quantity(self, X, times, ref_predict_fn, hist_predict_fn) -> np.ndarray:
        """Tree-ensemble average for per-leaf quantities (CIF, CHF).

        When ``times`` is provided, the time-axis projection is applied
        per-tree before accumulating; bit-equivalent to accumulate-then-
        interpolate (linear indexing commutes with summation).
        """
        X_input, predict_fn = self._prepare_predict_inputs(X, ref_predict_fn, hist_predict_fn)
        project = (
            (lambda arr: arr)
            if times is None
            else self._make_time_projection(as_array(times, "Prediction times", np.float64))
        )
        return self._ensemble_mean(X_input, predict_fn, project)

    def _make_time_projection(self, times: np.ndarray):
        """Build a closure that projects ``(n, n_causes, n_time_full)`` arrays
        onto ``times`` via right-continuous step interpolation. Indices are
        precomputed once so per-tree projection is a single fancy-index op."""
        idx = prediction_indices(self.unique_times_, times)
        take = np.clip(idx, 0, None)
        before = idx < 0
        before_any = bool(before.any())

        def _project(arr):
            out = arr[:, :, take]
            if before_any:
                out[:, :, before] = 0.0
            return out

        return _project

    def _resolve_cause(self, cause: int | None) -> int:
        """``cause``, defaulting to the forest's, checked against the fitted causes."""
        check_is_fitted(self, "trees_")
        return cause_code(self._default_cause() if cause is None else cause, self.n_causes_)

    def _default_cause(self):
        # None means cause 1, except for the splits of equivalence="rfsrc".
        return 1 if self.cause is None else self.cause

    def predict_risk(self, X, cause: int | None = None, kind: str = "integrated_cif") -> np.ndarray:
        """Per-subject risk scalar for cause-specific concordance scoring.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        cause : int, optional
            Cause of interest (1..n_causes_). Defaults to the forest's ``cause``,
            as in :meth:`score`.
        kind : {"integrated_cif", "integrated_chf", "cif_last"}, default "integrated_cif"
            Risk scalar derived from the per-subject CIF/CHF curve:

            - ``"integrated_cif"`` (default) — the cause-specific CIF
              integrated over the time grid (left Riemann sum; Ishwaran et
              al. 2014's "mortality", the expected time lost to the cause).
              It accounts for the competing causes. This is randomForestSRC's
              ``predict$predicted[, cause]`` and the score
              :meth:`predict_oob_risk` returns. The endpoint is
              ``unique_times_[-1]``. Reference mode uses observation times,
              including censoring. Default mode uses the event grid.
              A different endpoint can change the order of risks and
              permutation importance. Events at the last grid time
              add nothing to the left sum, as in randomForestSRC. With a
              single grid time the score is the CIF there (randomForestSRC
              returns 0).
            - ``"integrated_chf"`` — the cause-specific CHF summed over the
              grid points (a plain sum, not weighted by the time between
              them); the default before 0.11. It ignores the competing
              causes, and on two clinical cohorts it ranked held-out
              patients slightly worse than ``"integrated_cif"``.
            - ``"cif_last"`` — CIF_cause at the last training time. Use
              when you want an absolute "probability of cause-k event by
              end of follow-up" instead of a ranking score.

            For Uno IPCW C-index neither scalar dominates.

        Returns
        -------
        risk : ndarray, shape (n_samples,), float64
        """
        check_is_fitted(self, "trees_")
        cause = self._resolve_cause(cause)
        if kind not in _RISK_KINDS:
            raise ValueError(f"kind must be one of {_RISK_KINDS}; got {kind!r}")
        if kind == "cif_last":
            return self.predict_cif(X, times=self.unique_times_[[-1]])[:, cause - 1, 0]
        # Per-tree projection to (n,) keeps the accumulator small instead of
        # materialising the (n, n_causes, n_time) ensemble tensor.
        if kind == "integrated_cif":  # the predict_oob_risk / rfSRC score
            X_input, predict_fn = self._prepare_predict_inputs(X, predict_tree, predict_tree_hist)
            rows = slice(None)
            mean, _ = _mean_integrated_risk(
                lambda: ((tree, rows, X_input) for tree in self.trees_),
                len(X_input),
                [cause],
                self.unique_times_,
                predict_fn,
            )
            return mean[0]
        else:
            fns = (predict_tree_chf, predict_tree_hist_chf)

            def project(arr):
                return arr[:, cause - 1, :].sum(axis=-1)

        X_input, predict_fn = self._prepare_predict_inputs(X, *fns)
        return self._ensemble_mean(X_input, predict_fn, project)

    def predict_oob_risk(self, cause: int | None = None) -> np.ndarray:
        """Per-row OOB ensemble risk on the training set: the integrated CIF.

        For each training row, averages the cause-specific CIF integrated over
        the time grid (Ishwaran et al. 2014's "mortality", the expected time
        lost to the cause) over only the trees where that row was out-of-bag.
        Mirrors rfSRC's ``predict$predicted.oob[, cause]``, and is the OOB
        version of the default ``predict_risk`` score. Requires an
        OOB set, i.e. ``samptype="swr"`` or ``samptype="swor"`` with
        ``sampsize < n``.

        Rows in-bag for every tree have no OOB prediction and get NaN.
        ``cause`` defaults to the forest's ``cause``.
        """
        check_is_fitted(self, "trees_")
        if not getattr(self, "_oob_available_", False):
            raise ValueError(f"predict_oob_risk needs {_OOB_REQUIREMENT}")
        cause = self._resolve_cause(cause)
        from comprisk._importance import _ensemble_oob_predictions, _oob_training_data

        X_train = _oob_training_data(self)
        bin_edges = getattr(self, "bin_edges_", None)
        pred, _ = _ensemble_oob_predictions(
            self,
            X_train,
            causes=[cause],
            bin_edges=bin_edges,
            time_grid=self.unique_times_,
        )
        return pred[0]

    def oob_score(self, cause: int | None = None) -> float:
        """Out-of-bag cause-specific concordance index on the training set.

        The index is Wolbers et al. (2014)'s cause-specific C-index (Harrell's C
        adapted to competing risks, :func:`concordance_index_cr`), computed
        against the cached training outcomes with the OOB risk from
        :meth:`predict_oob_risk`, on the rows that have one. OOB permutation importance
        (:meth:`compute_importance` without an evaluation set) scores with the
        weighted index, :func:`concordance_index_uno_cr`. Requires an OOB set (``samptype="swr"`` or
        ``"swor"`` with ``sampsize < n``). ``cause`` defaults to the forest's
        ``cause``, as in :meth:`score`.
        """
        cause = self._resolve_cause(cause)
        risk = self.predict_oob_risk(cause=cause)
        time, event = unpack_structured_y(self._y_train_oob_)
        oob = ~np.isnan(risk)  # rows in-bag for every tree have no OOB risk
        return float(concordance_index_cr(event[oob], time[oob], risk[oob], cause=cause))

    def score(
        self,
        X,
        time=None,
        event=None,
        cause: int | None = None,
        kind: str = "integrated_cif",
        *,
        y=None,
    ) -> float:
        """Cause-specific concordance index (Wolbers et al., 2014) of ``predict_risk``.

        The index is :func:`concordance_index_cr`. ``cause`` defaults to the
        forest's ``cause``, as the regression estimators' ``score`` does.
        ``kind`` forwards to :meth:`predict_risk`.

        Accepts either the three-positional legacy form ``score(X, time, event)``
        or the sklearn-friendly ``score(X, y)`` where ``y`` is a structured
        array with ``time`` and ``event`` fields (see :class:`comprisk.Surv`).
        """
        check_is_fitted(self, "trees_")
        time, event = resolve_time_event(time, event, y)
        cause = self._resolve_cause(cause)
        risk = self.predict_risk(X, cause=cause, kind=kind)
        return concordance_index_cr(event, time, risk, cause=cause)

    def predict(self, X) -> np.ndarray:
        """sklearn-style alias for ``predict_risk(X, cause=1)``.

        A risk score for cause 1 (higher means higher risk), not a probability.
        The regression estimators' ``predict`` is a linear predictor instead.
        Returned shape ``(n_samples,)``. The cause-1 default lets comprisk
        slot into ``Pipeline`` / ``cross_val_predict`` without a wrapper;
        for cause-k risk or for CIF / CHF curves, call
        :meth:`predict_risk` / :meth:`predict_cif` / :meth:`predict_chf`
        directly.
        """
        return self.predict_risk(X, cause=1)

    def _resolve_max_features(self, n_features: int) -> int | None:
        mf = self.max_features
        if mf is None:
            return None
        if mf == "sqrt":
            return max(1, int(np.ceil(n_features**0.5)))
        if mf == "log2":
            return max(1, int(np.ceil(np.log2(n_features))))
        if isinstance(mf, int):
            return max(1, min(mf, n_features))
        if isinstance(mf, float):
            return max(1, int(mf * n_features))
        raise ValueError(f"Invalid max_features={mf!r}. Use None, 'sqrt', 'log2', int, or float.")

    def compute_importance(
        self,
        X_eval=None,
        y_eval=None,
        *,
        causes: list[int] | None = None,
        n_repeats: int = 5,
        random_state: int | None = None,
        n_jobs: int | None = None,
    ):
        """Compute per-cause + composite permutation variable importance.

        Two flavours, dispatched by whether an evaluation set is supplied:

        * **OOB Breiman** (``X_eval=None`` and ``y_eval=None``): scored on
          the cached training data using the Uno IPCW C-index over each
          tree's out-of-bag rows. Requires an OOB set (``samptype="swr"``
          or ``"swor"`` with ``sampsize < n``).
        * **Held-out**: standard sklearn permutation importance with a
          per-cause Wolbers-C-index scorer.

        Parameters
        ----------
        X_eval : array-like, shape (n_samples, n_features), optional
            Held-out features. If both ``X_eval`` and ``y_eval`` are None,
            OOB importance is computed instead.
        y_eval : structured array with fields ``time`` and ``event``, optional
            Held-out survival outcomes.
        causes : list of int, optional
            Causes to score. Defaults to ``range(1, n_causes_ + 1)``.
        n_repeats : int, default 5
            ``sklearn.inspection.permutation_importance`` n_repeats.
            Held-out mode only; ignored in OOB mode (single permutation
            per tree per feature).
        random_state : int, optional
            Seed for permutation draws (reproducibility).
        n_jobs : int, optional
            Override ``forest.n_jobs`` for the per-feature parallel layer
            in OOB mode.

        Returns
        -------
        pd.DataFrame with columns ``feature``, ``cause_{k}_vimp`` for each
        fitted cause in numeric order, and ``composite_vimp``.

        Raises
        ------
        ValueError
            OOB mode requires an OOB set (``samptype="swr"`` or ``"swor"``
            with ``sampsize < n``).
        TypeError
            Held-out mode requires ``y_eval`` to be a structured array with
            ``time`` and ``event`` fields.

        Notes
        -----
        VIMP scales as ``n_features * n_repeats * n_causes`` calls to
        ``predict_risk`` in held-out mode (each call walks every tree in
        Python). For wide cohorts the wall time can be material; downsample
        ``X_eval`` or use OOB mode if cost is a concern.
        """
        check_is_fitted(self, "trees_")
        if X_eval is not None:
            validate_forest_X(self, X_eval)
        resolved_causes = (
            list(range(1, self.n_causes_ + 1))
            if causes is None
            else [self._resolve_cause(k) for k in causes]
        )
        if X_eval is None and y_eval is None:
            from comprisk._importance import _compute_importance_oob_impl

            df = _compute_importance_oob_impl(
                self,
                causes=resolved_causes,
                random_state=random_state,
                n_jobs=n_jobs,
            )
            self._feature_importances_cache = df
            return df
        if X_eval is None:
            raise ValueError("X_eval is None but y_eval is not; pass both or neither.")
        if y_eval is None:
            raise ValueError("y_eval is None but X_eval is not; pass both or neither.")
        y_arr = as_array(y_eval, "y_eval")
        if not is_structured_survival_y(y_arr):
            raise TypeError(
                "y_eval must be a structured array with 'time' and 'event' fields; "
                "see CompetingRiskForest.compute_importance docstring."
            )
        check_time_event(y_arr["time"], y_arr["event"])
        feature_names = self._importance_feature_names()
        df = _compute_importance_impl(
            self,
            as_array(X_eval, "X_eval", np.float64),
            y_arr,
            feature_names=feature_names,
            causes=resolved_causes,
            cause_weights=self._cause_weights_arr,
            n_repeats=n_repeats,
            random_state=random_state,
        )
        self._feature_importances_cache = df
        return df

    def minimal_depth(
        self,
        threshold: str = "md",
        *,
        aggregation: str = "forest",
        return_extra: bool = False,
    ):
        """Ishwaran-style minimal-depth variable selection.

        A variable's *minimal depth* in a tree is the depth of the highest
        split that uses it (root = depth 0). Variables never split on get
        a sentinel depth of ``D_T`` where ``D_T`` is the tree's max depth
        (Ishwaran et al. 2010, JASA, Eq. (2)). Smaller mean minimal depth
        across the forest indicates a more important variable.

        The selection threshold is E[D*v] computed once from the
        forest-averaged node-count vector l_bar*_d and average tree depth
        D_bar, per Ishwaran et al. (2010, JASA, Theorem 1 + Section 3).

        Parameters
        ----------
        threshold : {"md"}, default "md"
            Selection threshold rule. Only mean-minimal-depth ``"md"`` is
            supported.
        aggregation : {"forest", "tree"}, default "forest"
            How the null threshold is aggregated across trees. ``"forest"``
            (default) averages the node-count geometry first, then computes
            E[md] once (Ishwaran et al. 2010 Section 3; = rfSRC
            ``conservative=TRUE``). ``"tree"`` computes E[md] per tree then
            averages (= rfSRC's default ``conservative=FALSE``, minus its
            ad-hoc ``-0.5`` guard). Rankings are unaffected; only the scalar
            threshold shifts. See :func:`compute_minimal_depth` for details.
        return_extra : bool, default False
            If True, additionally include ``min_depth_q25``,
            ``min_depth_q75``, ``frac_trees_used`` columns.

        Returns
        -------
        pandas.DataFrame
            Sorted ascending by ``mean_min_depth``. Columns:
            ``feature``, ``mean_min_depth``, ``threshold``, ``selected``.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If the forest has not been fitted.
        ValueError
            If ``threshold`` is not ``"md"`` or ``aggregation`` is invalid.

        Notes
        -----
        The default ``aggregation="forest"`` follows Ishwaran et al. 2010 JASA
        Section 3 (also 2011 SADM Definition 2): average the geometry across
        trees, then compute E[md] once. The 2010 paper uses *only* this; the
        tree-averaged variant is a later randomForestSRC software addition and
        its default (``conservative=FALSE``). Pass ``aggregation="tree"`` to
        switch. Numeric threshold values may differ from a default rfSRC run
        even with ``equivalence='rfsrc'``.
        """
        check_is_fitted(self, "trees_")
        from comprisk._minimal_depth import compute_minimal_depth

        return compute_minimal_depth(
            self,
            threshold=threshold,
            aggregation=aggregation,
            return_extra=return_extra,
        )

    @property
    def feature_importances_(self):
        """Cached result of the last ``compute_importance`` call.

        Raises
        ------
        AttributeError
            If ``compute_importance`` has not been called.
        """
        if not hasattr(self, "_feature_importances_cache"):
            raise AttributeError(
                "feature_importances_ requires a prior compute_importance(X_eval, y_eval) call."
            )
        return self._feature_importances_cache

    def shap_values(self, X, *, times=None, time_aggregate=None, n_jobs=-1):
        """TreeSHAP values for cause-specific CIF.

        Uses exact polynomial-time TreeSHAP (Lundberg et al. 2018), adapted
        to competing-risk forests where each leaf value is a
        ``(n_causes, n_times)`` CIF tensor.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Samples to explain.
        times : array-like of float or None, default=None
            Time points at which to evaluate SHAP.  If ``None``, the
            model's ``unique_times_`` grid is used.
        time_aggregate : {None, "integrated_cif", "sum", "trapezoid"}, default=None
            Collapse the time axis to a single scalar per cause *before* the
            attribution, returning a "risk-score" SHAP whose values already
            sum (over features) to the aggregated CIF.  Because SHAP is linear
            in the leaf value, ``shap_values(time_aggregate="sum")`` equals
            ``shap_values().sum(axis=2)`` but is computed without ever
            materialising the per-time-point tensor (much faster and lighter).

            - ``"integrated_cif"`` — left Riemann sum of ``CIF`` over the time
              grid. With ``times=None`` this explains :meth:`predict_risk`'s
              default score: base value plus SHAP values equals
              ``predict_risk(X, cause=k)``.
            - ``"sum"`` — sum of ``CIF`` over the time grid (``times`` if
              given, else ``unique_times_``), without the spacing.
            - ``"trapezoid"`` — trapezoidal integral of ``CIF`` over the same
              grid (grid-spacing aware).
        n_jobs : int, default=-1
            Threads for the parallel-over-samples TreeSHAP kernel (``-1`` = all
            cores, ``None``/``1`` = serial).  Independent of the fit-time
            ``n_jobs``; the result is bit-identical across thread counts.

        Returns
        -------
        shap_values : ndarray
            Cause-specific CIF SHAP attributions.  Shape
            ``(n_samples, n_features, n_times_out, n_causes)`` when
            ``time_aggregate is None`` — for a fixed ``(time, cause)`` slice
            this is compatible with ``shap.summary_plot`` — or
            ``(n_samples, n_features, n_causes)`` when a ``time_aggregate``
            is requested.
        base_value : ndarray
            Expected (aggregated) CIF for the empty conditioning set
            (training-distribution baseline), averaged across trees.  Shape
            ``(n_times_out, n_causes)`` or ``(n_causes,)`` to match
            ``shap_values``.

            Additivity holds point-wise:

            .. math::

                sum_d shap_{s,d,t,c} + base_{t,c}
                approx predict_cif(X_s)_{c,t}
        """
        return _shap_values_impl(self, X, times=times, time_aggregate=time_aggregate, n_jobs=n_jobs)

    def _importance_feature_names(self) -> list[str]:
        """Feature names for VIMP output; positional fallback when unset."""
        names = getattr(self, "feature_names_in_", None)
        if names is None:
            return [f"feature_{i}" for i in range(self.n_features_in_)]
        return list(names)
