"""Permutation variable-importance (VIMP) for competing-risks forests.

This module implements two flavours of permutation VIMP:

* **Held-out VIMP** (:func:`_compute_importance_impl`) -- the user supplies an
  evaluation set ``(X_eval, y_eval)`` and we delegate per-cause permutation
  scoring to :func:`sklearn.inspection.permutation_importance`. The scorer
  used is the cause-specific (Wolbers) concordance index.

* **Out-of-bag VIMP** (:func:`_compute_importance_oob_impl`) -- a single
  ensemble-level permutation pass per feature, scored with the Uno IPCW
  cause-specific concordance on the cached training data. Out-of-bag rows
  are aggregated across trees, so each feature is permuted exactly once
  per tree (no per-repeat resampling).

References
----------
Breiman, L. (2001). "Random forests." *Machine Learning* 45(1): 5-32. --
defines OOB permutation importance.

Ishwaran, H., Kogalur, U.B., Blackstone, E.H., Lauer, M.S. (2008).
"Random survival forests." *Annals of Applied Statistics* 2(3): 841-860.
-- random-survival-forest extension of Breiman's algorithm.

Ishwaran, H., Gerds, T.A., Kogalur, U.B., Moore, R.D., Gange, S.J.,
Lau, B.M. (2014). "Random survival forests for competing risks."
*Biostatistics* 15(4): 757-773. -- competing-risks integrated-CIF
"mortality" used as the per-tree risk score.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance

from comprisk._estimators import scale_by_power_of_two
from comprisk.metrics import (
    concordance_index_cr,
    concordance_index_uno_cr,
)

# Shared error suffix for OOB-only operations (also imported by forest.py).
# Tests match on the "out-of-bag rows" substring.
_OOB_REQUIREMENT = "out-of-bag rows — fit with samptype='swr' or samptype='swor' with sampsize < n"


def _oob_training_data(forest) -> np.ndarray:
    """The training covariates the forest kept for out-of-bag scoring.

    Raises when they are missing, or not finite: fit refuses such values, so
    they were changed after the fit. comprisk 0.12.0 kept a reference to the
    caller's array instead of a copy, so changes to it went into the forest
    and into files saved from it.
    """
    X_train = getattr(forest, "_X_train_oob_", None)
    if X_train is None:
        raise ValueError(f"training cache missing — refit; needs {_OOB_REQUIREMENT}")
    X_train = np.asarray(X_train, dtype=np.float64)
    if not np.isfinite(X_train).all():
        raise ValueError(
            "the training data kept for out-of-bag scoring are not finite, so they "
            "were changed after the fit; refit the forest"
        )
    return X_train


__all__ = [
    "_assemble_df",
    "_compute_importance_impl",
    "_compute_importance_oob_impl",
    "_derive_perm_seeds",
    "_ensemble_oob_predictions",
    "_make_cause_scorer",
    "_predict_tree_mortality",
    "_weighted_mean",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _assemble_df(
    feature_names: list[str],
    per_cause: dict[int, np.ndarray],
    composite: np.ndarray,
) -> pd.DataFrame:
    """Build the canonical VIMP DataFrame.

    Columns are produced in this exact order::

        ["feature", "cause_{k}_vimp" for k in sorted(per_cause), "composite_vimp"]

    The cause keys are emitted in numeric (sorted) order, regardless of the
    insertion order of ``per_cause``.
    """
    sorted_causes = sorted(per_cause)
    data: dict[str, np.ndarray | list[str]] = {"feature": list(feature_names)}
    for k in sorted_causes:
        data[f"cause_{k}_vimp"] = np.asarray(per_cause[k])
    data["composite_vimp"] = np.asarray(composite)
    return pd.DataFrame(data)


def _weighted_mean(
    per_cause: dict[int, np.ndarray],
    weights: np.ndarray | None,
) -> np.ndarray:
    """Weighted mean across causes, with causes stacked in numeric order.

    Parameters
    ----------
    per_cause
        Dict mapping cause code to a 1-D vector (one entry per feature).
    weights
        The forest's per-cause weights, indexed by cause code (``weights[k - 1]``
        for cause ``k``), so a subset of causes takes its own entries. If
        ``None``, uniform ``1/K`` weights are used. The selected weights must
        have ``sum > 0``; they are normalised to sum to 1 before averaging.

    Returns
    -------
    np.ndarray
        Length-``n_features`` 1-D array of per-feature weighted means.
    """
    sorted_causes = sorted(per_cause)
    stacked = np.stack([np.asarray(per_cause[k]) for k in sorted_causes], axis=0)
    K = stacked.shape[0]
    if weights is None:
        w = np.full(K, 1.0 / K, dtype=np.float64)
    else:
        all_w = np.asarray(weights, dtype=np.float64)
        if all_w.ndim != 1 or all_w.size < max(sorted_causes):
            raise ValueError(
                f"cause_weights has shape {all_w.shape}; expected one weight per cause"
            )
        # Scale first: two finite weights can have an infinite sum.
        w = scale_by_power_of_two(all_w[[k - 1 for k in sorted_causes]])
        total = float(w.sum())
        if total <= 0:
            raise ValueError(f"cause_weights must sum to a positive value; got sum={total}")
        w = w / total
    return (w[:, None] * stacked).sum(axis=0)


def _make_cause_scorer(cause: int):
    """Return an sklearn-compatible scorer for the given cause.

    The closure expects ``y`` to be a structured array with ``time`` and
    ``event`` fields (the standard comprisk survival outcome representation).
    Scoring is done with the Wolbers cause-specific concordance index.
    """

    def score(estimator, X, y) -> float:
        time = y["time"]
        event = y["event"]
        risk = estimator.predict_risk(X, cause=cause)
        return concordance_index_cr(event, time, risk, cause=cause)

    return score


# ---------------------------------------------------------------------------
# Held-out VIMP
# ---------------------------------------------------------------------------


def _compute_importance_impl(
    estimator,
    X_eval,
    y_eval,
    *,
    feature_names: list[str],
    causes: list[int],
    cause_weights: np.ndarray | None,
    n_repeats: int,
    random_state: int | None,
) -> pd.DataFrame:
    """Held-out permutation VIMP, one outer ``permutation_importance`` per cause.

    See module docstring for references. The inner ``n_jobs=1`` is intentional:
    ``estimator.predict_risk`` already parallelises across trees via joblib,
    and nesting sklearn's process pool over that both oversubscribes the
    machine and breaks the bit-equivalence-under-``n_jobs`` invariant the
    test suite relies on.
    """
    vimp_by_cause: dict[int, np.ndarray] = {}
    for cause_k in causes:
        scorer_k = _make_cause_scorer(cause=cause_k)
        imp_result = permutation_importance(
            estimator,
            X_eval,
            y_eval,
            scoring=scorer_k,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )
        vimp_by_cause[cause_k] = imp_result.importances_mean
    vimp_composite = _weighted_mean(vimp_by_cause, weights=cause_weights)
    return _assemble_df(feature_names, vimp_by_cause, vimp_composite)


# ---------------------------------------------------------------------------
# OOB VIMP -- per-tree mortality + ensemble OOB aggregation
# ---------------------------------------------------------------------------


def _derive_perm_seeds(random_state: int | None, n_trees: int, n_features: int) -> np.ndarray:
    """Deterministic ``(n_trees, n_features)`` int64 seed matrix.

    Seeds are drawn upfront from a single ``RandomState`` so the OOB VIMP is
    identical regardless of how the per-feature work is parallelised.
    """
    rng = np.random.RandomState(random_state)
    return rng.randint(0, np.iinfo(np.int32).max, size=(n_trees, n_features), dtype=np.int64)


def _left_riemann(arr: np.ndarray, time_grid: np.ndarray) -> np.ndarray:
    """Left Riemann sum of ``arr`` over its last (time) axis::

        sum_{q = 0..T-2} arr[..., q] * (time_grid[q+1] - time_grid[q])

    With a single grid time it is the value at that time.
    """
    dt = np.diff(time_grid)
    if dt.size == 0:
        return arr[..., 0]
    # Use the same reduction for a single row and a batch, in any memory
    # layout. A matrix-vector product can otherwise break a tie when the
    # batch size changes, and einsum sums other layouts in another order.
    values = np.ascontiguousarray(arr[..., :-1])
    return np.einsum("...i,i->...", values, dt, optimize=False)


def _integrated_cif(cif: np.ndarray, cause: int, time_grid: np.ndarray) -> np.ndarray:
    """Cause-``cause`` CIF integrated over ``time_grid`` (:func:`_left_riemann`).

    ``cif`` is ``(n, n_causes, n_time)``. Ishwaran et al. (2014)'s "mortality",
    randomForestSRC's ``predicted``.
    """
    return _left_riemann(cif[:, cause - 1, :], time_grid)


def _integrated_leaf_flat(tree, time_grid: np.ndarray):
    """The tree with each leaf's table replaced by its exact integrated CIF
    in two parts, shape ``(n_leaves, n_causes, 2)`` (see
    :func:`~comprisk._estimators.integrated_cif_exact_leaves`); None for a
    tree saved without counts."""
    from comprisk._estimators import integrated_cif_exact_leaves
    from comprisk._hist_tree import HistTreeNode
    from comprisk._tree_flat import FlatTree, flatten_tree

    cached = getattr(tree, "_flat_icif", None)
    if cached is not None:
        return cached
    if isinstance(tree, FlatTree):
        if tree.leaf_event_counts is None or tree.leaf_at_risk is None:
            return None
        table = integrated_cif_exact_leaves(
            tree.leaf_event_counts, tree.leaf_at_risk, time_grid, parts=True
        )
        tree._flat_icif = dataclasses.replace(tree, leaf_table=table)
        return tree._flat_icif
    if isinstance(tree, HistTreeNode):
        split_value, split_dtype = (lambda n: n.bin_idx), np.int64
        counts = lambda n: (n.event_counts_dense, n.at_risk_dense)  # noqa: E731
    else:
        split_value, split_dtype = (lambda n: n.threshold), np.float64
        counts = lambda n: (n.event_counts, n.at_risk)  # noqa: E731
    # Fill every leaf's table before flattening: flatten_tree caches its result,
    # so no reader can see a tree with unfilled tables.
    pairs = [counts(n) for n in _leaves_in_order(tree)]
    table = integrated_cif_exact_leaves(
        np.stack([ec for ec, _ in pairs]), np.stack([ar for _, ar in pairs]), time_grid, parts=True
    )
    rows = iter(table)
    return flatten_tree(
        tree,
        get_split_value=split_value,
        get_leaf_table=lambda n: next(rows),
        split_dtype=split_dtype,
        cache_attr="_flat_icif",
    )


def _leaves_in_order(tree) -> list:
    """Leaves from left to right, the order flatten_tree numbers them."""
    leaves, stack = [], [tree]
    while stack:
        node = stack.pop()
        if node.is_leaf:
            leaves.append(node)
        else:
            stack += [node.right, node.left]
    return leaves


def _leaf_counts(tree, leaf: int):
    """Event and at-risk counts of a tree's leaf, numbered as in its flat form."""
    from comprisk._hist_tree import HistTreeNode
    from comprisk._tree_flat import FlatTree

    if isinstance(tree, FlatTree):
        return tree.leaf_event_counts[leaf], tree.leaf_at_risk[leaf]
    node = _leaves_in_order(tree)[leaf]
    if isinstance(node, HistTreeNode):
        return node.event_counts_dense, node.at_risk_dense
    return node.event_counts, node.at_risk


def _tree_integrated_cif(tree, X_input, cause: int, time_grid: np.ndarray, predict_fn):
    """One tree's integrated CIF for ``cause``, exact per leaf when the tree
    has its counts; ``X_input`` is binned already in default mode."""
    from comprisk._tree_flat import predict_with_flat

    flat = _integrated_leaf_flat(tree, time_grid)
    if flat is None:
        return _integrated_cif(predict_fn(tree, X_input), cause, time_grid)
    return predict_with_flat(flat, X_input)[:, cause - 1, 0]


def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _fast_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def _dd_add(xh, xl, yh, yl):
    """Double-double sum, relative error below 4 * 2**-106 (Joldes, Muller
    and Popescu 2017, Algorithm 6)."""
    sh, sl = _two_sum(xh, yh)
    th, tl = _two_sum(xl, yl)
    vh, vl = _fast_two_sum(sh, sl + th)
    return _fast_two_sum(vh, tl + vl)


def _two_product(a, b):
    """``a * b`` as an exact sum of two floats (Dekker), for normal values
    well inside the float range."""

    def split(x):
        t = 134217729.0 * x
        hi = t - (t - x)
        return hi, x - hi

    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _round_mean(hi, lo, count, nonzero):
    """Round ``(hi + lo) / count`` where the exact sum of ``count``
    non-negative terms is within the error bound of :func:`_dd_add` of
    ``hi + lo``. Returns the rounded means and the entries the bound cannot
    decide, which need the exact sum."""
    shape = hi.shape
    hi, lo = hi.ravel(), lo.ravel()
    nonzero = nonzero.ravel()
    u2 = 2.0**-106
    n = np.broadcast_to(count, shape).astype(np.float64).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = hi / n
    # Leaf remainders and each addition: below (4T + 2) u^2 of the sum, plus
    # an absolute 2**-1074 for each subnormal remainder; doubled.
    bound = (8.0 * n + 8.0) * u2 * hi + nonzero * 2.0**-1070
    pending = (nonzero > 0) & (hi >= 2.0**-900) & (hi <= 2.0**900)
    unsure = (nonzero > 0) & ~pending
    for _ in range(3):
        if not pending.any():
            break
        c, h, low, t, e = mean[pending], hi[pending], lo[pending], n[pending], bound[pending]
        p, pe = _two_product(c, t)
        dh = h - p
        d = dh + (low - pe)
        margin = (8.0 * 2.0**-53 * (np.abs(dh) + np.abs(low) + np.abs(pe)) + e) * (1 + 2.0**-40)
        below = t * (c - np.nextafter(c, -np.inf)) * 0.5
        above = t * (np.nextafter(c, np.inf) - c) * 0.5
        inside = (d - margin > -below) & (d + margin < above)
        step = np.where(d + margin < -below, -np.inf, np.where(d - margin > above, np.inf, c))
        moved = ~inside & (step != c)
        mean[pending] = np.where(moved, np.nextafter(c, step), c)
        idx = np.flatnonzero(pending)
        unsure[idx[~inside & ~moved]] = True
        pending[idx[inside | ~moved]] = False
    unsure |= pending
    mean[nonzero == 0] = 0.0
    return mean.reshape(shape), unsure.reshape(shape)


def _mean_integrated_risk(tree_inputs, n_rows: int, causes, time_grid, predict_fn):
    """Each row's integrated CIF for each cause, averaged over the trees
    that ``tree_inputs()`` yields for it, rounded once from the exact mean.

    ``tree_inputs()`` yields ``(tree, rows, X_rows)``: the rows of the output
    that the tree predicts and their inputs, binned in default mode. Each
    row's value depends only on its own leaves, so a row gets the same value
    alone, in a batch or in any order. Rounding each tree's value before
    averaging could break a tie between equal exact means. Returns
    ``(mean, count)``, NaN where ``count`` is 0.
    """
    from fractions import Fraction

    from comprisk._estimators import integrated_cif_exact_fractions
    from comprisk._tree_flat import predict_leaf_indices

    cols = [c - 1 for c in causes]
    hi = np.zeros((len(cols), n_rows))
    lo = np.zeros((len(cols), n_rows))
    nonzero = np.zeros((len(cols), n_rows), dtype=np.int64)
    count = np.zeros(n_rows, dtype=np.int64)

    def tree_values(tree, X_rows):
        flat = _integrated_leaf_flat(tree, time_grid)
        if flat is None:  # saved without counts: its float values are all there is
            v = np.stack([_integrated_cif(predict_fn(tree, X_rows), c, time_grid) for c in causes])
            return v, np.zeros_like(v), None
        leaf = predict_leaf_indices(flat, X_rows)
        table = flat.leaf_table[leaf][:, cols, :]
        return table[..., 0].T, table[..., 1].T, leaf

    for tree, rows, X_rows in tree_inputs():
        h, low, _ = tree_values(tree, X_rows)
        hi[:, rows], lo[:, rows] = _dd_add(hi[:, rows], lo[:, rows], h, low)
        nonzero[:, rows] += h != 0
        count[rows] += 1
    mean, unsure = _round_mean(hi, lo, count, nonzero)
    need = np.flatnonzero(unsure.any(axis=0))
    if need.size:
        exact = {int(r): [Fraction(0)] * len(cols) for r in need}
        for tree, rows, X_rows in tree_inputs():
            rows = np.arange(n_rows)[rows]
            pick = np.flatnonzero(np.isin(rows, need))
            if pick.size == 0:
                continue
            h, _, leaf = tree_values(tree, X_rows[pick])
            for j, r in enumerate(rows[pick].tolist()):
                if leaf is None:
                    terms = [Fraction(float(x)) for x in h[:, j]]
                else:
                    every = integrated_cif_exact_fractions(
                        *_leaf_counts(tree, int(leaf[j])), time_grid
                    )
                    terms = [every[c] for c in cols]
                exact[r] = [a + b for a, b in zip(exact[r], terms, strict=True)]
        for r, sums in exact.items():
            for k, total in enumerate(sums):
                if unsure[k, r]:
                    mean[k, r] = float(total / count[r])
    mean[:, count == 0] = np.nan
    return mean, count


def _predict_tree_mortality(
    tree,
    X,
    *,
    cause: int,
    mode: str,
    bin_edges,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Single-tree integrated CIF "mortality" for one cause (:func:`_integrated_cif`).

    For ``mode="default"`` the input is binned with ``bin_edges`` before
    being walked through the histogram tree; for ``mode="reference"`` the
    raw float matrix is walked through the reference tree.
    """
    X = np.asarray(X, dtype=np.float64)
    if mode == "default":
        if bin_edges is None:
            raise ValueError("bin_edges required for mode='default'")
        from comprisk._binning import apply_bins
        from comprisk._hist_tree import predict_tree_hist

        return _tree_integrated_cif(
            tree, apply_bins(X, bin_edges), cause, time_grid, predict_tree_hist
        )
    if mode == "reference":
        from comprisk._tree import predict_tree

        return _tree_integrated_cif(tree, X, cause, time_grid, predict_tree)
    raise ValueError(f"unknown mode {mode!r}")


def _ensemble_oob_predictions(
    forest,
    X_train,
    causes: list[int],
    bin_edges,
    time_grid: np.ndarray,
    *,
    feature: int | None = None,
    feature_seeds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row OOB ensemble mortality, one cause per row.

    Parameters
    ----------
    forest
        Fitted ``CompetingRiskForest``; provides ``trees_``, ``oob_indices_``,
        and ``mode``.
    X_train
        The training feature matrix the forest was fit on.
    causes
        Causes to score, in output order.
    bin_edges, time_grid
        As produced during ``fit``; ``bin_edges`` is ``None`` for
        ``mode="reference"``.
    feature
        If given, the column index of the feature to permute within each
        tree's OOB block. ``None`` runs the unpermuted reference pass.
    feature_seeds
        Length-``n_trees`` int64 seeds used to seed the per-tree permutation
        RNG. Required when ``feature`` is not ``None``.

    Returns
    -------
    pred : ndarray, shape ``(n_causes, n_train)``
        Mean of per-tree mortality over the trees where each sample is
        out-of-bag, rounded once (:func:`_mean_integrated_risk`); NaN for a
        sample in-bag for every tree.
    count : ndarray, shape ``(n_train,)``
        Number of trees for which each train sample was out-of-bag.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    if forest.mode == "default":
        if bin_edges is None:
            raise ValueError("bin_edges required for mode='default'")
        from comprisk._binning import apply_bins
        from comprisk._hist_tree import predict_tree_hist as predict_fn

        X_ready = apply_bins(X_train, bin_edges)  # per element, so row order is free
    elif forest.mode == "reference":
        from comprisk._tree import predict_tree as predict_fn

        X_ready = X_train
    else:
        raise ValueError(f"unknown mode {forest.mode!r}")

    def tree_inputs():
        for t, tree in enumerate(forest.trees_):
            oob = forest.oob_indices_[t]
            if len(oob) == 0:
                continue
            X_input = X_ready[oob]
            if feature is not None:
                rng_tf = np.random.RandomState(int(feature_seeds[t]))
                perm = rng_tf.permutation(len(oob))
                X_input = X_input.copy()
                X_input[:, feature] = X_ready[oob][perm, feature]
            yield tree, oob, X_input

    return _mean_integrated_risk(tree_inputs, X_train.shape[0], causes, time_grid, predict_fn)


def _compute_importance_oob_impl(
    forest,
    *,
    causes: list[int],
    random_state: int | None,
    n_jobs: int | None,
) -> pd.DataFrame:
    """Out-of-bag permutation VIMP scored with Uno IPCW concordance.

    Algorithm (Breiman 2001; Ishwaran 2008; Ishwaran 2014):

    1. Build the unpermuted ensemble OOB mortality for each cause and record
       the Uno IPCW C-index on retained rows. This is the reference score.
    2. For each feature, permute that feature inside every tree's OOB block
       (with a deterministic per-(tree, feature) seed), accumulate the
       ensemble OOB mortality, score with Uno IPCW, and record
       ``vimp = ref_C - perm_C``.
    3. Compose the per-cause vectors with ``forest._cause_weights_arr`` to
       get the composite column.

    The deterministic seed matrix is drawn upfront from ``random_state`` so
    the result is invariant to ``n_jobs``. Per-feature work is parallelised
    with a thread pool because the inner predict layer is itself joblib-
    parallel; nesting two process pools would oversubscribe the machine.
    """
    # OOB scoring needs an out-of-bag set per tree.
    if not getattr(forest, "_oob_available_", False):
        raise ValueError(f"OOB importance scoring needs {_OOB_REQUIREMENT}")
    X_train = _oob_training_data(forest)
    cached_y = forest._y_train_oob_
    time_train = cached_y["time"]
    event_train = cached_y["event"]
    n_causes = len(causes)
    n_trees = len(forest.trees_)
    n_features = X_train.shape[1]

    bin_edges = getattr(forest, "bin_edges_", None)
    if forest.mode == "default":
        time_grid = np.asarray(forest.time_grid_, dtype=np.float64)
    else:
        time_grid = np.asarray(forest.unique_times_, dtype=np.float64)

    # Reference (unpermuted) OOB pass: aggregate per-tree mortality across
    # the trees where each training sample is OOB, then normalise.
    pred_ref, n_ref = _ensemble_oob_predictions(forest, X_train, causes, bin_edges, time_grid)
    has_ref = n_ref > 0
    if not has_ref.any():
        raise RuntimeError("no out-of-bag samples produced; cannot compute OOB VIMP")
    c_baseline = np.empty(n_causes, dtype=np.float64)
    for ci, cause_k in enumerate(causes):
        c_baseline[ci] = concordance_index_uno_cr(
            event_train[has_ref],
            time_train[has_ref],
            pred_ref[ci, has_ref],
            cause=cause_k,
        )

    # Per-feature permutation pass. Seeds are materialised once so the
    # outer parallel loop is order-independent.
    tree_perm_seeds = _derive_perm_seeds(random_state, n_trees, n_features)
    effective_n_jobs = forest.n_jobs if n_jobs is None else n_jobs

    def per_feature_delta(f_idx: int) -> np.ndarray:
        pred_perm, n_perm = _ensemble_oob_predictions(
            forest,
            X_train,
            causes,
            bin_edges,
            time_grid,
            feature=f_idx,
            feature_seeds=tree_perm_seeds[:, f_idx],
        )
        has_perm = n_perm > 0
        out_f = np.full(n_causes, np.nan, dtype=np.float64)
        if not has_perm.any():
            return out_f
        for ci, cause_k in enumerate(causes):
            c_after = concordance_index_uno_cr(
                event_train[has_perm],
                time_train[has_perm],
                pred_perm[ci, has_perm],
                cause=cause_k,
            )
            out_f[ci] = c_baseline[ci] - c_after
        return out_f

    vimp_per_feature = Parallel(n_jobs=effective_n_jobs, prefer="threads")(
        delayed(per_feature_delta)(f_idx) for f_idx in range(n_features)
    )
    vimp_matrix = np.stack(vimp_per_feature, axis=0)  # shape (n_features, n_causes)

    per_cause_dict = {causes[ci]: vimp_matrix[:, ci] for ci in range(n_causes)}
    composite_vec = _weighted_mean(per_cause_dict, weights=forest._cause_weights_arr)
    feat_names = forest._importance_feature_names()
    return _assemble_df(feat_names, per_cause_dict, composite_vec)
