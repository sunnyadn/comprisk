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

from comprisk._estimators import scale_by_power_of_two, two_product, two_sum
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
        all_w = all_w[[k - 1 for k in sorted_causes]]
        w = scale_by_power_of_two(all_w)
        total = float(w.sum())
        if total <= 0:
            raise ValueError(f"cause_weights must sum to a positive value; got sum={total}")
        w = w / total
        # The importance of a cause with weight 0 can be undefined. A weight
        # that only rounds to 0 keeps its cause.
        w, stacked = w[all_w != 0], stacked[all_w != 0]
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
    ``estimator.predict_risk`` evaluates the trees in this process, and
    sklearn's process pool would copy the forest to every worker. Running
    serially also keeps the result independent of ``n_jobs``, which the test
    suite checks.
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


def _integrated_leaf_flat(tree, time_grid: np.ndarray):
    """The tree with each leaf's table replaced by its exact integrated CIF
    in two parts, shape ``(n_leaves, n_causes, 2)`` (see
    :func:`~comprisk._estimators.integrated_cif_exact_leaves`). A tree saved
    without counts has only its CIF table: that is integrated in floating
    point, and the second part is 0."""
    from comprisk._estimators import integrated_cif_exact_leaves
    from comprisk._hist_tree import HistTreeNode
    from comprisk._tree_flat import FlatTree, flatten_tree, leaves_in_order

    cached = getattr(tree, "_flat_icif", None)
    if cached is not None:
        return cached
    if isinstance(tree, FlatTree):
        if tree.leaf_event_counts is None or tree.leaf_at_risk is None:
            value = _left_riemann(tree.leaf_table, time_grid)
            table = np.stack([value, np.zeros_like(value)], axis=-1)
        else:
            table = integrated_cif_exact_leaves(
                tree.leaf_event_counts, tree.leaf_at_risk, time_grid, parts=True
            )
        tree._flat_icif = dataclasses.replace(tree, leaf_table=table)
        return tree._flat_icif
    if isinstance(tree, HistTreeNode):
        split_value, split_dtype = (lambda n: n.bin_idx), np.int64
    else:
        split_value, split_dtype = (lambda n: n.threshold), np.float64
    # Fill every leaf's table before flattening: flatten_tree caches its result,
    # so no reader can see a tree with unfilled tables.
    pairs = [_node_counts(n) for n in leaves_in_order(tree)]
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


def _node_counts(node):
    """Event and at-risk counts of a leaf node. Not through a HistTreeNode's
    dense properties, which would keep both arrays on every leaf."""
    from comprisk._hist_tree import HistTreeNode
    from comprisk._sparse_leaves import to_dense_at_risk, to_dense_event_counts

    if isinstance(node, HistTreeNode):
        return (
            to_dense_event_counts(node.event_counts_sparse, node._n_causes, node._n_time_bins),
            to_dense_at_risk(node.at_risk_sparse, node._n_time_bins),
        )
    return node.event_counts, node.at_risk


def _leaf_counts(tree, leaf: int):
    """Event and at-risk counts of a tree's leaf, numbered as in its flat form."""
    from comprisk._tree_flat import FlatTree, leaves_in_order

    if isinstance(tree, FlatTree):
        if tree.leaf_event_counts is None or tree.leaf_at_risk is None:
            return None, None
        return tree.leaf_event_counts[leaf], tree.leaf_at_risk[leaf]
    return _node_counts(leaves_in_order(tree)[leaf])


def _leaf_exact(tree, leaf: int, time_grid) -> list:
    """Integrated CIF of each cause for one leaf, as fractions."""
    from fractions import Fraction

    from comprisk._estimators import integrated_cif_exact_fractions

    counts = _leaf_counts(tree, leaf)
    if counts[0] is None:  # its float values are all there is
        table = _integrated_leaf_flat(tree, time_grid).leaf_table
        return [Fraction(float(x)) for x in table[leaf, :, 0]]
    return integrated_cif_exact_fractions(*counts, time_grid)


def _fast_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def _dd_add(xh, xl, yh, yl):
    """Double-double sum, relative error below 4 * 2**-106 (Joldes, Muller
    and Popescu 2017, Algorithm 6)."""
    sh, sl = two_sum(xh, yh)
    th, tl = two_sum(xl, yl)
    vh, vl = _fast_two_sum(sh, sl + th)
    return _fast_two_sum(vh, tl + vl)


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
        p, pe = two_product(c, t)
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


def _mean_integrated_risk(tree_inputs, n_rows: int, causes, time_grid):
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

    from comprisk._tree_flat import predict_leaf_indices

    cols = [c - 1 for c in causes]
    hi = np.zeros((len(cols), n_rows))
    lo = np.zeros((len(cols), n_rows))
    nonzero = np.zeros((len(cols), n_rows), dtype=np.int64)
    count = np.zeros(n_rows, dtype=np.int64)

    for tree, rows, X_rows in tree_inputs():
        flat = _integrated_leaf_flat(tree, time_grid)
        table = flat.leaf_table[predict_leaf_indices(flat, X_rows)][:, cols, :]
        h, low = table[..., 0].T, table[..., 1].T
        hi[:, rows], lo[:, rows] = _dd_add(hi[:, rows], lo[:, rows], h, low)
        nonzero[:, rows] += h != 0
        count[rows] += 1
    with np.errstate(under="ignore"):  # the bounds of tiny values may round to 0
        mean, unsure = _round_mean(hi, lo, count, nonzero)
    need = np.flatnonzero(unsure.any(axis=0))
    if need.size:
        exact = {int(r): [Fraction(0)] * len(cols) for r in need}
        for tree, rows, X_rows in tree_inputs():
            rows = np.arange(n_rows)[rows]
            pick = np.flatnonzero(np.isin(rows, need))
            if pick.size == 0:
                continue
            leaf = predict_leaf_indices(_integrated_leaf_flat(tree, time_grid), X_rows[pick])
            for j, r in zip(leaf.tolist(), rows[pick].tolist(), strict=True):
                every = _leaf_exact(tree, j, time_grid)
                exact[r] = [a + every[c] for a, c in zip(exact[r], cols, strict=True)]
        for r, sums in exact.items():
            for k, total in enumerate(sums):
                if unsure[k, r]:
                    mean[k, r] = float(total / count[r])
    mean[:, count == 0] = np.nan
    return mean, count


def _tree_inputs(X, mode: str, bin_edges) -> np.ndarray:
    """``X`` as the trees of ``mode`` take it: binned in default mode."""
    X = np.asarray(X, dtype=np.float64)
    if mode == "reference":
        return X
    if mode != "default":
        raise ValueError(f"unknown mode {mode!r}")
    if bin_edges is None:
        raise ValueError("bin_edges required for mode='default'")
    from comprisk._binning import apply_bins

    return apply_bins(X, bin_edges)


def _predict_tree_mortality(
    tree,
    X,
    *,
    cause: int,
    mode: str,
    bin_edges,
    time_grid: np.ndarray,
) -> np.ndarray:
    """Single-tree integrated CIF "mortality" for one cause.

    For ``mode="default"`` the input is binned with ``bin_edges`` before
    being walked through the histogram tree; for ``mode="reference"`` the
    raw float matrix is walked through the reference tree.
    """
    from comprisk._tree_flat import predict_with_flat

    flat = _integrated_leaf_flat(tree, time_grid)
    return predict_with_flat(flat, _tree_inputs(X, mode, bin_edges))[:, cause - 1, 0]


def _oob_inputs(forest) -> np.ndarray:
    """The forest's training rows as its trees take them."""
    return _tree_inputs(
        _oob_training_data(forest), forest.mode, getattr(forest, "bin_edges_", None)
    )


def _ensemble_oob_predictions(
    forest,
    X_ready: np.ndarray,
    causes: list[int],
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
    X_ready
        The training rows as the trees take them (:func:`_oob_inputs`).
    causes
        Causes to score, in output order.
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

    def tree_inputs():
        for t, tree in enumerate(forest.trees_):
            oob = forest.oob_indices_[t]
            if len(oob) == 0:
                continue
            X_input = X_ready[oob]  # a copy
            if feature is not None:
                rng_tf = np.random.RandomState(int(feature_seeds[t]))
                X_input[:, feature] = X_input[rng_tf.permutation(len(oob)), feature]
            yield tree, oob, X_input

    return _mean_integrated_risk(tree_inputs, len(X_ready), causes, forest.unique_times_)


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
    X_ready = _oob_inputs(forest)
    cached_y = forest._y_train_oob_
    time_train = cached_y["time"]
    event_train = cached_y["event"]
    n_causes = len(causes)
    n_trees = len(forest.trees_)
    n_features = X_ready.shape[1]

    # Reference (unpermuted) OOB pass: aggregate per-tree mortality across
    # the trees where each training sample is OOB, then normalise.
    pred_ref, n_ref = _ensemble_oob_predictions(forest, X_ready, causes)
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
            X_ready,
            causes,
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
