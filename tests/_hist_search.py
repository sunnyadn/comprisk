"""Histogram-search helpers for tests."""

import numpy as np

from comprisk._hist_splits import (
    _feature_candidates,
    _node_histograms,
    find_best_split_hist_batched,
    resolve_histogram_split,
)


def make_binned_data(n=60, p=3, n_bins=8, seed=42):
    """Random binned covariates, time indices and events as keyword arguments."""
    from comprisk._binning import apply_bins, fit_bin_edges

    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, size=(n, p))
    time = rng.uniform(1.0, 10.0, n)
    event = rng.integers(0, 3, n).astype(np.int64)
    event[0] = 1
    event[1] = 2
    grid = np.unique(time)
    return {
        "X_binned": apply_bins(X, fit_bin_edges(X, n_bins=n_bins)),
        "t_idx": np.searchsorted(grid, time).astype(np.int32),
        "event": event,
        "n_bins": n_bins,
        "n_causes": 2,
        "n_time_bins": len(grid),
    }


def scan_feature(event_hist, at_risk, n_bin, min_samples_leaf, mask, rule, cause):
    """One feature's best cut as the GPU scan kernel reports it: ``(bin, stat,
    lo, hi, nonzero, others_hi)``, where ``others_hi`` bounds every other cut."""
    best = (-1, 0.0, 0.0, 0.0, False)
    others_hi = 0.0
    found = _feature_candidates(event_hist, at_risk, n_bin, min_samples_leaf, mask, rule, cause)
    for cut in zip(*found, strict=True):
        if cut[1] > best[1]:
            best, cut = cut, best
        others_hi = max(others_hi, cut[3])
    return (*best, others_hi)


def batched_search(
    X_binned, t_idx, event, n_bins, n_causes, n_time_bins, min_samples_leaf, rule, cause, mask=None
):
    """``(feature, bin, stat)`` of the kernel the trees use."""
    if mask is None:
        mask = np.ones((X_binned.shape[1], n_bins - 1), dtype=np.bool_)
    return find_best_split_hist_batched(
        X_binned,
        t_idx,
        event,
        n_bins,
        n_causes,
        n_time_bins,
        min_samples_leaf,
        rule,
        cause,
        mask,
    )


def exact_search(
    X_binned, t_idx, event, n_bins, n_causes, n_time_bins, min_samples_leaf, rule, cause
):
    """The same choice made exactly over every cut, as for an undecided node."""
    hists = _node_histograms(X_binned, t_idx, event, n_bins, n_causes, n_time_bins)
    mask = np.ones((X_binned.shape[1], n_bins - 1), dtype=np.bool_)
    return resolve_histogram_split(*hists, mask, min_samples_leaf, rule, cause)
