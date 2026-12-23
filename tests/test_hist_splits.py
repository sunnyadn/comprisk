"""Tests for the numba histogram and per-feature split kernels."""

import numpy as np

from comprisk._binning import apply_bins, fit_bin_edges
from comprisk._hist_splits import _node_histograms
from tests._hist_search import scan_feature


def _best_split_in_feature(
    event_hist, at_risk_hist, samples_per_bin, min_samples_leaf, candidate_mask
):
    return scan_feature(
        event_hist, at_risk_hist, samples_per_bin, min_samples_leaf, candidate_mask, 0, 1
    )[:2]


def _best_split_in_feature_lr(
    event_hist, at_risk_hist, samples_per_bin, min_samples_leaf, cause, candidate_mask
):
    return scan_feature(
        event_hist, at_risk_hist, samples_per_bin, min_samples_leaf, candidate_mask, 1, cause
    )[:2]


def test_node_histograms_counts_events_per_cause_per_time_bin():
    # Two samples in feature-0/bin-0, times (0, 1), events (1, 2)
    bin_idx = np.array([[0], [0]], dtype=np.uint8)
    t_idx = np.array([0, 1], dtype=np.int32)
    ev = np.array([1, 2], dtype=np.int64)
    ev_hist, _, _ = _node_histograms(bin_idx, t_idx, ev, n_bins=2, n_causes=2, n_time_bins=2)
    # feature 0, bin 0: cause 1 at t=0, cause 2 at t=1
    assert ev_hist[0, 0, 0, 0] == 1  # cause 1 at t=0
    assert ev_hist[0, 0, 1, 1] == 1  # cause 2 at t=1
    # No other cells filled
    assert ev_hist.sum() == 2


def test_node_histograms_at_risk_is_reverse_cumsum():
    # 3 samples all in feature-0/bin-0 with times 0, 1, 2
    bin_idx = np.array([[0], [0], [0]], dtype=np.uint8)
    t_idx = np.array([0, 1, 2], dtype=np.int32)
    ev = np.array([0, 0, 0], dtype=np.int64)
    _, ar_hist, _ = _node_histograms(bin_idx, t_idx, ev, n_bins=2, n_causes=1, n_time_bins=3)
    # at_risk[t] = count with time_index >= t
    # at bin 0: 3 at t=0, 2 at t=1, 1 at t=2
    np.testing.assert_array_equal(ar_hist[0, 0], [3, 2, 1])


def test_node_histograms_ignores_censored_in_event_hist():
    bin_idx = np.array([[0], [0]], dtype=np.uint8)
    t_idx = np.array([0, 0], dtype=np.int32)
    ev = np.array([0, 0], dtype=np.int64)  # both censored
    ev_hist, ar_hist, _ = _node_histograms(bin_idx, t_idx, ev, n_bins=2, n_causes=1, n_time_bins=1)
    assert ev_hist.sum() == 0
    assert ar_hist[0, 0, 0] == 2  # both at risk at t=0


def test_best_split_in_feature_no_valid_split_when_all_one_bin():
    # All samples in bin 0 ⇒ every candidate cut leaves the right side empty.
    # Rejection should come from the min_samples_leaf check on the right side,
    # not from zero variance — so include real events in bin 0.
    n_bins, n_causes, n_time_bins = 2, 1, 2
    ev_hist = np.zeros((n_bins, n_causes, n_time_bins), dtype=np.uint32)
    ar_hist = np.zeros((n_bins, n_time_bins), dtype=np.uint32)
    ev_hist[0, 0, 0] = 3  # 3 cause-1 events at t=0, all in bin 0
    ar_hist[0, 0] = 5  # 5 at risk at t=0 in bin 0
    ar_hist[0, 1] = 2  # 2 at risk at t=1 in bin 0
    # bin 1 is empty: ar_hist[1, :] = 0
    all_true = np.ones(n_bins - 1, dtype=np.bool_)
    best_bin, best_stat = _best_split_in_feature(
        ev_hist, ar_hist, samples_per_bin=ar_hist[:, 0], min_samples_leaf=1, candidate_mask=all_true
    )
    assert best_bin == -1  # right side has 0 samples < 1 ⇒ no valid split
    assert best_stat == 0.0


def test_best_split_in_feature_picks_separating_bin():
    # 2 samples per bin, events at differing times by bin ⇒ clean split at bin 0
    # bin 0: 2 at risk at t=0, both cause 1 at t=0
    # bin 1: 2 at risk at t=0, 2 at risk at t=1, both cause 1 at t=1
    n_bins, n_causes, n_time_bins = 2, 1, 2
    ev_hist = np.zeros((n_bins, n_causes, n_time_bins), dtype=np.uint32)
    ar_hist = np.zeros((n_bins, n_time_bins), dtype=np.uint32)
    ev_hist[0, 0, 0] = 2  # bin 0 has 2 cause-1 events at t=0
    ar_hist[0, 0] = 2
    ev_hist[1, 0, 1] = 2  # bin 1 has 2 cause-1 events at t=1
    ar_hist[1, 0] = 2
    ar_hist[1, 1] = 2
    all_true = np.ones(n_bins - 1, dtype=np.bool_)
    best_bin, best_stat = _best_split_in_feature(
        ev_hist, ar_hist, samples_per_bin=ar_hist[:, 0], min_samples_leaf=1, candidate_mask=all_true
    )
    # Only candidate split at bin 0 (left = bin <= 0 ⇒ 2 samples)
    assert best_bin == 0
    assert best_stat > 0.0


def test_best_split_in_feature_enforces_min_samples_leaf():
    # 2 bins, 1 sample each -> candidate split leaves 1 each side; reject at ms_leaf=2
    n_bins, n_causes, n_time_bins = 2, 1, 1
    ev_hist = np.zeros((n_bins, n_causes, n_time_bins), dtype=np.uint32)
    ar_hist = np.zeros((n_bins, n_time_bins), dtype=np.uint32)
    ar_hist[0, 0] = 1
    ar_hist[1, 0] = 1
    all_true = np.ones(n_bins - 1, dtype=np.bool_)
    best_bin, _ = _best_split_in_feature(
        ev_hist, ar_hist, samples_per_bin=ar_hist[:, 0], min_samples_leaf=2, candidate_mask=all_true
    )
    assert best_bin == -1


def test_best_split_in_feature_lr_single_cause_matches_reference():
    """Histogram logrank kernel agrees with reference cause_specific_log_rank_statistic."""
    from comprisk._splits import bin_times, cause_specific_log_rank_statistic

    rng = np.random.default_rng(0)
    n = 50
    X = rng.standard_normal((n, 1))
    time = rng.uniform(0.1, 5.0, size=n)
    event = rng.integers(0, 3, size=n).astype(np.int64)  # codes 0,1,2

    edges = fit_bin_edges(X, n_bins=32)
    X_binned = apply_bins(X, edges).astype(np.uint8)
    # Use ALL unique times (including censored) so the histogram at-risk equals
    # the reference reverse-cumsum exactly — event-only grids omit censored
    # subjects and cause staggered-censoring approximation error.
    grid = np.unique(time)
    t_idx = np.searchsorted(grid, time, side="left").astype(np.int32)

    event_hist, at_risk, n_bin = _node_histograms(X_binned, t_idx, event, 32, 2, len(grid))
    all_true = np.ones(32 - 1, dtype=np.bool_)
    best_bin, best_stat = _best_split_in_feature_lr(
        event_hist[0], at_risk[0], n_bin[0], min_samples_leaf=2, cause=1, candidate_mask=all_true
    )
    assert best_bin >= 0

    # Reference: enumerate midpoints on original X, pick argmax of cause_specific_log_rank_statistic
    tb = bin_times(time, event)
    uniq = np.sort(np.unique(X[:, 0]))
    mids = (uniq[:-1] + uniq[1:]) / 2.0
    ref_best = -1.0
    for m in mids:
        left = X[:, 0] <= m
        if left.sum() < 2 or (~left).sum() < 2:
            continue
        s = cause_specific_log_rank_statistic(tb, left, cause=1)
        if s > ref_best:
            ref_best = s
    assert np.isclose(best_stat, ref_best, rtol=1e-5, atol=1e-8)


def test_best_split_in_feature_respects_candidate_mask():
    """With a mask that excludes the optimal split, kernel picks the best allowed one."""
    n_bins, n_causes, n_time_bins = 4, 2, 3
    event_hist = np.zeros((n_bins, n_causes, n_time_bins), dtype=np.uint32)
    at_risk_hist = np.zeros((n_bins, n_time_bins), dtype=np.uint32)

    # Cause-1 events concentrated in bin 0 at t=0 (5 events), bin 3 otherwise
    event_hist[0, 0, 0] = 5
    event_hist[3, 0, 2] = 5
    # 10 samples per bin, all starting at t=0
    for b in range(n_bins):
        at_risk_hist[b, :] = 10

    all_true = np.ones(n_bins - 1, dtype=np.bool_)
    best_bin_all, best_stat_all = _best_split_in_feature(
        event_hist,
        at_risk_hist,
        samples_per_bin=at_risk_hist[:, 0],
        min_samples_leaf=1,
        candidate_mask=all_true,
    )

    # Mask out the top-scoring boundary; result should change
    mask = all_true.copy()
    mask[best_bin_all] = False
    best_bin_masked, best_stat_masked = _best_split_in_feature(
        event_hist,
        at_risk_hist,
        samples_per_bin=at_risk_hist[:, 0],
        min_samples_leaf=1,
        candidate_mask=mask,
    )
    assert best_bin_masked != best_bin_all
    assert best_stat_masked <= best_stat_all + 1e-12


def test_best_split_in_feature_lr_respects_candidate_mask():
    """logrank (cause-specific) kernel honours the same mask convention."""
    n_bins, n_causes, n_time_bins = 4, 2, 3
    event_hist = np.zeros((n_bins, n_causes, n_time_bins), dtype=np.uint32)
    at_risk_hist = np.zeros((n_bins, n_time_bins), dtype=np.uint32)
    event_hist[0, 0, 0] = 5
    event_hist[3, 0, 2] = 5
    for b in range(n_bins):
        at_risk_hist[b, :] = 10

    all_true = np.ones(n_bins - 1, dtype=np.bool_)
    best_bin_all, best_stat_all = _best_split_in_feature_lr(
        event_hist,
        at_risk_hist,
        samples_per_bin=at_risk_hist[:, 0],
        min_samples_leaf=1,
        cause=1,
        candidate_mask=all_true,
    )
    mask = all_true.copy()
    mask[best_bin_all] = False
    best_bin_masked, best_stat_masked = _best_split_in_feature_lr(
        event_hist,
        at_risk_hist,
        samples_per_bin=at_risk_hist[:, 0],
        min_samples_leaf=1,
        cause=1,
        candidate_mask=mask,
    )
    assert best_bin_masked != best_bin_all
    assert best_stat_masked <= best_stat_all + 1e-12
