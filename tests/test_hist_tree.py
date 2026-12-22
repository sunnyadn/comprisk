"""Tests for histogram-mode trees: node dataclass, leaf counts, predict."""

import numpy as np

from comprisk._hist_tree import (
    HistTreeNode,
    _leaf_counts,
    _make_leaf,
    predict_tree_hist,
    predict_tree_hist_chf,
)


def test_leaf_counts_shapes_and_dtypes():
    t_idx = np.array([0, 1, 0, 2], dtype=np.int32)
    ev = np.array([1, 2, 0, 1], dtype=np.int64)
    event_counts, at_risk = _leaf_counts(t_idx, ev, n_causes=2, n_time_bins=3)
    assert event_counts.shape == (2, 3)
    assert event_counts.dtype == np.uint32
    assert at_risk.shape == (3,)
    assert at_risk.dtype == np.uint32
    # Event counts
    assert event_counts[0, 0] == 1  # cause 1 at t=0
    assert event_counts[1, 1] == 1  # cause 2 at t=1
    assert event_counts[0, 2] == 1  # cause 1 at t=2
    assert event_counts[0].sum() == 2
    assert event_counts[1].sum() == 1
    # Samples at times: t=0: 2, t=1: 1, t=2: 1 => reverse cumsum = (4, 2, 1)
    np.testing.assert_array_equal(at_risk, [4, 2, 1])


def test_leaf_cif_from_counts_matches_aalen_johansen():
    from comprisk._estimators import aalen_johansen, aalen_johansen_from_counts

    t_idx = np.array([0, 1, 1, 2], dtype=np.int32)
    ev = np.array([1, 2, 1, 0], dtype=np.int64)
    event_counts, at_risk = _leaf_counts(t_idx, ev, n_causes=2, n_time_bins=3)
    cif_hist = aalen_johansen_from_counts(event_counts, at_risk, n_causes=2)

    time = np.array([0.0, 1.0, 1.0, 2.0])
    event = np.array([1, 2, 1, 0])
    unique_times = np.array([0.0, 1.0, 2.0])
    cif_ref = aalen_johansen(time, event, unique_times, n_causes=2)

    np.testing.assert_allclose(cif_hist, cif_ref, atol=1e-10)


def test_predict_tree_hist_returns_leaf_cif():
    # Bin 0: five events at t=0. Bin 1: five subjects censored at t=1.
    tree = HistTreeNode(feature=0, bin_idx=0)
    tree.left = _make_leaf(np.zeros(5, dtype=np.int32), np.ones(5, dtype=np.int64), 1, 2)
    tree.right = _make_leaf(np.ones(5, dtype=np.int32), np.zeros(5, dtype=np.int64), 1, 2)
    preds = predict_tree_hist(tree, np.array([[0], [1]], dtype=np.uint8))
    np.testing.assert_array_equal(preds, [[[1.0, 1.0]], [[0.0, 0.0]]])


def test_predict_tree_hist_caches_flat_tree():
    X_binned = np.array([[0], [1]], dtype=np.uint8)
    tree = _make_leaf(np.array([0, 1], dtype=np.int32), np.array([1, 0], dtype=np.int64), 1, 2)
    predict_tree_hist(tree, X_binned)
    flat_first = tree._flat
    assert flat_first is not None
    predict_tree_hist(tree, X_binned)
    assert tree._flat is flat_first  # cache reused, not rebuilt


def test_predict_tree_hist_chf_single_leaf():
    """A single-leaf tree's CHF is nelson_aalen_from_counts of the leaf."""
    from comprisk._estimators import nelson_aalen_from_counts

    t_idx = np.array([0, 1, 2, 1], dtype=np.int32)
    tree = _make_leaf(t_idx, np.array([1, 2, 1, 0], dtype=np.int64), 2, 3)
    chf_pred = predict_tree_hist_chf(tree, np.array([[0], [1], [0], [1]], dtype=np.uint8))
    chf_expected = nelson_aalen_from_counts(tree.event_counts_dense, tree.at_risk_dense, n_causes=2)

    assert chf_pred.shape == (4, 2, 3)
    for i in range(4):
        np.testing.assert_allclose(chf_pred[i], chf_expected, atol=1e-12)


def test_predict_tree_hist_chf_caches_flat_tree():
    X_binned = np.array([[0], [1]], dtype=np.uint8)
    tree = _make_leaf(np.array([0, 1], dtype=np.int32), np.array([1, 0], dtype=np.int64), 1, 2)
    # Lazy initial state
    assert tree._chf is None
    assert tree._flat_chf is None

    predict_tree_hist_chf(tree, X_binned)
    flat_first = tree._flat_chf
    assert flat_first is not None
    assert tree._chf is not None  # materialized on first predict

    predict_tree_hist_chf(tree, X_binned)
    assert tree._flat_chf is flat_first  # cache reused, not rebuilt
