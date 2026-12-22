"""Tests for midpoint bin edges, bin assignment, and inverse lookup."""

import numpy as np
import pytest

from comprisk._binning import apply_bins, fit_bin_edges, value_edges


def test_fit_bin_edges_midpoints_when_few_unique_values():
    X = np.array([[1.0], [2.0], [3.0]])
    edges = fit_bin_edges(X, n_bins=256)
    assert len(edges) == 1
    np.testing.assert_array_equal(edges[0], [1.5, 2.5])  # midpoints of [1,2,3]


def test_fit_bin_edges_quantile_when_many_unique_values():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(1000, 1))
    edges = fit_bin_edges(X, n_bins=256)
    assert edges[0].shape == (255,)  # n_bins - 1 interior cutpoints
    assert np.all(np.diff(edges[0]) > 0)
    # All interior — strictly greater than min, strictly less than max
    assert edges[0][0] > X.min()
    assert edges[0][-1] < X.max()


def test_fit_bin_edges_multiple_features():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    edges = fit_bin_edges(X, n_bins=256)
    assert len(edges) == 2
    np.testing.assert_array_equal(edges[0], [1.5, 2.5])
    np.testing.assert_array_equal(edges[1], [15.0, 25.0])


def test_fit_bin_edges_rejects_n_bins_over_256():
    X = np.array([[1.0], [2.0]])
    with pytest.raises(ValueError, match="n_bins"):
        fit_bin_edges(X, n_bins=257)


def test_fit_bin_edges_rejects_n_bins_below_2():
    X = np.array([[1.0], [2.0]])
    with pytest.raises(ValueError, match="n_bins"):
        fit_bin_edges(X, n_bins=1)


def test_apply_bins_maps_to_uint8():
    # Midpoint edges [1.5, 2.5, 3.5]; 4 bins: <1.5, [1.5,2.5), [2.5,3.5), [3.5,∞)
    edges = [np.array([1.5, 2.5, 3.5])]
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    bins = apply_bins(X, edges)
    assert bins.dtype == np.uint8
    assert bins.shape == (4, 1)
    np.testing.assert_array_equal(bins, np.array([[0], [1], [2], [3]], dtype=np.uint8))


def test_apply_bins_monotonic_per_column():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(200, 1))
    uniq = np.unique(X[:, 0])
    # 10 equal-spaced interior cutpoints
    edges = [np.quantile(uniq, np.linspace(0.0, 1.0, 11)[1:-1])]
    bins = apply_bins(X, edges)
    order = np.argsort(X[:, 0])
    sorted_bins = bins[order, 0]
    assert np.all(np.diff(sorted_bins.astype(np.int64)) >= 0)


def test_apply_bins_clips_values_above_training_range():
    edges = [np.array([1.5, 2.5])]  # 3 bins
    X = np.array([[5.0]])
    bins = apply_bins(X, edges)
    assert bins[0, 0] == 2  # last bin (3 - 1)


def test_apply_bins_clips_values_below_training_range():
    edges = [np.array([1.5, 2.5])]  # 3 bins
    X = np.array([[0.0]])
    bins = apply_bins(X, edges)
    assert bins[0, 0] == 0


def test_apply_bins_multiple_features():
    edges = [np.array([0.5]), np.array([15.0])]  # 2 bins each
    X = np.array([[0.0, 10.0], [1.0, 20.0]])
    bins = apply_bins(X, edges)
    np.testing.assert_array_equal(bins, np.array([[0, 0], [1, 1]], dtype=np.uint8))


def test_every_value_keeps_its_own_bin_without_a_bin_limit():
    values = np.random.default_rng(0).permutation(1000).astype(float)
    X = np.column_stack([values, values % 3])
    edges = value_edges(X)
    bins = apply_bins(X, edges)
    assert bins.dtype == np.int32
    np.testing.assert_array_equal(bins, X)
    # 256 distinct values still fit uint8.
    few = values[values < 256].reshape(-1, 1)
    assert apply_bins(few, value_edges(few)).dtype == np.uint8


def test_apply_bins_accepts_single_bin_feature():
    # Constant-feature column: edges is empty, producing 1 bin.
    # All samples should map to bin 0; no error.
    edges = [np.array([], dtype=np.float64)]
    X = np.array([[5.0], [5.0], [5.0]])
    bins = apply_bins(X, edges)
    assert bins.dtype == np.uint8
    assert bins.shape == (3, 1)
    np.testing.assert_array_equal(bins, np.zeros((3, 1), dtype=np.uint8))


def test_value_edges_send_a_new_value_with_the_next_training_value():
    X = np.array([[1.0], [2.0], [5.0]])
    new = np.array([[0.0], [1.0], [np.nextafter(1.0, 2.0)], [2.0], [2.1], [4.9], [5.0], [9.0]])
    assert apply_bins(new, value_edges(X)).ravel().tolist() == [0, 0, 1, 1, 2, 2, 2, 2]
