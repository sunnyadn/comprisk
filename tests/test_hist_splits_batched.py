"""The across-feature split kernel against the exact choice, and its edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from tests._hist_search import batched_search, exact_search


def _make_inputs(seed: int, n: int = 2000, mtry: int = 6):
    rng = np.random.default_rng(seed)
    n_bins = 32
    n_causes = 2
    n_time_bins = 50
    X_binned = rng.integers(0, n_bins, size=(n, mtry), dtype=np.uint8)
    t_idx = rng.integers(0, n_time_bins, size=n, dtype=np.int32)
    event = rng.integers(0, 3, size=n, dtype=np.int64)
    return X_binned, t_idx, event, n_bins, n_causes, n_time_bins


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("rule,cause", [(0, 1), (1, 1), (1, 2)])
def test_batched_matches_exact_choice(seed, rule, cause):
    inputs = _make_inputs(seed)
    f, b, stat = batched_search(*inputs, 5, rule, cause)
    f_exact, b_exact, stat_exact = exact_search(*inputs, 5, rule, cause)
    assert (f, b) == (f_exact, b_exact)
    assert (stat == 0.0) == (stat_exact == 0.0)
    assert stat == pytest.approx(stat_exact, rel=1e-8, abs=0.0)


def test_batched_picks_the_separating_feature():
    # Feature 1 separates the events (cause 1 at time 0) from the censored rows.
    X_binned = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8)
    t_idx = np.array([0, 1, 0, 1], dtype=np.int32)
    event = np.array([1, 0, 1, 0], dtype=np.int64)
    f, b, stat = batched_search(X_binned, t_idx, event, 2, 1, 2, 1, 0, 1)
    assert (f, b) == (1, 0)
    assert stat > 0.0


def test_batched_without_a_second_bin_returns_minus_one():
    X_binned = np.zeros((4, 2), dtype=np.uint8)
    t_idx = np.zeros(4, dtype=np.int32)
    event = np.array([1, 1, 0, 0], dtype=np.int64)
    assert batched_search(X_binned, t_idx, event, 2, 1, 1, 1, 0, 1) == (-1, 0, 0.0)


def test_batched_degenerate_variance_returns_minus_one() -> None:
    """All events at a single time → no valid split → feature -1."""
    rng = np.random.default_rng(42)
    n, mtry, n_bins, n_causes, n_time_bins = 200, 4, 16, 2, 20
    X_binned = rng.integers(0, n_bins, size=(n, mtry), dtype=np.uint8)
    event = np.full(n, 1, dtype=np.int64)
    t_idx = np.full(n, 5, dtype=np.int32)  # all at one time → variance is 0
    f, _b, s = batched_search(X_binned, t_idx, event, n_bins, n_causes, n_time_bins, 5, 0, 1)
    assert f == -1, f"expected -1 (no valid split); got {f}"
    assert np.isfinite(s), f"stat must be finite even when no split found; got {s}"


def test_batched_all_false_mask_returns_minus_one() -> None:
    inputs = _make_inputs(7)
    mask = np.zeros((inputs[0].shape[1], inputs[3] - 1), dtype=np.bool_)
    assert batched_search(*inputs, 5, 0, 1, mask)[0] == -1


@pytest.mark.parametrize("search", [batched_search, exact_search])
@pytest.mark.parametrize("rule", [0, 1])
def test_min_samples_leaf_counts_subjects_censored_before_first_grid_time(search, rule):
    """A subject censored before the first grid time (t_idx = -1) is at risk
    nowhere but is still in the node, so it counts toward min_samples_leaf on
    the side it falls. Bin 0: three such subjects and one early event. Bin 1:
    four later events. The 4 / 4 split is legal at min_samples_leaf=4."""
    X_binned = np.array([[0]] * 4 + [[1]] * 4, dtype=np.uint8)
    t_idx = np.array([-1, -1, -1, 0, 1, 1, 1, 1], dtype=np.int32)
    event = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    f, b, s = search(X_binned, t_idx, event, 2, 1, 2, 4, rule, 1)
    assert (f, b) == (0, 0)
    assert s > 0.0
