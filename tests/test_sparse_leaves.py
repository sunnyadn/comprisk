"""Round-trip and dtype-selection tests for the δ.2 sparse leaf rep."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.parametrize("seed", list(range(3)))
def test_event_counts_roundtrip_random(seed: int) -> None:
    """to_sparse_event_counts -> to_dense_event_counts must round-trip bit-exactly."""
    from comprisk._sparse_leaves import (
        to_dense_event_counts,
        to_sparse_event_counts,
    )

    rng = np.random.default_rng(seed)
    n_causes = rng.integers(1, 5)
    n_time_bins = rng.integers(10, 400)
    sparsity = rng.choice([0.5, 0.9, 0.99, 1.0])

    dense = np.zeros((n_causes, n_time_bins), dtype=np.uint32)
    mask = rng.random((n_causes, n_time_bins)) > sparsity
    dense[mask] = rng.integers(1, 100, size=mask.sum(), dtype=np.uint32)

    sparse = to_sparse_event_counts(dense)
    back = to_dense_event_counts(sparse, n_causes, n_time_bins)
    assert np.array_equal(back, dense)
    assert back.dtype == np.uint32


@pytest.mark.parametrize(
    "max_val,expected_dtype",
    [
        (0, np.uint8),
        (1, np.uint8),
        (254, np.uint8),
        (255, np.uint8),
        (256, np.uint16),
        (65_535, np.uint16),
        (65_536, np.uint32),
    ],
)
def test_event_counts_dtype_boundary(max_val: int, expected_dtype) -> None:
    """δ.3 dtype selector: uint8 if max ≤ 255, uint16 if ≤ 65,535, else uint32."""
    from comprisk._sparse_leaves import to_sparse_event_counts

    dense = np.zeros((2, 50), dtype=np.uint32)
    if max_val > 0:
        dense[0, 0] = max_val
    sparse = to_sparse_event_counts(dense)
    assert sparse.values.dtype == expected_dtype, (
        f"max={max_val}: expected {expected_dtype}, got {sparse.values.dtype}"
    )


def test_event_counts_all_zero() -> None:
    """Degenerate case: all-zero leaf returns empty COO arrays."""
    from comprisk._sparse_leaves import (
        to_dense_event_counts,
        to_sparse_event_counts,
    )

    dense = np.zeros((2, 100), dtype=np.uint32)
    sparse = to_sparse_event_counts(dense)
    assert len(sparse.cause) == 0
    assert len(sparse.time) == 0
    assert len(sparse.values) == 0
    back = to_dense_event_counts(sparse, 2, 100)
    assert np.array_equal(back, dense)


@pytest.mark.parametrize("seed", list(range(3)))
def test_at_risk_roundtrip_random(seed: int) -> None:
    """at_risk step-function encoding round-trips bit-exactly."""
    from comprisk._sparse_leaves import to_dense_at_risk, to_sparse_at_risk

    rng = np.random.default_rng(seed)
    n_time_bins = rng.integers(10, 400)
    n_samples = rng.integers(1, 100)
    decrements = np.sort(rng.integers(0, n_time_bins, size=n_samples))
    dense = np.zeros(n_time_bins, dtype=np.uint32)
    remaining = n_samples
    last_t = 0
    for t in decrements:
        dense[last_t : t + 1] = remaining
        remaining -= 1
        last_t = t + 1
    if last_t < n_time_bins:
        dense[last_t:] = remaining

    sparse = to_sparse_at_risk(dense)
    back = to_dense_at_risk(sparse, n_time_bins)
    assert np.array_equal(back, dense), (
        f"seed={seed}: round-trip differs at indices {np.where(back != dense)[0][:10]}"
    )
    assert back.dtype == np.uint32


def test_at_risk_monotone_decreasing_constant_segments() -> None:
    """Hand-constructed leaf: breakpoints at indices 0, 3, 6."""
    from comprisk._sparse_leaves import to_dense_at_risk, to_sparse_at_risk

    dense = np.array([5, 5, 5, 3, 3, 3, 1, 1, 1, 1], dtype=np.uint32)
    sparse = to_sparse_at_risk(dense)
    assert np.array_equal(sparse.time, np.array([0, 3, 6], dtype=np.uint16))
    assert np.array_equal(sparse.values, np.array([5, 3, 1], dtype=np.uint16))
    back = to_dense_at_risk(sparse, 10)
    assert np.array_equal(back, dense)


def test_hist_tree_node_lazy_dense_properties() -> None:
    """HistTreeNode.event_counts_dense materializes from sparse on access."""
    from comprisk._hist_tree import HistTreeNode
    from comprisk._sparse_leaves import to_sparse_at_risk, to_sparse_event_counts

    dense_ec = np.zeros((2, 100), dtype=np.uint32)
    dense_ec[0, 10] = 3
    dense_ec[1, 50] = 1
    dense_ar = np.full(100, 20, dtype=np.uint32)
    dense_ar[10:] = 19
    dense_ar[50:] = 18

    node = HistTreeNode(is_leaf=True)
    node.event_counts_sparse = to_sparse_event_counts(dense_ec)
    node.at_risk_sparse = to_sparse_at_risk(dense_ar)
    node._n_causes = 2
    node._n_time_bins = 100

    ec = node.event_counts_dense
    ar = node.at_risk_dense
    assert np.array_equal(ec, dense_ec)
    assert np.array_equal(ar, dense_ar)
    # Cached: second access returns the same object (no recomputation).
    assert node.event_counts_dense is ec
    assert node.at_risk_dense is ar


def test_pickle_size_regression_small_fixture() -> None:
    """Pickle size regression guard for the sparse-leaf (equivalence='rfsrc') path.

    HistTreeNode keeps the sparse-leaf rep with pickle <= 500 KB. A regression
    to dense storage would push that to ~2 MB. Post-delta.2 baseline for this
    fixture is ~335 KB dominated by numpy-array pickle overhead on ~1000 small
    leaves. Default-mode size is guarded by test_serialization.
    """
    import pickle

    from comprisk import CompetingRiskForest

    n = 200
    p = 5
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, p))
    time = rng.uniform(0.1, 10.0, size=n)
    event = rng.integers(0, 3, size=n)

    # equivalence='rfsrc' (HistTreeNode, sparse leaves)
    rfsrc_forest = CompetingRiskForest(
        n_estimators=20,
        random_state=0,
        n_jobs=1,
        equivalence="rfsrc",
        samptype="swr",
    )
    rfsrc_forest.fit(X, time=time, event=event)
    rfsrc_pkl = pickle.dumps(rfsrc_forest)
    assert len(rfsrc_pkl) <= 500_000, (
        f"HistTreeNode (equivalence='rfsrc') pickle = {len(rfsrc_pkl)} bytes "
        f"(>500 KB); sparse-leaf rep regressed to dense"
    )


@pytest.mark.parametrize("n_time_bins", [1 << 16, (1 << 16) + 1, 70_000])
def test_time_indices_past_16_bits_roundtrip(n_time_bins: int) -> None:
    """equivalence="rfsrc" keeps every event time, so a grid can have more
    than 65,536 times. Indices were stored as uint16 and wrapped: event counts
    landed at the wrong time and the at-risk steps did not tile the grid."""
    from comprisk._sparse_leaves import (
        to_dense_at_risk,
        to_dense_event_counts,
        to_sparse_at_risk,
        to_sparse_event_counts,
    )
    from comprisk._tree_flat import pack_leaf_counts, unpack_leaf_counts

    last = n_time_bins - 1
    ec = np.zeros((2, n_time_bins), dtype=np.uint32)
    ec[0, [3, last - 1]] = [2, 70_000]
    ec[1, last] = 1
    ar = np.zeros(n_time_bins, dtype=np.uint32)
    ar[: last - 1] = 70_004
    ar[last - 1] = 70_001
    ar[last] = 1
    sparse_ec = to_sparse_event_counts(ec)
    np.testing.assert_array_equal(to_dense_event_counts(sparse_ec, 2, n_time_bins), ec)
    np.testing.assert_array_equal(to_dense_at_risk(to_sparse_at_risk(ar), n_time_bins), ar)
    got_ec, got_ar = unpack_leaf_counts(pack_leaf_counts(ec[None], ar[None]))
    np.testing.assert_array_equal(got_ec[0], ec)
    np.testing.assert_array_equal(got_ar[0], ar)


def test_rfsrc_forest_keeps_more_than_65535_tied_events() -> None:
    """A leaf with 70,000 events of one cause at one time stored the count as
    uint16 (4,464), so with the 2 later events of cause 2 the cumulative
    incidence of cause 1 was 0.064 instead of 70,000/70,002."""
    import comprisk

    n = 70_000
    time = np.r_[np.ones(n), [2.0, 3.0]]
    event = np.r_[np.ones(n, dtype=int), [2, 2]]
    x = np.random.default_rng(0).random((n + 2, 1))
    forest = comprisk.CompetingRiskForest(
        n_estimators=1, max_depth=0, sampsize=n + 2, n_jobs=1, random_state=0,
        max_features=1, equivalence="rfsrc", split_ntime=None,
    ).fit(x, time, event)  # fmt: skip
    cif = forest.predict_cif(x[:1])[0]
    np.testing.assert_allclose(cif[0], n / (n + 2), rtol=1e-12)
    np.testing.assert_allclose(cif[1], [0, 1 / (n + 2), 2 / (n + 2)], rtol=1e-12, atol=0)


def _forest_past_16_bit_grid():
    """An rfSRC-aligned forest whose grid keeps 70,000 distinct event times."""
    import comprisk

    n = 70_000
    rng = np.random.default_rng(0)
    time = np.arange(1, n + 1, dtype=float)
    event = np.where(rng.random(n) < 0.5, 1, 2)
    x = rng.random((n, 1))
    forest = comprisk.CompetingRiskForest(
        n_estimators=2, max_depth=1, min_samples_leaf=30_000, n_jobs=1, random_state=0,
        max_features=1, equivalence="rfsrc", split_ntime=None,
    ).fit(x, time, event)  # fmt: skip
    assert len(forest.time_grid_) == n
    return forest, x


def test_rfsrc_forest_with_more_than_65536_event_times_predicts() -> None:
    """Leaf time indices wrapped at 65,536, so prediction failed with
    "operands could not be broadcast together"."""
    import pickle

    forest, x = _forest_past_16_bit_grid()
    cif = forest.predict_cif(x[:3])
    chf = forest.predict_chf(x[:3])
    assert cif.shape == chf.shape == (3, 2, 70_000)
    assert np.all(np.diff(cif, axis=2) >= 0) and np.all(np.diff(chf, axis=2) >= 0)
    np.testing.assert_allclose(cif[:, :, -1].sum(axis=1), 1.0, rtol=1e-12)
    again = pickle.loads(pickle.dumps(forest))
    np.testing.assert_array_equal(again.predict_cif(x[:3]), cif)
    assert np.isfinite(forest.oob_score())


@pytest.mark.slow
def test_rfsrc_forest_with_more_than_65536_event_times_integrates_risk() -> None:
    forest, x = _forest_past_16_bit_grid()
    risk = forest.predict_risk(x[:3])
    assert np.all(np.isfinite(risk)) and np.all(risk > 0)
