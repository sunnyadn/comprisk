"""Integration tests for build_flat_tree_gpu — shape, depth, leaf count
sanity. Determinism gates are in test_gpu_cpu_equivalence.py."""

import pickle

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def _make_inputs(n=500, p=8, n_bins=32, n_causes=2, n_time_bins=64, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, n_bins, size=(n, p), dtype=np.uint8)
    t_idx = rng.integers(0, n_time_bins, size=n, dtype=np.int32)
    event = rng.integers(0, n_causes + 1, size=n, dtype=np.int32)
    bootstrap = np.arange(n, dtype=np.int32)
    return X, t_idx, event, bootstrap


def test_build_flat_tree_gpu_returns_flat_tree():
    from comprisk._gpu_kernels import build_flat_tree_gpu

    X, t_idx, event, bootstrap = _make_inputs()
    flat = build_flat_tree_gpu(
        X,
        t_idx_split=t_idx,
        t_idx_full=t_idx,
        event=event,
        bootstrap_indices=bootstrap,
        n_bins=32,
        n_causes=2,
        n_time_bins_split=64,
        n_time_bins_full=64,
        max_features=4,
        nsplit=10,
        splitrule_code=0,
        cause=1,
        seed=0,
    )
    # Sanity
    assert flat.is_leaf_flags.sum() >= 1
    assert flat.leaf_table.shape == (flat.is_leaf_flags.sum(), 2, 64)
    assert flat.leaf_n.shape == (flat.is_leaf_flags.sum(),)
    assert int(flat.leaf_n.sum()) == bootstrap.size


def test_build_flat_tree_gpu_runs_bit_identical():
    from comprisk._gpu_kernels import build_flat_tree_gpu

    X, t_idx, event, bootstrap = _make_inputs(seed=2)
    runs = [
        build_flat_tree_gpu(
            X,
            t_idx_split=t_idx,
            t_idx_full=t_idx,
            event=event,
            bootstrap_indices=bootstrap,
            n_bins=32,
            n_causes=2,
            n_time_bins_split=64,
            n_time_bins_full=64,
            max_features=4,
            nsplit=10,
            splitrule_code=0,
            cause=1,
            seed=42,
        )
        for _ in range(5)
    ]
    base = runs[0]
    for r in runs[1:]:
        np.testing.assert_array_equal(r.features, base.features)
        # bit-identical at equal seeds; if a future kernel introduces float atomics, replace with allclose(atol=1e-6)
        np.testing.assert_array_equal(r.leaf_table, base.leaf_table)


def test_build_flat_tree_gpu_leaf_n_counts_in_bag_rows_per_leaf():
    """leaf_n (the SHAP cover) is the number of in-bag rows, with bootstrap
    duplicates and rows censored before the grid, that descend into each leaf."""
    from comprisk._gpu_kernels import build_flat_tree_gpu
    from comprisk._tree_flat import predict_leaf_indices

    rng = np.random.default_rng(3)
    n, n_bins, n_time = 500, 32, 64
    X = rng.integers(0, n_bins, size=(n, 8), dtype=np.uint8)
    t_idx = rng.integers(-1, n_time, size=n).astype(np.int32)  # -1: censored before the grid
    event = np.where(t_idx < 0, 0, rng.integers(0, 3, size=n)).astype(np.int32)
    boot = rng.choice(n, size=n, replace=True).astype(np.int32)
    flat = build_flat_tree_gpu(
        X,
        t_idx_split=t_idx,
        t_idx_full=t_idx,
        event=event,
        bootstrap_indices=boot,
        n_bins=n_bins,
        n_causes=2,
        n_time_bins_split=n_time,
        n_time_bins_full=n_time,
        max_features=4,
        nsplit=10,
        splitrule_code=0,
        cause=1,
        seed=0,
    )
    leaves = predict_leaf_indices(flat, X[boot])
    np.testing.assert_array_equal(
        flat.leaf_n, np.bincount(leaves, minlength=flat.leaf_table.shape[0])
    )
    # TreeSHAP adds the covers up from the last node to the first.
    inner = np.flatnonzero(~flat.is_leaf_flags)
    assert (np.minimum(flat.left_children, flat.right_children)[inner] > inner).all()
    # Loading rebuilds the tables from the counts on the CPU.
    again = pickle.loads(pickle.dumps(flat))
    np.testing.assert_allclose(again.leaf_table, flat.leaf_table, rtol=1e-14, atol=0)


@pytest.mark.parametrize("n_causes", [2, 3])
def test_build_flat_tree_gpu_does_not_depend_on_cause_numbering(n_causes):
    """Renumbering the causes gives the same GPU tree (the composite statistic
    combines per-cause sums in value order, so exact ties break the same way)."""
    from comprisk._gpu_kernels import build_flat_tree_gpu

    rng = np.random.default_rng(4)
    n, n_bins, n_time = 400, 4, 16  # few bins and times: many exact ties
    X = rng.integers(0, n_bins, size=(n, 6), dtype=np.uint8)
    t_idx = rng.integers(0, n_time, size=n).astype(np.int32)
    event = rng.integers(0, n_causes + 1, size=n).astype(np.int32)
    perm = np.roll(np.arange(1, n_causes + 1), 1).astype(np.int32)
    event2 = np.r_[0, perm][event].astype(np.int32)  # 0 (censored) stays 0
    trees = [
        build_flat_tree_gpu(
            X,
            t_idx_split=t_idx,
            t_idx_full=t_idx,
            event=ev,
            bootstrap_indices=np.arange(n, dtype=np.int32),
            n_bins=n_bins,
            n_causes=n_causes,
            n_time_bins_split=n_time,
            n_time_bins_full=n_time,
            min_samples_leaf=1,
            min_samples_split=2,
            max_features=3,
            nsplit=0,
            splitrule_code=0,
            cause=1,
            seed=0,
        )
        for ev in (event, event2)
    ]
    a, b = trees
    np.testing.assert_array_equal(a.features, b.features)
    np.testing.assert_array_equal(a.split_values, b.split_values)
    np.testing.assert_array_equal(a.leaf_event_counts, b.leaf_event_counts[:, perm - 1, :])


def test_build_flat_tree_gpu_beyond_default_shared_memory_cap():
    """8 causes on a 256-bin split grid need about 82 KB of shared memory per
    block, above CUDA's 48 KB default; the scan kernel opts in to the device's
    larger limit instead of failing to launch."""
    from comprisk._gpu_kernels import build_flat_tree_gpu

    X, t_idx, event, bootstrap = _make_inputs(n=2000, n_causes=8, n_time_bins=256, seed=5)
    flat = build_flat_tree_gpu(
        X,
        t_idx_split=t_idx,
        t_idx_full=t_idx,
        event=event,
        bootstrap_indices=bootstrap,
        n_bins=32,
        n_causes=8,
        n_time_bins_split=256,
        n_time_bins_full=256,
        max_features=4,
        nsplit=10,
        splitrule_code=0,
        cause=1,
        seed=0,
    )
    assert flat.is_leaf_flags.sum() > 1  # the scan kernel ran and found splits
    assert int(flat.leaf_n.sum()) == bootstrap.size
