"""Tests for the CompetingRiskForest ensemble class."""

import numpy as np
import pytest

from comprisk import Surv
from comprisk.forest import CompetingRiskForest


def _make_synthetic_cr(seed=0, n=60):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 3))
    # Time roughly anti-correlated with feature 0 (higher feat 0 -> shorter time)
    time = 10.0 - 5.0 * X[:, 0] + rng.normal(scale=0.5, size=n)
    time = np.clip(time, 0.1, None)
    event = rng.integers(0, 3, size=n)  # {0, 1, 2}
    if not np.any(event == 1):
        event[0] = 1
    if not np.any(event == 2):
        event[1] = 2
    return X, time, event


def test_fit_then_predict_cif_shape():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    cif = f.predict_cif(X)
    assert cif.shape == (len(X), 2, len(f.unique_times_))


def test_different_seeds_give_different_forests():
    X, time, event = _make_synthetic_cr()
    c1 = CompetingRiskForest(n_estimators=8, random_state=1).fit(X, time, event)
    c2 = CompetingRiskForest(n_estimators=8, random_state=2).fit(X, time, event)
    assert not np.allclose(c1.predict_cif(X), c2.predict_cif(X))


def test_oob_indices_complement_bootstrap_indices():
    X, time, event = _make_synthetic_cr(n=40)
    n = len(X)
    # samptype="swr" exercises the with-replacement draw this test reconstructs.
    f = CompetingRiskForest(n_estimators=4, random_state=0, samptype="swr").fit(X, time, event)

    # Each OOB set is a valid subset of [0, n) with no duplicates
    for oob in f.oob_indices_:
        assert oob.ndim == 1
        assert np.all((oob >= 0) & (oob < n))
        assert len(np.unique(oob)) == len(oob)

    # OOB must be the exact complement of bootstrap indices. Reconstruct
    # the bootstrap draws with the same controller seed to verify.
    rng = np.random.RandomState(0)
    for i in range(len(f.oob_indices_)):
        expected_bootstrap = rng.choice(n, size=n, replace=True)
        rng.randint(0, 2**31)  # consume the per-tree seed, as fit() does
        expected_oob = np.setdiff1d(np.arange(n), expected_bootstrap)
        assert np.array_equal(f.oob_indices_[i], expected_oob)


@pytest.mark.parametrize("cause", [1, 2])
def test_predict_risk_default_kind_is_integrated_cif(cause):
    """The default is the CIF integrated over the grid (left Riemann sum), the
    quantity predict_oob_risk and randomForestSRC's predicted use."""
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    cif = f.predict_cif(X)
    dt = np.diff(f.unique_times_)
    assert np.allclose(f.predict_risk(X, cause=cause), cif[:, cause - 1, :-1] @ dt)
    assert np.allclose(f.predict(X), f.predict_risk(X, cause=1))


def test_predict_risk_integrated_chf_is_the_grid_sum():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    chf = f.predict_chf(X)
    risk = f.predict_risk(X, cause=1, kind="integrated_chf")
    assert np.allclose(risk, chf[:, 0, :].sum(axis=-1))


def test_predict_risk_kind_cif_last_returns_cif_at_last_time():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    cif = f.predict_cif(X)
    risk = f.predict_risk(X, cause=1, kind="cif_last")
    assert np.allclose(risk, cif[:, 0, -1])


def test_predict_risk_invalid_kind_raises():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    with pytest.raises(ValueError, match="kind must be"):
        f.predict_risk(X, cause=1, kind="bogus")


def test_score_accepts_cause_parameter():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    c1 = f.score(X, time, event, cause=1)
    c2 = f.score(X, time, event, cause=2)
    assert 0.0 <= c1 <= 1.0
    assert 0.0 <= c2 <= 1.0
    # Default still uses cause=1
    assert f.score(X, time, event) == c1


def _expected_step_interp(full, ut, times):
    idx = np.searchsorted(ut, times, side="right") - 1
    out = full[:, :, np.clip(idx, 0, None)].copy()
    before = idx < 0
    if before.any():
        out[:, :, before] = 0.0
    return out


def test_predict_cif_with_times_bit_equal_to_full_then_slice():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=8, random_state=0).fit(X, time, event)
    full = f.predict_cif(X)
    ut = f.unique_times_
    times = np.array([0.0, ut[0], ut[len(ut) // 2], ut[-1], ut[-1] + 5.0])
    sliced = f.predict_cif(X, times=times)
    np.testing.assert_array_equal(sliced, _expected_step_interp(full, ut, times))


def test_predict_chf_with_times_bit_equal_to_full_then_slice():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=8, random_state=0).fit(X, time, event)
    full = f.predict_chf(X)
    ut = f.unique_times_
    times = np.array([0.0, ut[0], ut[len(ut) // 2], ut[-1], ut[-1] + 5.0])
    sliced = f.predict_chf(X, times=times)
    np.testing.assert_array_equal(sliced, _expected_step_interp(full, ut, times))


def test_predict_rejects_wrong_n_features():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=3, random_state=0).fit(X, time, event)
    with pytest.raises(ValueError, match="n_features"):
        f.predict_cif(X[:, :2])


def test_default_mode_fit_sets_bin_edges_and_time_grid():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=3, mode="default", random_state=0).fit(X, time, event)
    assert hasattr(f, "bin_edges_")
    assert len(f.bin_edges_) == X.shape[1]
    assert hasattr(f, "time_grid_")
    assert f.time_grid_.ndim == 1
    np.testing.assert_array_equal(f.unique_times_, f.time_grid_)


def test_default_mode_uses_flat_trees():
    from comprisk._tree_flat import FlatTree

    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=3, mode="default", random_state=0).fit(X, time, event)
    assert all(isinstance(t, FlatTree) for t in f.trees_)


def test_reference_mode_still_works():
    from comprisk._tree import RefTreeNode

    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=3, mode="reference", random_state=0).fit(X, time, event)
    assert all(isinstance(t, RefTreeNode) for t in f.trees_)


def test_invalid_mode_raises():
    X, time, event = _make_synthetic_cr()
    with pytest.raises(ValueError, match="mode"):
        CompetingRiskForest(mode="invalid").fit(X, time, event)


def test_forest_splitrule_unknown_raises():
    import numpy as np
    import pytest

    from comprisk import CompetingRiskForest

    with pytest.raises(ValueError, match="splitrule"):
        CompetingRiskForest(splitrule="bogus").fit(
            np.zeros((10, 2)), np.arange(10.0), np.zeros(10, dtype=np.int64)
        )


def test_forest_logrank_cause_weights_validates_length():
    import numpy as np
    import pytest

    from comprisk import CompetingRiskForest

    forest = CompetingRiskForest(splitrule="logrank", cause_weights=[1.0], mode="reference")
    with pytest.raises(ValueError, match="cause_weights"):
        forest.fit(
            np.zeros((20, 2)),
            np.arange(1.0, 21.0),
            np.array([1, 2] * 10, dtype=np.int64),  # n_causes=2
        )


def test_forest_logrank_cause_weights_rejected_in_default_mode():
    import numpy as np
    import pytest

    from comprisk import CompetingRiskForest

    forest = CompetingRiskForest(splitrule="logrank", cause_weights=[0.6, 0.4], mode="default")
    with pytest.raises(NotImplementedError, match="cause_weights"):
        forest.fit(
            np.zeros((20, 2)),
            np.arange(1.0, 21.0),
            np.array([1, 2] * 10, dtype=np.int64),
        )


def test_forest_logrank_cause_weights_accepted_in_reference_mode():
    import numpy as np

    from comprisk import CompetingRiskForest

    rng = np.random.default_rng(8)
    n = 80
    X = rng.standard_normal((n, 3))
    time = rng.uniform(0.1, 5.0, size=n)
    event = rng.integers(0, 3, size=n).astype(np.int64)

    forest = CompetingRiskForest(
        n_estimators=3,
        max_depth=3,
        random_state=0,
        splitrule="logrank",
        cause_weights=[0.6, 0.4],
        mode="reference",
        n_jobs=1,
    )
    forest.fit(X, time, event)  # should not raise
    cif = forest.predict_cif(X)
    assert cif.shape == (n, 2, len(forest.unique_times_))


def test_default_mode_single_leaf_matches_aalen_johansen_with_early_censoring():
    """Subjects censored before the first event time are at risk at no grid
    time. Default (histogram) mode used to count them at the first grid time,
    so its CIF drifted from Aalen-Johansen; reference mode was already right."""
    from comprisk import CumulativeIncidence

    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 2))
    time = rng.uniform(1.0, 10.0, n)
    event = rng.integers(1, 3, n)
    time[:50] = rng.uniform(0.01, 0.5, 50)
    event[:50] = 0
    aj = CumulativeIncidence().fit(time=time, event=event)
    tq = np.array([np.sort(time[event > 0])[0], 3.0, 9.0])
    kw = dict(n_estimators=1, samptype="swor", sampsize=n, min_samples_split=10**6, random_state=0)
    for mode in ("default", "reference"):
        cif = CompetingRiskForest(mode=mode, **kw).fit(X, time, event).predict_cif(X[:1], times=tq)
        for k in (1, 2):
            np.testing.assert_allclose(
                cif[0, k - 1], aj.curves_[(None, k)].evaluate(tq)[0], atol=1e-12
            )


@pytest.mark.parametrize("cause", [0, 3])
def test_forest_rejects_cause_outside_the_data(cause):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    time = rng.exponential(1.0, 60) + 0.1
    event = rng.integers(0, 3, 60)
    with pytest.raises(ValueError, match="out of range"):
        CompetingRiskForest(n_estimators=2, splitrule="logrank", cause=cause).fit(X, time, event)


@pytest.mark.parametrize("cause", [1, 2])
def test_shap_integrated_cif_explains_the_default_risk_score(cause):
    """Base value plus SHAP values equals predict_risk's default score."""
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    sv, base = f.shap_values(X[:20], time_aggregate="integrated_cif")
    np.testing.assert_allclose(
        sv[:, :, cause - 1].sum(axis=1) + base[cause - 1],
        f.predict_risk(X[:20], cause=cause),
        atol=1e-10,
    )


def test_minimal_depth_selects_nothing_in_an_all_stump_forest():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=3, max_depth=0, random_state=0).fit(X, time, event)
    assert not f.minimal_depth()["selected"].any()


def test_importance_rejects_causes_out_of_range_on_both_paths():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, samptype="swr", random_state=0).fit(X, time, event)
    with pytest.raises(ValueError, match="out of range"):
        f.compute_importance(causes=[0])  # OOB path
    with pytest.raises(ValueError, match="out of range"):
        f.compute_importance(
            X, Surv.from_arrays(event=event, time=time), causes=[0]
        )  # held-out path


def test_importance_with_cause_weights_and_a_subset_of_causes():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(
        n_estimators=5, samptype="swr", cause_weights=[1.0, 3.0], random_state=0
    ).fit(X, time, event)
    df = f.compute_importance(causes=[2], random_state=0)  # used to raise on the weights
    full = f.compute_importance(random_state=0)
    np.testing.assert_allclose(df["cause_2_vimp"], full["cause_2_vimp"])


def test_refit_clears_cached_feature_importances():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, samptype="swr", random_state=0).fit(X, time, event)
    f.compute_importance()
    assert hasattr(f, "_feature_importances_cache")
    f.fit(X, time, event)
    assert not hasattr(f, "_feature_importances_cache")


def test_predict_risk_defaults_to_the_forests_cause():
    X, time, event = _make_synthetic_cr()
    f = CompetingRiskForest(n_estimators=5, cause=2, random_state=0).fit(X, time, event)
    np.testing.assert_array_equal(f.predict_risk(X), f.predict_risk(X, cause=2))


@pytest.mark.parametrize("mode", ["default", "reference"])
@pytest.mark.parametrize("n_causes", [2, 3])
def test_forest_does_not_depend_on_cause_numbering(mode, n_causes):
    """Renumbering the causes (and the cause of interest with them) gives the
    same trees: the composite split statistic sums causes in value order, so
    exact ties are not broken by floating-point rounding."""
    rng = np.random.default_rng(0)
    n = 400
    X = rng.integers(0, 4, size=(n, 5)).astype(float)  # coarse features: many exact ties
    time = rng.integers(1, 20, size=n).astype(float)
    event = rng.integers(0, n_causes + 1, size=n)
    perm = np.roll(np.arange(1, n_causes + 1), 1)  # cause k -> perm[k-1]
    event2 = np.r_[0, perm][event]  # 0 (censored) stays 0
    kw = dict(n_estimators=10, random_state=0, mode=mode, min_samples_leaf=1, min_samples_split=2)
    f1 = CompetingRiskForest(cause=1, **kw).fit(X, time, event)
    f2 = CompetingRiskForest(cause=int(perm[0]), **kw).fit(X, time, event2)
    cif1 = f1.predict_cif(X)
    cif2 = f2.predict_cif(X)
    np.testing.assert_array_equal(cif1, cif2[:, perm - 1, :])


def test_changing_the_weight_array_after_fit_leaves_the_forest_alone():
    X, time, event = _make_synthetic_cr()
    kw = dict(n_estimators=5, samptype="swr", mode="reference", splitrule="logrank", random_state=0)
    weights = np.array([1.0, 3.0])
    f = CompetingRiskForest(cause_weights=weights, **kw).fit(X, time, event)
    before = f.compute_importance(random_state=0)
    weights[:] = [3.0, 1.0]
    after = f.compute_importance(random_state=0)
    assert np.array_equal(before.to_numpy(), after.to_numpy())
