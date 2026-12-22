"""Per-tree seeds follow randomForestSRC's seed protocols (3.10.0 and 3.2.3)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import comprisk
from comprisk import CompetingRiskForest
from comprisk._aligned_rng import derive_per_tree_seeds

M = 2**31 - 1


@pytest.mark.parametrize("seed", [1, 42, 123456789])
@pytest.mark.parametrize("ntree", [1, 3, 10])
def test_3_10_0_steps_the_revised_minimum_standard_once_per_tree(seed, ntree):
    # Stage 1 takes ntree steps, stage 2 records steps ntree+1 .. 2*ntree.
    want = [-(seed * pow(48271, ntree + b + 1, M) % M) for b in range(ntree)]
    assert derive_per_tree_seeds(seed, ntree).tolist() == want
    assert derive_per_tree_seeds(seed, ntree, "3.10.0").tolist() == want


def test_3_10_0_turns_a_zero_seed_into_one():
    assert derive_per_tree_seeds(0, 2).tolist() == derive_per_tree_seeds(1, 2).tolist()
    assert derive_per_tree_seeds(M, 2).tolist() == derive_per_tree_seeds(1, 2).tolist()


def test_3_2_3_keeps_the_earlier_protocol():
    assert derive_per_tree_seeds(42, 3, "3.2.3").tolist() == [-702949, -37007, -702005]
    assert derive_per_tree_seeds(0, 2, "3.2.3").tolist() == [-61634, -379467]


def test_unknown_protocol_raises():
    with pytest.raises(ValueError, match="rng_version"):
        derive_per_tree_seeds(1, 1, "3.6.2")


def _data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    return X, rng.exponential(1.0, n), rng.integers(0, 3, n)


def test_protocol_changes_rfsrc_trees_and_not_default_ones():
    X, time, event = _data()

    def fit(**kw):
        f = CompetingRiskForest(n_estimators=4, random_state=3, n_jobs=1, **kw)
        return f.fit(X, time, event).predict_cif(X)

    new = fit(equivalence="rfsrc")
    old = fit(equivalence="rfsrc", rfsrc_rng_version="3.2.3")
    assert not np.array_equal(new, old)
    np.testing.assert_array_equal(fit(), fit(rfsrc_rng_version="3.2.3"))


def test_forests_pickled_before_the_option_refit_with_3_2_3():
    f = CompetingRiskForest(n_estimators=2, random_state=0)
    state = f.__getstate__()
    del state["rfsrc_rng_version"]
    g = pickle.loads(pickle.dumps(f))
    g.__setstate__(state)
    assert g.rfsrc_rng_version == "3.2.3"
    assert CompetingRiskForest().rfsrc_rng_version == "3.10.0"


def test_a_saved_default_forest_keeps_the_parameter(tmp_path):
    X = np.random.default_rng(0).normal(size=(60, 2))
    f = CompetingRiskForest(n_estimators=2, random_state=0, rfsrc_rng_version="3.2.3")
    f.fit(X, np.arange(1.0, 61.0), np.arange(60) % 3).save(tmp_path / "f.crm")
    assert comprisk.load(tmp_path / "f.crm").rfsrc_rng_version == "3.2.3"
