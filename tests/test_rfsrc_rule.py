"""equivalence="rfsrc" chooses splits as randomForestSRC does.

Expected values were recorded with randomForestSRC 3.10.0 under both seed
protocols: its default ``"3.10.0"`` and ``rfsrc.RNGversion("3.2.3")``, which
gives the same trees as 3.6.2."""

from __future__ import annotations

import copy
import functools
import inspect
import pickle
from fractions import Fraction

import numpy as np
import pytest

from comprisk import CompetingRiskForest
from comprisk._binning import apply_bins

# Root feature over seeds 1..20, recorded from randomForestSRC with
# mtry=2, nodesize=1, nodedepth=1, nsplit=0, bootstrap="none", ntime=0.
FIRST_DRAWN = {"3.10.0": "00000001000100000010", "3.2.3": "11111001101111111110"}
PROTOCOLS = pytest.mark.parametrize("protocol", sorted(FIRST_DRAWN))

_X5 = np.array([[1, 1], [0, 1], [2, 1], [1, 0], [1, 1]], dtype=float)
_A = np.ones(13)
_A[0] = 0
_B = np.zeros(13)
_B[1] = 1
_T13 = np.array([6, 6, 8, 5, 7, 7, 2, 1, 3, 3, 7, 8, 1], dtype=float)
_E13 = np.array([1, 1, 1, 2, 0, 1, 2, 0, 1, 0, 2, 0, 2])


def _roots(X, time, event, protocol, splitrule="logrankCR", **kw):
    kw.setdefault("equivalence", "rfsrc")
    out = []
    for seed in range(1, 21):
        f = CompetingRiskForest(
            n_estimators=1,
            n_jobs=1,
            device="cpu",
            sampsize=1.0,
            nsplit=0,
            min_samples_leaf=1,
            min_samples_split=2,
            max_depth=1,
            random_state=seed,
            splitrule=splitrule,
            max_features=2,
            rfsrc_rng_version=protocol,
            **kw,
        ).fit(X, np.asarray(time, float), np.asarray(event))
        out.append(str(f.trees_[0].feature))
    return "".join(out)


@pytest.mark.parametrize(
    "X, time, event",
    [
        (_X5, [2, 4, 4, 4, 2], [1, 0, 0, 0, 2]),
        (np.c_[_A, _B], _T13, _E13),
        (np.c_[_B, _A], _T13, _E13),
    ],
    ids=["five_rows", "thirteen_rows_AB", "thirteen_rows_BA"],
)
@PROTOCOLS
def test_exact_ties_go_to_the_first_drawn_feature(X, time, event, protocol):
    # Both features tie exactly; randomForestSRC keeps the one drawn first.
    assert _roots(X, time, event, protocol) == FIRST_DRAWN[protocol]


def _preorder(forest, X):
    Xb = apply_bins(X, forest.bin_edges_)
    out = []

    def walk(node, rows):
        if node.is_leaf:
            out.append((len(rows), 0, None))
            return
        go_left = Xb[rows, node.feature] <= node.bin_idx
        out.append((len(rows), node.feature + 1, float(X[rows[go_left], node.feature].max())))
        walk(node.left, rows[go_left])
        walk(node.right, rows[~go_left])

    walk(forest.trees_[0], np.arange(X.shape[0]))
    return out


def test_zero_statistic_splits_and_censored_only_nodes_stay_leaves():
    # randomForestSRC splits nodes whose best statistic is zero, as long as
    # they hold an event, and never splits a node of censored rows only.
    X = np.arange(1, 9, dtype=float).reshape(-1, 1)
    f = CompetingRiskForest(
        n_estimators=1,
        n_jobs=1,
        equivalence="rfsrc",
        random_state=3,
        min_samples_split=2,
        min_samples_leaf=1,
        max_depth=None,
        max_features=None,
        sampsize=1.0,
        nsplit=0,
    ).fit(X, np.arange(1, 9, dtype=float), np.array([0, 0, 0, 0, 1, 0, 0, 2]))
    # (node size, 1-based feature or 0 for a leaf, cut) from the nativeArray.
    leaf = (1, 0, None)
    expected = [
        (8, 1, 5.0), (5, 1, 1.0), leaf, (4, 1, 2.0), leaf, (3, 1, 3.0), leaf,
        (2, 1, 4.0), leaf, leaf, (3, 1, 6.0), leaf, (2, 1, 7.0), leaf, leaf,
    ]  # fmt: skip
    assert _preorder(f, X) == expected


@PROTOCOLS
def test_logrank_weights_every_cause_by_default_like_rfsrc(protocol):
    # randomForestSRC's splitrule="logrank" weights every cause by 1 unless
    # `cause` says otherwise; cause=c(1, 0) is the one-hot vector.
    X, time, event = _X5, [2, 4, 4, 4, 4], [1, 0, 0, 2, 2]

    def roots(**kw):
        return _roots(X, time, event, protocol, splitrule="logrank", **kw)

    assert roots() == "0" * 20
    assert roots(cause_weights=[1.0, 0.0]) == FIRST_DRAWN[protocol]
    assert roots(cause=1) == FIRST_DRAWN[protocol]
    assert roots(cause_weights=[1.0, 1.0]) == "0" * 20


@PROTOCOLS
def test_one_event_type_at_one_time_is_a_leaf(protocol):
    X = np.array([[1, 3], [2, 1], [3, 2], [4, 6], [5, 5], [6, 4]], dtype=float)
    f = CompetingRiskForest(
        n_estimators=1,
        n_jobs=1,
        equivalence="rfsrc",
        random_state=3,
        min_samples_split=2,
        min_samples_leaf=1,
        max_depth=None,
        max_features=None,
        sampsize=1.0,
        nsplit=0,
        splitrule="logrank",
        rfsrc_rng_version=protocol,
    ).fit(X, np.full(6, 5.0), np.array([1, 1, 1, 2, 2, 0]))
    leaf = (1, 0, None)
    # The two protocols draw the tied features in different orders.
    cuts = {"3.10.0": [(4, 1, 2.0), (3, 1, 3.0)], "3.2.3": [(4, 2, 1.0), (3, 2, 2.0)]}
    a, b = cuts[protocol]
    expected = [(6, 1, 5.0), (5, 1, 1.0), leaf, a, leaf, b, leaf, (2, 0, None), leaf]
    assert _preorder(f, X) == expected


def _continuous(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)), rng.exponential(1.0, n), rng.integers(0, 3, n)


@pytest.mark.parametrize("splitrule", ["logrankCR", "logrank"])
def test_cause_acts_like_its_one_hot_weights_under_both_rules(splitrule):
    X, time, event = _continuous()

    def cif(**kw):
        f = CompetingRiskForest(
            n_estimators=3, random_state=1, n_jobs=1, equivalence="rfsrc", splitrule=splitrule, **kw
        )
        return f.fit(X, time, event).predict_cif(X)

    np.testing.assert_array_equal(cif(cause=2), cif(cause_weights=[0.0, 1.0]))
    np.testing.assert_array_equal(cif(), cif(cause_weights=[1.0, 1.0]))
    assert not np.array_equal(cif(), cif(cause=2))


def test_the_preset_keeps_every_feature_value():
    X, time, event = _continuous()

    def fit(**kw):
        return CompetingRiskForest(
            n_estimators=2, random_state=1, n_jobs=1, equivalence="rfsrc", **kw
        ).fit(X, time, event)

    f = fit()
    assert [len(e) for e in f.bin_edges_] == [599] * 3
    np.testing.assert_array_equal(f.predict_cif(X), fit(n_bins=8).predict_cif(X))
    g = pickle.loads(pickle.dumps(f))
    np.testing.assert_array_equal(g.predict_cif(X), f.predict_cif(X))
    assert np.isfinite(f.compute_importance()["composite_vimp"]).all()


def _one_split(splitrule="logrank", **kw):
    """A stump on three groups of rows that all leave at time 2."""
    X = np.repeat([1.0, 3.0, 5.0], 3)[:, None]
    f = CompetingRiskForest(
        n_estimators=1, n_jobs=1, max_depth=1, random_state=13, sampsize=1.0, nsplit=0,
        splitrule=splitrule, **kw,
    )  # fmt: skip
    f.fit(X, [2.0] * 9, [1, 2, 2, 2, 2, 2, 1, 1, 1])
    return f.trees_[0].bin_idx


@pytest.mark.parametrize("splitrule", ["logrankCR", "logrank"])
@pytest.mark.parametrize("unit", [1.0, 1e-9, 2.0**-36, 1e-160, 5e-324, 1e160, 5e307])
def test_only_the_ratios_of_the_weights_matter(splitrule, unit):
    # The statistic is 0 where both of its parts are at most 1e-9, so the
    # weights are divided by their sum first, as randomForestSRC does.
    fit = functools.partial(_one_split, splitrule, equivalence="rfsrc")
    assert fit(cause_weights=[3 * unit, unit]) == fit(cause_weights=[3.0, 1.0]) == 1


def test_proportional_weights_agree_at_the_edge_of_the_1e_9_rule():
    # The second cut has a numerator and a deviation of half the second share
    # of the weights, which is 2e-9: rounded up it scores 1, rounded down 0.
    z = 2e-9 / (1 - 2e-9)
    units = [u for u in map(float, range(1, 100)) if Fraction(u * z) == Fraction(u) * Fraction(z)]
    assert {1.0, 3.0} < set(units)
    cuts = set()
    for unit in units:
        f = CompetingRiskForest(
            n_estimators=1, n_jobs=1, max_depth=1, min_samples_split=2, min_samples_leaf=1,
            max_features=None, random_state=27, sampsize=1.0, nsplit=0, splitrule="logrank",
            equivalence="rfsrc", cause_weights=[unit, unit * z],
        )  # fmt: skip
        f.fit([[0.0], [1.0], [2.0]], [1.0, 2.0, 3.0], [0, 2, 1])
        cuts.add(f.trees_[0].bin_idx)
    assert len(cuts) == 1


def test_shares_of_the_weights_are_rounded_once():
    rng = np.random.default_rng(5)
    f = CompetingRiskForest(equivalence="rfsrc")
    for _ in range(300):
        w = rng.integers(1, 2**40, 3).astype(float) * 2.0 ** rng.integers(-60, 60)
        f._cause_weights_arr = w
        shares = f._rfsrc_split_weights()
        total = sum(map(Fraction, w))
        assert shares.tolist() == [float(Fraction(v) / total) for v in w]
        f._cause_weights_arr = w * int(rng.integers(3, 2**12))
        np.testing.assert_array_equal(f._rfsrc_split_weights(), shares)


def test_weights_with_another_unit_give_the_same_trees():
    X, time, event = _continuous()

    def cif(unit):
        f = CompetingRiskForest(
            n_estimators=3, random_state=1, n_jobs=1, equivalence="rfsrc",
            cause_weights=np.array([2.0, 1.0]) * unit,
        )  # fmt: skip
        return f.fit(X, time, event).predict_cif(X)

    for unit in (2.0**-60, 2.0**500):
        np.testing.assert_array_equal(cif(unit), cif(1.0))


@pytest.mark.parametrize("splitrule", ["logrankCR", "logrank"])
@pytest.mark.parametrize("kw", [{}, {"cause": 2}, {"cause_weights": [2.0, 1.0]}])
def test_the_old_name_of_the_preset_grows_the_same_forest(splitrule, kw):
    X, time, event = _continuous()

    def fit(**preset):
        f = CompetingRiskForest(
            n_estimators=3, random_state=1, n_jobs=1, splitrule=splitrule, **kw, **preset
        )
        return f.fit(X, time, event)

    new = fit(equivalence="rfsrc")
    with pytest.warns(FutureWarning, match="equivalence='rfsrc'"):
        old = fit(rng_mode="rfsrc_aligned")
    np.testing.assert_array_equal(old.predict_cif(X), new.predict_cif(X))
    np.testing.assert_array_equal(old.inbag_, new.inbag_)


def test_a_value_of_zero_is_kept_where_underflow_raises():
    X, time, event = _X5, [2, 4, 4, 4, 2], [1, 0, 0, 0, 2]
    kw = dict(n_estimators=1, n_jobs=1, random_state=1, equivalence="rfsrc", sampsize=1.0)
    expected = CompetingRiskForest(**kw).fit(X, time, event).predict_cif(X)
    with np.errstate(under="raise"):
        got = CompetingRiskForest(**kw).fit(X, time, event).predict_cif(X)
    np.testing.assert_array_equal(got, expected)


def test_a_tree_deeper_than_the_recursion_limit_works_after_the_fit():
    n = 1500
    X = np.arange(n, dtype=float)[:, None]
    f = CompetingRiskForest(
        n_estimators=1, n_jobs=1, random_state=1, sampsize=1.0, nsplit=0, max_depth=None,
        min_samples_leaf=1, min_samples_split=2, equivalence="rfsrc", splitrule="logrank",
    )  # fmt: skip
    f.fit(X, np.ones(n), np.tile([1, 2], n // 2))
    assert f.minimal_depth()["mean_min_depth"].item() == 0
    cif = f.predict_cif(X)
    # One row per leaf: the cause of the row has incidence 1.
    np.testing.assert_array_equal(cif[:, 0, 0], np.tile([1.0, 0.0], n // 2))
    np.testing.assert_array_equal(f.predict_risk(X, cause=2), cif[:, 1, 0])
    values, base = f.shap_values(X[:2], n_jobs=1)
    np.testing.assert_allclose(base[0, 0] + values[:, 0, 0, 0], cif[:2, 0, 0], atol=1e-9)
    for again in (pickle.loads(pickle.dumps(f)), copy.deepcopy(f)):
        np.testing.assert_array_equal(again.predict_cif(X), cif)


def test_refitting_a_default_forest_of_an_earlier_release_keeps_every_cause():
    # Their default cause was 1, which the composite splits did not use.
    X, time, event = _continuous()

    def reload(equivalence="rfsrc", **kw):
        f = CompetingRiskForest(
            n_estimators=3, random_state=1, n_jobs=1, equivalence=equivalence, **kw
        )
        state = f.__getstate__()
        del state["_pickle_version"], state["rfsrc_rng_version"]
        old = CompetingRiskForest.__new__(CompetingRiskForest)
        old.__setstate__(state)
        return old

    assert reload(cause=1, equivalence=None, rng_mode="rfsrc_aligned").cause is None
    old = reload(cause=1)
    assert old.rfsrc_rng_version == "3.2.3"
    new = CompetingRiskForest(
        n_estimators=3, random_state=1, n_jobs=1, equivalence="rfsrc", rfsrc_rng_version="3.2.3"
    )
    np.testing.assert_array_equal(
        old.fit(X, time, event).predict_cif(X), new.fit(X, time, event).predict_cif(X)
    )
    # The cause-specific splits did use it.
    assert reload(cause=1, splitrule="logrank").cause == 1


def test_new_parameters_come_after_the_old_ones():
    # Positional calls written for an earlier release keep their meaning.
    names = list(inspect.signature(CompetingRiskForest).parameters)
    assert names[-3:] == ["equivalence", "device", "rfsrc_rng_version"]
