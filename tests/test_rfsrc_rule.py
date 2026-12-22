"""equivalence="rfsrc" chooses splits as randomForestSRC does.

Expected values were recorded with randomForestSRC 3.10.0 under both seed
protocols: its default ``"3.10.0"`` and ``rfsrc.RNGversion("3.2.3")``, which
gives the same trees as 3.6.2."""

from __future__ import annotations

import pickle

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


@PROTOCOLS
@pytest.mark.parametrize("splitrule", ["logrankCR", "logrank"])
def test_aligned_rng_mode_without_the_preset_keeps_the_first_drawn_feature(protocol, splitrule):
    # The rule belongs to rng_mode="rfsrc_aligned", which the preset selects.
    time, event = [2, 4, 4, 4, 2], [1, 0, 0, 0, 2]
    kw = dict(equivalence=None, rng_mode="rfsrc_aligned", split_ntime=None)
    weights = {"cause_weights": [1.0, 0.0]} if splitrule == "logrank" else {}
    got = _roots(_X5, time, event, protocol, splitrule=splitrule, **kw, **weights)
    assert got == FIRST_DRAWN[protocol]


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
