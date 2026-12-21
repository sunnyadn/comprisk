"""Cause weights are used at their exact binary values.

Weights that are exactly proportional, for example [4, 3] and [2, 1.5], or
the same weights times any power of two, select the same splits. A weight
written as a decimal is its nearest float, so [0.3, 0.1] is not exactly
3:1; write [3, 1] for that ratio.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import comprisk as cr


def forest(**kwargs):
    params = dict(
        mode="reference",
        device="cpu",
        splitrule="logrank",
        n_estimators=1,
        n_jobs=1,
        random_state=13,
        sampsize=1.0,
        nsplit=0,
        max_features=None,
        min_samples_split=2,
        min_samples_leaf=1,
    )
    return cr.CompetingRiskForest(**(params | kwargs))


def dump(node):
    """Every split of a reference tree, depth first."""
    if node.is_leaf:
        return ()
    return ((node.feature, node.threshold), dump(node.left), dump(node.right))


def tree_and_cif(X, t, e, weights, **kwargs):
    f = forest(cause_weights=weights, **kwargs).fit(X, t, e)
    return dump(f.trees_[0]), f.predict_cif(X).tobytes()


def data(n_max):
    return st.integers(6, n_max).flatmap(
        lambda n: st.tuples(
            st.lists(st.lists(st.integers(0, 2), min_size=2, max_size=2), min_size=n, max_size=n),
            st.lists(st.integers(1, 5), min_size=n, max_size=n),
            st.lists(st.integers(0, 2), min_size=n, max_size=n),
        )
    )


def arrays(d):
    X, t, e = (np.array(v, dtype=float) for v in d)
    return X, t, e.astype(int)


def scaled(weights, scale):
    """``weights`` times ``scale`` when every product is exact, else None."""
    out = [w * scale for w in weights]
    exact = all(
        Fraction(o) == Fraction(w) * Fraction(scale) for o, w in zip(out, weights, strict=True)
    )
    return out if exact else None


positive_ints = st.lists(st.integers(0, 6), min_size=2, max_size=2).filter(any)
# Scales with a short significand, so whole-number weights times them are exact
# far into the subnormal range.
short_scales = st.builds(
    lambda m, k: math.ldexp(m, k),
    st.sampled_from([1, 3, 5, 7, 0.75, 1.25]),
    st.integers(-1070, 1000),
)


@settings(max_examples=120, deadline=None)
@given(data(14), positive_ints, short_scales)
def test_exactly_proportional_weights_select_the_same_tree(d, ints, scale):
    X, t, e = arrays(d)
    assume({1, 2} <= set(e.tolist()))
    weights = [float(i) for i in ints]
    other = scaled(weights, scale)
    assume(other is not None)
    assert tree_and_cif(X, t, e, other, max_depth=2) == tree_and_cif(X, t, e, weights, max_depth=2)


@settings(max_examples=120, deadline=None)
@given(
    data(14),
    st.lists(st.floats(0.01, 4.0), min_size=2, max_size=2),
    st.integers(-1000, 1000),
)
def test_any_weights_times_a_power_of_two_select_the_same_tree(d, weights, k):
    X, t, e = arrays(d)
    assume({1, 2} <= set(e.tolist()))
    other = scaled(weights, math.ldexp(1.0, k))
    assume(other is not None)
    assert tree_and_cif(X, t, e, other, max_depth=2) == tree_and_cif(X, t, e, weights, max_depth=2)


def ulps(x, k):
    """``x`` moved ``k`` floats up (down for negative ``k``)."""
    for _ in range(abs(k)):
        x = np.nextafter(x, np.inf if k > 0 else -np.inf)
    return float(x)


@settings(max_examples=150, deadline=None)
@given(
    st.integers(-20, 20),
    st.integers(-6, 6),
    st.integers(-6, 6),
    st.sampled_from([0.75, 1.25, 3.0, 0.375, math.ldexp(3, -1000), math.ldexp(5, 900)]),
)
def test_weights_near_a_cancelling_ratio_scale_exactly(k, i, j, scale):
    # 4:3 cancels in this cohort, so weights a few floats away from 4:3
    # split and exactly 4:3 does not. Scaling them exactly changes nothing.
    X = np.array([[-1.0]] * 4 + [[3.0]] * 3)
    t = [2, 9, 9, 9, 2, 9, 9]
    e = [1, 0, 0, 0, 2, 0, 0]
    unit = math.ldexp(1.0, k)
    weights = [ulps(4 * unit, i), ulps(3 * unit, j)]
    other = scaled(weights, scale)
    assume(other is not None)
    cancels = Fraction(weights[0]) * 3 == Fraction(weights[1]) * 4
    assert tree_and_cif(X, t, e, weights, max_depth=1)[0] == (() if cancels else ((0, 1.0), (), ()))
    assert tree_and_cif(X, t, e, other, max_depth=1) == tree_and_cif(X, t, e, weights, max_depth=1)


def test_weights_proportional_in_binary_split_alike():
    # One cause 1 event on the left and one cause 2 event on the right at
    # time 2. v is exactly 3/4 of w, so both split, with the same CIFs.
    X = np.array([[-1.0]] * 4 + [[3.0]] * 3)
    t = [2, 9, 9, 9, 2, 9, 9]
    e = [1, 0, 0, 0, 2, 0, 0]
    u = 2.0**-52
    w = [2 - 4 * u, 1.5 - 4 * u]
    v = [0.75 * a for a in w]
    assert [Fraction(b) for b in v] == [Fraction(3, 4) * Fraction(a) for a in w]
    for weights in (w, v):
        f = forest(cause_weights=weights, max_depth=1).fit(X, t, e)
        assert not f.trees_[0].is_leaf
        np.testing.assert_array_equal(f.predict_cif(X[[0, -1]], [2])[:, 0, 0], [0.25, 0])
    # 4:3 cancels here at any scale, also in the subnormal range.
    d = 2.0**-1074
    for weights in ([4.0, 3.0], [4 * d, 3 * d]):
        f = forest(cause_weights=weights, max_depth=1).fit(X, t, e)
        assert f.trees_[0].is_leaf
        np.testing.assert_array_equal(f.predict_cif(X[[0, -1]], [2])[:, 0, 0], [1 / 7, 1 / 7])


@pytest.mark.parametrize("columns", [1, 2])
def test_decimal_weights_are_their_floats(columns):
    # 3:1 cancels: a leaf. 3e-322 and 1e-322 are 61 and 20 times 2^-1074,
    # and 0.3 and 0.1 are not exactly 3:1 either, so they split. A
    # duplicated column changes nothing.
    X = np.array([[-1.0]] * 4 + [[2.0]] * 4)
    X = np.hstack([X] * columns)
    t = [2, 7, 7, 7, 2, 2, 2, 7]
    e = [1, 0, 0, 0, 2, 2, 2, 0]
    u = 2.0**-40
    for weights, leaf in (
        ([3.0, 1.0], True),
        ([3 * u, u], True),
        ([0.3, 0.1], False),
        ([3e-322, 1e-322], False),
    ):
        assert forest(cause_weights=weights, max_depth=1).fit(X, t, e).trees_[0].is_leaf is leaf


def test_earlier_weight_examples():
    # Weights that differ from 1:1 by a tiny amount still give the split the
    # exact statistic prefers (the second feature), at 1 and at 0.6 (the second
    # pair is not exactly 0.6 times the first). [1, 2] and
    # [1e-9, 2e-9] are exactly proportional, and a weight of 2^-450 still
    # counts.
    X = np.array([[0.0, 1.0]] * 3 + [[1.0, 0.0]] * 3 + [[1.0, 1.0]] * 6)
    t = np.array([2, 2, 6, 2, 2, 6] + [6] * 6, dtype=float)
    e = np.array([1, 1, 0, 2, 2, 0] + [0] * 6)
    d = 2.0**-40
    for weights in ([1.0, 1 + 1.5 * d], [0.6, 0.6 * (1 + 1.5 * d)]):
        f = forest(cause_weights=weights, max_depth=1, random_state=41).fit(X, t, e)
        assert f.trees_[0].feature == 1
    assert Fraction(2e-9) == 2 * Fraction(1e-9)
    for weights in ([1.0, 2.0], [1e-9, 2e-9], [1.0, 2.0**-450]):
        f = forest(cause_weights=weights, max_depth=1, random_state=41).fit(X[:, :1], t, e)
        assert not f.trees_[0].is_leaf
        np.testing.assert_array_equal(f.predict_cif(X[[0, 3, 6], :1], [2])[:, 0, 0], [2 / 3, 0, 0])
    # [1 + 2d, 1] does not cancel at any scale.
    a = np.array([[-1.0]] * 3 + [[2.0]] * 3)
    for u in (1.0, 0.7):
        f = forest(cause_weights=[u * (1 + 2 * d), u], max_depth=1, random_state=41).fit(
            a, t[:6], e[:6]
        )
        assert not f.trees_[0].is_leaf
