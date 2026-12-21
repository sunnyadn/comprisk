"""Weighted logrank splits against an exact oracle written with Fractions."""

import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from comprisk._splits import (
    _weighted_log_rank,
    bin_times,
    cause_specific_log_rank_statistic,
    find_best_split,
)


def exact(time, event, left, weights):
    """Exact statistic at the weights' binary values, or None when the
    numerator is zero."""
    num = var = Fraction(0)
    for k, w in enumerate(weights, start=1):
        n_k = v_k = Fraction(0)
        for m in np.unique(time):
            risk = time >= m
            ar, arl = int(risk.sum()), int((risk & left).sum())
            dk = int(((time == m) & (event == k)).sum())
            dl = int(((time == m) & (event == k) & left).sum())
            n_k += dl - Fraction(dk * arl, ar)
            if ar >= 2:
                v_k += Fraction(dk * arl * (ar - arl) * (ar - dk), ar * ar * (ar - 1))
        if v_k > 0 and w != 0:
            w = Fraction(float(w))
            num += w * n_k
            var += w * w * v_k
    if var == 0 or num == 0:
        return None
    return num * num / var


def oracle(X, time, event, weights):
    found = []
    for feat in range(X.shape[1]):
        values = np.unique(X[:, feat])
        for lo, hi in pairwise(values):
            t = lo + (hi - lo) / 2
            result = exact(time, event, X[:, feat] <= t, weights)
            if result is not None:
                found.append((feat, float(t), result))
    if not found:
        return -1, -1.0
    top = max(c[2] for c in found)
    feat, t, _ = next(c for c in found if c[2] == top)
    return feat, t


def best(X, time, event, weights):
    feat, t, _ = find_best_split(
        X, time, event, len(weights), 1, splitrule="logrank", cause_weights=np.array(weights)
    )
    return feat, t


def sample(n_max, n_values):
    return st.integers(4, n_max).flatmap(
        lambda n: st.tuples(
            st.lists(
                st.lists(st.integers(0, n_values), min_size=2, max_size=2), min_size=n, max_size=n
            ),
            st.lists(st.integers(1, 5), min_size=n, max_size=n),
            st.lists(st.integers(0, 3), min_size=n, max_size=n),
        )
    )


# Units with a short binary significand, so whole multiples of them are exact,
# from the subnormal range to near the overflow threshold.
units = st.sampled_from(
    [
        1.0,
        0.75,
        1.25,
        3.0,
        math.ldexp(5, -30),
        math.ldexp(1, -1070),
        math.ldexp(3, -1060),
        math.ldexp(7, 900),
    ]
)


def written(ints, unit):
    """Whole multiples of ``unit``, exactly proportional to ``ints``."""
    out = [i * unit for i in ints]
    assert [Fraction(o) for o in out] == [i * Fraction(unit) for i in ints]
    return out


ints = st.lists(st.integers(-4, 4), min_size=3, max_size=3)


@settings(max_examples=300, deadline=None)
@given(sample(30, 1), ints, units)
def test_float_bounds_enclose_the_exact_statistic(d, ints, unit):
    X, time, event = (np.array(v, dtype=float) for v in d)
    event = event.astype(int)
    left = X[:, 0] == 0
    if left.all() or not left.any():
        return
    weights = written(ints, unit)
    _, lo, hi, nonzero = _weighted_log_rank(bin_times(time, event), left, weights)
    result = exact(time, event, left, weights)
    if result is None:
        assert nonzero is not True
    else:
        assert nonzero is not False
        assert Fraction(lo) <= result <= Fraction(hi)


@settings(max_examples=200, deadline=None)
@given(sample(10, 2), ints, units)
def test_weighted_split_matches_exact_oracle_in_any_units(d, ints, unit):
    X, time, event = (np.array(v, dtype=float) for v in d)
    event = event.astype(int)
    expected = oracle(X, time, event, [float(i) for i in ints])
    assert best(X, time, event, [float(i) for i in ints]) == expected
    assert best(X, time, event, written(ints, unit)) == expected


@settings(max_examples=200, deadline=None)
@given(sample(10, 2), st.lists(st.floats(-4, 4, allow_subnormal=False), min_size=3, max_size=3))
def test_weighted_split_matches_exact_oracle_for_any_weights(d, weights):
    # Weights from floating-point arithmetic, which are seldom short decimals.
    X, time, event = (np.array(v, dtype=float) for v in d)
    event = event.astype(int)
    assert best(X, time, event, weights) == oracle(X, time, event, weights)


def test_statistic_is_exact_for_weights_far_apart():
    # A weight below 2^-400 sends the statistic to the exact computation,
    # because its square times a small variance can underflow. The result is
    # the cause 1 statistic to rounding.
    time = np.array([2, 2, 6, 2, 2, 6] + [6] * 6, dtype=float)
    event = np.array([1, 1, 0, 2, 2, 0] + [0] * 6)
    left = np.arange(12) % 3 == 0
    tb = bin_times(time, event)
    stat = cause_specific_log_rank_statistic(tb, left, weights=[1.0, 2.0**-450], n_causes=2)
    assert stat > 0
    assert stat == pytest.approx(cause_specific_log_rank_statistic(tb, left, cause=1), rel=1e-12)


def test_far_apart_weights_fit_under_strict_floating_point_errors():
    # Scaling a weight 2^-1074 below the largest underflows; the split then
    # comes from exact arithmetic, so strict error handling changes nothing.
    X = np.array([[-3.0], [-3.0], [2.0], [2.0], [2.0], [2.0]])
    time, event = np.array([2, 4, 4, 2, 5, 6.0]), np.array([1, 2, 1, 2, 2, 0])
    weights = np.array([1.0, 2.0**-1074])
    with np.errstate(all="raise"):
        strict = find_best_split(X, time, event, 2, 1, splitrule="logrank", cause_weights=weights)
    assert strict == find_best_split(
        X, time, event, 2, 1, splitrule="logrank", cause_weights=weights
    )
    assert strict[0] == 0
