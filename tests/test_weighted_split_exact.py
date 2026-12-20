"""Weighted logrank splits against an exact oracle written with Fractions."""

from fractions import Fraction
from itertools import pairwise

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from comprisk._splits import _SAME_WEIGHTS, _weighted_log_rank, bin_times, find_best_split

SAME = Fraction(_SAME_WEIGHTS)


def exact(time, event, left, weights):
    """Exact statistic and its upper end when every weight may change by
    _SAME_WEIGHTS, or None when the numerator is zero within that change."""
    num = var = cancel = Fraction(0)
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
            cancel += abs(w * n_k)
            var += w * w * v_k
    if var == 0 or abs(num) <= SAME * cancel:
        return None
    return num * num / var, (abs(num) + SAME * cancel) ** 2 / (var * (1 - SAME) ** 2)


def oracle(X, time, event, weights):
    found = []
    for feat in range(X.shape[1]):
        values = np.unique(X[:, feat])
        for lo, hi in pairwise(values):
            t = lo + (hi - lo) / 2
            result = exact(time, event, X[:, feat] <= t, weights)
            if result is not None:
                found.append((feat, float(t), *result))
    if not found:
        return -1, -1.0
    top = max(c[2] for c in found)
    feat, t, _, _ = next(c for c in found if c[3] >= top)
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


units = st.sampled_from([1.0, 0.1, 0.3, 0.7, 1.3, 7e-9])
ints = st.lists(st.integers(-4, 4), min_size=3, max_size=3)


@settings(max_examples=300, deadline=None)
@given(sample(30, 1), ints, units)
def test_float_bounds_enclose_the_exact_statistic(d, ints, unit):
    X, time, event = (np.array(v, dtype=float) for v in d)
    event = event.astype(int)
    left = X[:, 0] == 0
    if left.all() or not left.any():
        return
    weights = [i * unit for i in ints]
    _, lo, hi, nonzero = _weighted_log_rank(bin_times(time, event), left, weights)
    result = exact(time, event, left, weights)
    if result is None:
        assert nonzero is not True
    else:
        assert nonzero is not False
        assert Fraction(lo) <= result[0] <= result[1] <= Fraction(hi)


@settings(max_examples=200, deadline=None)
@given(sample(10, 2), ints, units)
def test_weighted_split_matches_exact_oracle_in_any_units(d, ints, unit):
    X, time, event = (np.array(v, dtype=float) for v in d)
    event = event.astype(int)
    weights = [i * unit for i in ints]
    expected = oracle(X, time, event, weights)
    assert best(X, time, event, weights) == expected
    for scale in (1.5, 2.0**-60, 2.0**60):
        assert best(X, time, event, [w * scale for w in weights]) == expected
    assert best(X, time, event, [float(i) for i in ints]) == expected
