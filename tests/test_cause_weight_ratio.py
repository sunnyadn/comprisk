"""Cause weights are read as the simplest ratio of whole numbers that the
floats allow: each weight is the float nearest to a common scale times its
whole number."""

import math
import sys
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from comprisk._splits import _weight_ratio


def _rounds_to(value: Fraction, x: float) -> bool:
    """Whether the real number ``value`` rounds to the float ``x`` (ties to even)."""
    below = (Fraction(x) + Fraction(math.nextafter(x, 0.0))) / 2
    above = Fraction(x) + Fraction(math.ulp(x)) / 2
    even = int(x / math.ulp(x)) % 2 == 0
    if below < value < above:
        return True
    return even and value in (below, above)


def _compatible(weights, ratio) -> bool:
    """Whether some scale s makes every weight the float nearest to s * n."""
    ratio = [int(n) for n in ratio]
    w = [float(x) for x in weights]
    if any((n == 0) != (x == 0) for n, x in zip(ratio, w, strict=True)):
        return False
    pos = [(n, x) for n, x in zip(ratio, w, strict=True) if n]
    # The admissible scales of each weight form an interval; check the
    # intersection at its two end points and its middle.
    lows = [(Fraction(x) + Fraction(math.nextafter(x, 0.0))) / 2 / n for n, x in pos]
    highs = [(Fraction(x) + Fraction(math.ulp(x)) / 2) / n for n, x in pos]
    lo, hi = max(lows), min(highs)
    if lo > hi:
        return False
    return any(all(_rounds_to(s * n, x) for n, x in pos) for s in (lo, (lo + hi) / 2, hi))


def _reduced(ns):
    g = math.gcd(*ns)
    return [n // g for n in ns]


integer_weights = st.lists(st.integers(0, 40), min_size=2, max_size=6).filter(any)


@settings(max_examples=150, deadline=None)
@given(ns=integer_weights, scale=st.floats(1e-290, 1e290))
def test_whole_number_weights_are_recovered_at_any_scale(ns, scale):
    weights = [scale * n for n in ns]
    assert _weight_ratio(weights).tolist() == _reduced(ns)


@settings(max_examples=150, deadline=None)
@given(ns=integer_weights, exponent=st.integers(-1074, -1000))
def test_subnormal_weights_get_a_compatible_ratio_no_larger(ns, exponent):
    weights = [math.ldexp(n, exponent) for n in ns]
    if not any(weights):
        return
    ratio = _weight_ratio(weights)
    assert _compatible(weights, ratio)
    assert max(ratio) <= max(_reduced(ns))


@settings(max_examples=150, deadline=None)
@given(weights=st.lists(st.floats(0.0, 1e300), min_size=2, max_size=5).filter(any))
def test_ratio_is_compatible_and_does_not_depend_on_power_of_two_scaling(weights):
    ratio = _weight_ratio(weights)
    assert np.all(ratio >= 0)
    assert np.all((ratio == 0) == (np.asarray(weights) == 0))
    if np.all(ratio == np.rint(ratio)) and max(ratio) <= 2**20:
        assert _compatible(weights, ratio)
    halved = [math.ldexp(w, -3) for w in weights]
    normal = sys.float_info.min
    if all(w == 0 or h >= normal for w, h in zip(weights, halved, strict=True)):
        expected = (
            ratio if np.array_equal(ratio, np.rint(ratio)) and max(ratio) <= 2**20 else halved
        )
        np.testing.assert_array_equal(_weight_ratio(halved), expected)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([0.3, 0.1], [3, 1]),
        ([0.1, 0.2, 0.3], [1, 2, 3]),
        ([3 * 2.0**-40, 2.0**-40], [3, 1]),
        ([3e-322, 1e-322], [3, 1]),
        ([0.35000000000000003, 0.1], [7, 2]),
        ([5 * 0.07, 0.07], [5, 1]),
        ([1.5, 0.3], [5, 1]),
        ([0.0, 2.5, 0.5], [0, 5, 1]),
    ],
)
def test_written_weights_give_their_whole_number_ratio(weights, expected):
    assert _weight_ratio(weights).tolist() == expected


def test_weights_with_no_simple_ratio_are_used_as_they_are():
    u = 2.0**-53
    for weights in ([1 + 4 * u, 1.0], [0.123456789, 0.987654321], [2.0**52, 1e-300]):
        assert _weight_ratio(weights).tolist() == weights
