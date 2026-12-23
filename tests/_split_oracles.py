"""The split rule written out with Fractions, for tests."""

from fractions import Fraction
from itertools import pairwise

import numpy as np


def one_cause(cause, n_causes):
    return [int(k == cause) for k in range(1, n_causes + 1)]


def exact(time, event, left, rule, weights):
    """Exact statistic at the weights' binary values, or None when zero.
    ``time`` < 0 is never at risk. Rule 0: composite over the causes, Lau-inclusive
    risk sets. Rule 1: standard risk sets, causes without variance dropped."""
    observed = time >= 0
    num = var = Fraction(0)
    for k, w in enumerate(weights, start=1):
        if w == 0:
            continue
        n_k = v_k = Fraction(0)
        for m in np.unique(time[observed]):
            standard = observed & (time >= m)
            risk = standard
            if rule == 0:  # competing events before m stay at risk
                risk = standard | (observed & (time < m) & (event > 0) & (event != k))
            ar, arl = int(risk.sum()), int((risk & left).sum())
            dk = int(((time == m) & (event == k)).sum())
            dl = int(((time == m) & (event == k) & left).sum())
            if dk == 0:
                continue
            n_k += dl - Fraction(dk * arl, ar)
            if standard.sum() >= 2:
                v_k += Fraction(dk * arl * (ar - arl) * (ar - dk), ar * ar * (ar - 1))
        if rule == 0 or v_k > 0:
            w = Fraction(float(w))
            num += w * n_k
            var += w * w * v_k
    if var == 0 or num == 0:
        return None
    return num * num / var


def first_best(found):
    """(ident, stat) of the first largest exact statistic, or None."""
    found = [c for c in found if c[1] is not None]
    if not found:
        return None
    top = max(c[1] for c in found)
    return next(c for c in found if c[1] == top)


def reference_oracle(X, time, event, rule, weights):
    """((feature, threshold), stat) over every midpoint, or None."""
    found = []
    for feat in range(X.shape[1]):
        for lo, hi in pairwise(np.unique(X[:, feat])):
            t = float(lo + (hi - lo) / 2)
            found.append(((feat, t), exact(time, event, X[:, feat] <= t, rule, weights)))
    return first_best(found)
