"""One split rule for every search: float bounds first, exact integer counts when
they cannot decide; zero numerator or variance never splits, ties go to scan
order. The bounds are derived in docs/equivalence-vs-rfsrc.md, "Rounding bounds
of the split rule"."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from numba import njit

EPS = float(np.finfo(np.float64).eps)


@njit(cache=True, nogil=True)
def stat_bounds(num, var, magnitude, n_terms):
    """``(stat, lo, hi, nonzero)`` for ``var > 0``; ``magnitude`` sums the numerator
    terms' absolute values. The exact statistic lies in ``[lo, hi]``; ``nonzero``
    means its numerator is certainly not zero."""
    err = (n_terms + 16) * 2.220446049250313e-16 * magnitude
    rel = (n_terms + 16) * 2.220446049250313e-16
    a = abs(num)
    low = a - err
    if low < 0.0:
        low = 0.0
    high = a + err
    stat = num * num / var
    lo = low * low / (var * (1.0 + rel))
    hi = high * high / (var * (1.0 - rel))
    return stat, lo, hi, a > err


def exact_sum(fractions) -> Fraction:
    """Sum of p/q over (p, q) pairs over one common denominator."""
    fractions = list(fractions)
    if not fractions:
        return Fraction(0)
    common = math.lcm(*(q for _, q in fractions))
    return Fraction(sum(p * (common // q) for p, q in fractions), common)


def exact_statistic(rule, A, AL, d, dl, weights=None):
    """Exact statistic from at-risk ``A``/``AL`` and events ``d``/``dl`` [cause, time], or
    None when zero. Rule 0: composite, Lau-inclusive, all causes pooled. Rule 1:
    standard risk set, ``weights`` over causes, causes without variance dropped."""
    A = [int(a) for a in A]
    AL = [int(a) for a in AL]
    n_causes, n_times = len(d), len(A)
    d = [[int(x) for x in row] for row in d]
    dl = [[int(x) for x in row] for row in dl]
    if rule == 0:
        d_any = [sum(d[k][t] for k in range(n_causes)) for t in range(n_times)]
        dl_any = [sum(dl[k][t] for k in range(n_causes)) for t in range(n_times)]
    num_sum = var_sum = Fraction(0)
    for k in range(n_causes):
        if rule == 1 and weights[k] == 0:
            continue
        num, var = [], []
        before = before_left = 0  # competing events strictly before t
        for t in range(n_times):
            a, al, dk, dlk = A[t], AL[t], d[k][t], dl[k][t]
            if rule == 0:
                ai, ali = a + before, al + before_left
                before += d_any[t] - dk
                before_left += dl_any[t] - dlk
            else:
                ai, ali = a, al
            if a == 0 or dk == 0:
                continue
            num.append((dlk * ai - dk * ali, ai))
            if a >= 2:
                var.append((dk * ali * (ai - ali) * (ai - dk), ai * ai * (ai - 1)))
        n_k, v_k = exact_sum(num), exact_sum(var)
        if rule == 0:
            num_sum += n_k
            var_sum += v_k
        elif v_k > 0:
            w = Fraction(float(weights[k]))
            num_sum += w * n_k
            var_sum += w * w * v_k
    if var_sum == 0 or num_sum == 0:
        return None
    return num_sum * num_sum / var_sum


def select(candidates, exact_of, key_of):
    """``(ident, stat)`` of the largest exact statistic among ``(ident, stat, lo, hi,
    nonzero)`` candidates in scan order, first on ties, or None. Equal ``key_of``
    means equal statistics, so only the first of a key is computed exactly."""
    floor = max((c[2] for c in candidates if c[4] is True), default=0.0)
    close = [c for c in candidates if c[4] is not False and c[3] > 0.0 and c[3] >= floor]
    if not close:
        return None
    if len(close) == 1 and close[0][4] is True:
        return close[0][0], close[0][1]
    firsts = {}
    nonzero = set()
    for c in close:
        key = key_of(c[0])
        firsts.setdefault(key, c)
        if c[4] is True:
            nonzero.add(key)
    if len(firsts) == 1 and nonzero:  # one statistic, certainly not zero
        return close[0][0], close[0][1]
    best = top = None
    for c in firsts.values():
        result = exact_of(c[0])
        if result is not None and (top is None or result > top):
            best, top = c[0], result
    if best is None:
        return None
    return best, float(top)


def side_key(AL, A, dl, d) -> bytes:
    """Key of a split from its left at-risk ``AL`` and events ``dl`` and the node's
    ``A`` and ``d`` ([cause, time] or [time]). The statistic depends only on the
    times with an event in ``d``, and a split and its mirror have the same
    statistic, so equal keys mean equal statistics."""
    d = np.asarray(d, dtype=np.int64)
    times = (d != 0).reshape(-1, d.shape[-1]).any(axis=0)
    left = [np.asarray(AL, dtype=np.int64)[times], np.asarray(dl, dtype=np.int64)[..., times]]
    total = [np.asarray(A, dtype=np.int64)[times], d[..., times]]
    a = b"".join(np.ascontiguousarray(x).tobytes() for x in left)
    b = b"".join(np.ascontiguousarray(t - x).tobytes() for x, t in zip(left, total, strict=True))
    return min(a, b)


def resolve_histogram_split(
    event_hist, at_risk, n_bin, cand_mask, min_samples_leaf, rule, cause, features=None
):
    """Exact ``(feature, bin, stat)`` from a node's histograms (``at_risk`` reverse
    cumulative over time), or ``(-1, 0, 0.0)``. ``features`` lists the rows that
    can still win, in scan order."""
    from comprisk._hist_splits import _feature_candidates

    event_hist = np.asarray(event_hist)
    at_risk = np.asarray(at_risk)
    n_bin = np.asarray(n_bin)
    n_causes = event_hist.shape[2]
    weights = None
    if rule == 1:
        weights = [0] * n_causes
        weights[cause - 1] = 1
    if features is None:
        features = range(event_hist.shape[0])
    totals = {}
    candidates = []
    for f in features:
        bins, stat, lo, hi, nonzero = _feature_candidates(
            event_hist[f],
            at_risk[f],
            n_bin[f],
            min_samples_leaf,
            np.ascontiguousarray(cand_mask[f]),
            rule,
            cause,
        )
        for i in range(len(bins)):
            nz = True if nonzero[i] else None
            candidates.append(((int(f), int(bins[i])), float(stat[i]), lo[i], hi[i], nz))

    def counts(ident):
        f, b = ident
        if f not in totals:
            totals[f] = (
                at_risk[f].sum(axis=0, dtype=np.int64),
                event_hist[f].sum(axis=0, dtype=np.int64),
            )
        A, d = totals[f]
        AL = at_risk[f, : b + 1].sum(axis=0, dtype=np.int64)
        dl = event_hist[f, : b + 1].sum(axis=0, dtype=np.int64)
        return A, AL, d, dl

    def exact_of(ident):
        A, AL, d, dl = counts(ident)
        return exact_statistic(rule, A, AL, d, dl, weights)

    def key_of(ident):
        A, AL, d, dl = counts(ident)
        if rule == 1:
            d, dl = d[cause - 1], dl[cause - 1]
        return side_key(AL, A, dl, d)

    chosen = select(candidates, exact_of, key_of)
    if chosen is None:
        return -1, 0, 0.0
    (f, b), stat = chosen
    return f, b, stat
