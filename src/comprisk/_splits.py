"""Split statistics and best-split search for reference-mode trees.

Composite log-rank (``splitrule="logrankCR"`` in the randomForestSRC
vocabulary) is implemented as a single pooled standardized statistic:

    L = (sum_k num_k)^2 / sum_k var_k

where num_k and var_k are the cause-specific log-rank numerator and
variance contributions.  This matches rfSRC 3.6.1 `logRankCR`
(SURV_CR_LAU) for the cause-combination rule — signed numerators pool
across causes before squaring, so cancellation across causes reshapes the
argmax.  See `docs/superpowers/specs/2026-04-18-p2.5-logrankcr-derivation.md`.

The per-cause numerator and variance use the Lau-inclusive at-risk
convention: for cause k at time m, the risk set adds back all subjects
who had a competing-cause (r != k) event strictly before m.  This is
the subdistribution-style risk set studied by Gray (1988), Fine-Gray
(1999), and Lau et al. (2009).  The variance-accumulation guard
remains on the standard parent at-risk count ``nP(m) >= 2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from comprisk._binning import split_midpoints
from comprisk._estimators import reverse_cumsum, scale_by_power_of_two


@dataclass
class _TimeBinning:
    """Precomputed time-axis data reused across every candidate split in a node."""

    order: np.ndarray  # argsort(time) — indices into original arrays
    event_sorted: np.ndarray  # event codes sorted by time
    inverse: np.ndarray  # per-sample bin index in sorted order
    n_times: int  # number of unique times
    n_total: np.ndarray  # samples per bin, shape (n_times,)
    d_any: np.ndarray  # any-event count per bin, shape (n_times,)


def bin_times(time: np.ndarray, event: np.ndarray) -> _TimeBinning:
    """Build the per-node time binning used by every split-statistic call."""
    order = np.argsort(time, kind="stable")
    event_sorted = event[order]
    _, inverse = np.unique(time[order], return_inverse=True)
    n_times = int(inverse.max()) + 1 if len(inverse) else 0
    n_total = np.bincount(inverse, minlength=n_times).astype(np.float64)
    d_any = np.bincount(
        inverse,
        weights=(event_sorted > 0).astype(np.float64),
        minlength=n_times,
    )
    return _TimeBinning(order, event_sorted, inverse, n_times, n_total, d_any)


def _logrank_components(tb: _TimeBinning, left_mask: np.ndarray, cause: int) -> tuple[float, float]:
    """Cause-specific log-rank numerator and variance, pre-pooling.

    Uses the Lau-inclusive at-risk set: for cause k at time m,
    subjects who had a competing-cause event strictly before m are
    added back to the risk set.  Matches rfSRC's
    ``nodeParentInclusiveAtRisk`` / ``nodeLeftInclusiveAtRisk`` under
    splitrule="logrankCR" (SURV_CR_LAU).

    Returns ``(numerator, variance_sum)``.  Callers that want the
    per-cause chi-squared compute ``numerator ** 2 / variance_sum``;
    callers that want the pooled statistic sum these components across
    causes before forming the ratio.
    """
    if left_mask.all() or (~left_mask).all():
        return 0.0, 0.0

    left_sorted = left_mask[tb.order].astype(np.float64)
    is_cause = (tb.event_sorted == cause).astype(np.float64)
    is_any_event = (tb.event_sorted > 0).astype(np.float64)

    d = np.bincount(tb.inverse, weights=is_cause, minlength=tb.n_times)
    d_left = np.bincount(tb.inverse, weights=is_cause * left_sorted, minlength=tb.n_times)
    d_any_left = np.bincount(tb.inverse, weights=is_any_event * left_sorted, minlength=tb.n_times)
    n_left = np.bincount(tb.inverse, weights=left_sorted, minlength=tb.n_times)

    at_risk = reverse_cumsum(tb.n_total)
    at_risk_left = reverse_cumsum(n_left)

    # Lau-inclusive at-risk: add back competing-cause events that happened
    # strictly before time m.  cumsum(x) - x gives the strict-prefix sum.
    other = tb.d_any - d
    other_left = d_any_left - d_left
    at_risk_inc = at_risk + (np.cumsum(other) - other)
    at_risk_left_inc = at_risk_left + (np.cumsum(other_left) - other_left)

    # Numerator: no variance-style guard needed here; at-risk >= 1 is
    # guaranteed by construction of the time bins (every bin has at least
    # one observed subject), so the division is always defined.
    expected = d * at_risk_left_inc / at_risk_inc
    numerator = float((d_left - expected).sum())

    # Variance: guarded by standard parent at-risk >= 2.
    # With the Lau-inclusive values, nPinc >= nP >= 2 so (nPinc - 1) >= 1.
    valid = at_risk >= 2
    d_v = d[valid]
    arinc_v = at_risk_inc[valid]
    arlinc_v = at_risk_left_inc[valid]

    variance = (
        d_v * arlinc_v * (arinc_v - arlinc_v) * (arinc_v - d_v) / (arinc_v**2 * (arinc_v - 1))
    )
    variance_sum = float(variance.sum())

    return numerator, variance_sum


def _logrank_components_std(
    tb: _TimeBinning, left_mask: np.ndarray, cause: int
) -> tuple[float, float]:
    """Cause-specific log-rank numerator and variance using the STANDARD at-risk set.

    Unlike ``_logrank_components`` (Lau-inclusive), subjects with a
    competing-cause event at time *t* are **removed** from the risk set
    at times > t.  This is the convention used by rfSRC's
    ``splitrule="logrank"`` setting.

    Returns ``(numerator, variance_sum)``.
    """
    num, var, _ = _logrank_parts_std(tb, left_mask, cause)
    return num, var


def _logrank_parts_std(
    tb: _TimeBinning, left_mask: np.ndarray, cause: int
) -> tuple[float, float, float]:
    """``_logrank_components_std`` plus the sum of the absolute terms of the numerator.

    The numerator is a sum of observed-minus-expected counts. Its rounding
    error is bounded relative to the third value, not relative to itself.
    """
    if left_mask.all() or (~left_mask).all():
        return 0.0, 0.0, 0.0

    left_sorted = left_mask[tb.order].astype(np.float64)
    is_cause = (tb.event_sorted == cause).astype(np.float64)

    d = np.bincount(tb.inverse, weights=is_cause, minlength=tb.n_times)
    d_left = np.bincount(tb.inverse, weights=is_cause * left_sorted, minlength=tb.n_times)
    n_left = np.bincount(tb.inverse, weights=left_sorted, minlength=tb.n_times)

    at_risk = reverse_cumsum(tb.n_total)
    at_risk_left = reverse_cumsum(n_left)

    expected = d * at_risk_left / at_risk  # at_risk >= 1 by construction of time bins
    numerator = float((d_left - expected).sum())
    magnitude = float((d_left + expected).sum())

    valid = at_risk >= 2
    d_v = d[valid]
    ar_v = at_risk[valid]
    arl_v = at_risk_left[valid]

    variance = d_v * arl_v * (ar_v - arl_v) * (ar_v - d_v) / (ar_v**2 * (ar_v - 1))
    variance_sum = float(variance.sum())

    return numerator, variance_sum, magnitude


def _sum_sorted(parts: list[float]) -> float:
    """Sum in ascending order, so a sum over causes does not depend on how the
    causes are numbered (floating-point addition is not associative)."""
    total = 0.0
    for v in sorted(parts):
        total += v
    return total


def cause_specific_log_rank_statistic(
    tb: _TimeBinning,
    left_mask: np.ndarray,
    cause: int = 1,
    weights: np.ndarray | None = None,
    n_causes: int | None = None,
) -> float:
    """Cause-specific log-rank statistic with optional cause weights.

    Matches rfSRC 3.6.1 ``splitrule="logrank"`` (SURV_LR):
    - standard at-risk (competing events remove subjects from the cause-k risk set);
    - single cause: ``num_k² / var_k`` for the given ``cause``;
    - weighted: ``(Σ_k w_k · num_k)² / (Σ_k w_k² · var_k)``.

    Parameters
    ----------
    tb : _TimeBinning
        Precomputed bin times.
    left_mask : np.ndarray
        Boolean left-child indicator.
    cause : int, default=1
        Used only when ``weights is None``.
    weights : np.ndarray or None, default=None
        Cause weight vector of length ``n_causes``. If given, ``cause`` is ignored.
    n_causes : int or None, default=None
        Required when ``weights`` is given. Total number of causes.
    """
    if left_mask.all() or (~left_mask).all():
        return 0.0
    if weights is None:
        num, var = _logrank_components_std(tb, left_mask, cause=cause)
        if var < 1e-12:
            return 0.0
        return float(num * num / var)
    if n_causes is None:
        raise ValueError("n_causes is required when weights is given")
    if len(weights) != n_causes:
        raise ValueError(f"len(weights)={len(weights)} must equal n_causes={n_causes}")
    stat, _, _, nonzero = _weighted_log_rank(tb, left_mask, weights)
    if nonzero is None and _exact_weighted_log_rank(tb, left_mask, weights) is None:
        return 0.0
    return stat


# Weights whose entries differ by at most this relative amount are treated as
# the same weights, so [5, 1] and [1.5, 0.3] give the same splits.
_SAME_WEIGHTS = 2.0**-40


def _weighted_log_rank(
    tb: _TimeBinning, left_mask: np.ndarray, weights: np.ndarray
) -> tuple[float, float, float, bool | None]:
    """Weighted cause-specific log-rank statistic with bounds for split selection.

    Returns ``(stat, lo, hi, nonzero)``. The exact statistic lies in
    ``[lo, hi]``, and ``hi`` also covers a change of every weight by
    ``_SAME_WEIGHTS``. ``nonzero`` is None when only `_exact_weighted_log_rank`
    can tell whether the numerator is zero within that change.
    """
    eps = np.finfo(np.float64).eps
    # A cause with no variance contributes no contrast. An arbitrarily
    # large weight on it must not erase the other causes on scaling.
    parts = []
    for k, weight in enumerate(weights, start=1):
        num, var, magnitude = _logrank_parts_std(tb, left_mask, cause=k)
        if var > 0 and weight != 0:
            parts.append((float(weight), num, var, magnitude))
    if not parts:
        return 0.0, 0.0, 0.0, False
    weight, num, var, magnitude = (
        np.array(col, dtype=np.float64) for col in zip(*parts, strict=True)
    )
    weight = scale_by_power_of_two(weight)
    if np.min(np.abs(weight)) < 2.0**-400:  # w * w may underflow
        return 0.0, 0.0, math.inf, None
    terms = weight * num
    num_sum = _sum_sorted(terms.tolist())
    var_sum = _sum_sorted((weight * weight * var).tolist())
    cancel = _sum_sorted(np.abs(terms).tolist())
    # Rounding bounds: n operations per numerator term, relative for sums of
    # positive terms. Twice the usual unit roundoff, to stay conservative.
    n = tb.n_times + len(parts) + 16
    num_err = n * eps * float(np.sum(np.abs(weight) * magnitude))
    var_rel = n * eps
    d = _SAME_WEIGHTS
    slack = d * (cancel + num_err)
    if abs(num_sum) - num_err > slack:
        nonzero: bool | None = True
    elif abs(num_sum) + num_err <= d * (cancel - num_err):
        return 0.0, 0.0, 0.0, False
    else:
        nonzero = None
    low = max(abs(num_sum) - num_err - slack, 0.0)
    high = abs(num_sum) + num_err + slack
    lo = low * low / (var_sum * (1 + var_rel) * (1 + d) ** 2)
    hi = high * high / (var_sum * (1 - var_rel) * (1 - d) ** 2)
    return float(num_sum * num_sum / var_sum), lo, hi, nonzero


def _exact_weighted_log_rank(
    tb: _TimeBinning, left_mask: np.ndarray, weights
) -> tuple[Fraction, Fraction] | None:
    """Exact statistic and its upper end under a ``_SAME_WEIGHTS`` change of
    the weights, from the integer counts. None when the numerator is zero
    within that change."""
    left = left_mask[tb.order]
    ar_all = reverse_cumsum(tb.n_total).astype(np.int64)
    arl_all = reverse_cumsum(np.bincount(tb.inverse, weights=left, minlength=tb.n_times)).astype(
        np.int64
    )
    num_sum = var_sum = cancel = Fraction(0)
    for k, weight in enumerate(weights, start=1):
        is_cause = tb.event_sorted == k
        d = np.bincount(tb.inverse, weights=is_cause, minlength=tb.n_times)
        d_left = np.bincount(tb.inverse, weights=is_cause & left, minlength=tb.n_times)
        m = d > 0
        rows = zip(
            d[m].astype(np.int64).tolist(),
            d_left[m].astype(np.int64).tolist(),
            ar_all[m].tolist(),
            arl_all[m].tolist(),
            strict=True,
        )
        num, var = [], []
        for dk, dl, ar, arl in rows:
            num.append((dl * ar - dk * arl, ar))
            if ar >= 2:
                var.append((dk * arl * (ar - arl) * (ar - dk), ar * ar * (ar - 1)))
        variance = _exact_sum(var)
        if variance > 0 and weight != 0:
            w = Fraction(float(weight))
            term = w * _exact_sum(num)
            num_sum += term
            cancel += abs(term)
            var_sum += w * w * variance
    d = Fraction(_SAME_WEIGHTS)
    if var_sum == 0 or abs(num_sum) <= d * cancel:
        return None
    high = abs(num_sum) + d * cancel
    return num_sum * num_sum / var_sum, high * high / (var_sum * (1 - d) ** 2)


def _exact_sum(fractions: list[tuple[int, int]]) -> Fraction:
    """Sum of p/q over (p, q) pairs over one common denominator."""
    if not fractions:
        return Fraction(0)
    common = math.lcm(*(q for _, q in fractions))
    return Fraction(sum(p * (common // q) for p, q in fractions), common)


def composite_log_rank_statistic(tb: _TimeBinning, left_mask: np.ndarray, n_causes: int) -> float:
    """Composite log-rank statistic (pooled standardized across causes).

    ``L = (sum_k num_k)^2 / sum_k var_k`` where num_k and var_k are the
    cause-specific log-rank numerator and variance for cause k.  Matches
    rfSRC 3.6.1 `logRankCR` (SURV_CR_LAU) for the cause-combination rule;
    the signed numerators pool across causes before squaring, so
    cancellation across causes can reshape the argmax.
    """
    if left_mask.all() or (~left_mask).all():
        return 0.0
    parts = [_logrank_components(tb, left_mask, cause=k) for k in range(1, n_causes + 1)]
    num_sum = _sum_sorted([num for num, _ in parts])
    var_sum = _sum_sorted([var for _, var in parts])
    if var_sum < 1e-12:
        return 0.0
    return float(num_sum * num_sum / var_sum)


def find_best_split(
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_causes: int,
    min_samples_leaf: int,
    *,
    splitrule: str = "logrankCR",
    cause: int = 1,
    cause_weights: np.ndarray | None = None,
    nsplit: int = 0,
    rng: np.random.RandomState | None = None,
) -> tuple[int, float, float]:
    """Search for the best split on X.

    ``splitrule="logrankCR"`` uses the pooled composite log-rank
    (Lau-inclusive at-risk). ``splitrule="logrank"`` uses the
    cause-specific log-rank (standard at-risk), with optional weight
    vector across causes via ``cause_weights``.

    ``nsplit=0`` (default) exhaustively evaluates every midpoint between
    consecutive sorted unique values of each feature. ``nsplit > 0``
    draws ``nsplit`` candidate split points uniformly without replacement
    from the midpoints between consecutive sorted unique values of each
    feature (rfSRC-style sampling-without-replacement at the node, up to
    a midpoint-vs-observed-value convention). Requires ``rng`` when
    ``nsplit > 0``.

    Returns
    -------
    (feature, threshold, statistic) — feature is -1 if no valid split exists;
    threshold is the midpoint between consecutive unique values; statistic
    is the split criterion value at the chosen split.

    Tie-breaking: lower feature index wins, then lower threshold. With
    ``cause_weights``, a split ties with the best one if a change of every
    weight by ``_SAME_WEIGHTS`` lets it reach the best statistic.
    """
    if splitrule not in ("logrankCR", "logrank"):
        raise ValueError(f"splitrule must be 'logrankCR' or 'logrank'; got {splitrule!r}")
    if nsplit < 0:
        raise ValueError(f"nsplit must be >= 0; got {nsplit}")
    if nsplit > 0 and rng is None:
        raise ValueError("nsplit > 0 requires an rng")

    n_samples, n_features = X.shape
    best_stat = 0.0
    best_feature = -1
    best_threshold = -1.0

    tb = bin_times(time, event)
    weighted = splitrule == "logrank" and cause_weights is not None
    if weighted:
        if len(cause_weights) != n_causes:
            raise ValueError(f"len(weights)={len(cause_weights)} must equal n_causes={n_causes}")
        candidates_seen: list[tuple[int, float, float, float, float, bool | None]] = []

    def score(left_mask: np.ndarray) -> float:
        if splitrule == "logrankCR":
            return composite_log_rank_statistic(tb, left_mask, n_causes)
        return cause_specific_log_rank_statistic(tb, left_mask, cause=cause)

    for feat in range(n_features):
        col = X[:, feat]
        unique_vals = np.unique(col)
        if len(unique_vals) < 2:
            continue
        midpoints_all = split_midpoints(unique_vals, left_inclusive=True)
        if nsplit > 0:
            # rfSRC semantics: sample `nsplit` distinct observed unique values
            # without replacement, excluding the max. We sample from midpoints
            # between consecutive sorted uniques — there are (n_unique - 1) of
            # them, same cardinality as rfSRC's pool (observed values excluding
            # max), and the split boundaries are semantically equivalent.
            k = min(nsplit, len(midpoints_all))
            candidates = rng.choice(midpoints_all, size=k, replace=False)
        else:
            candidates = midpoints_all

        for t in candidates:
            left_mask = col <= t
            n_left = int(left_mask.sum())
            n_right = n_samples - n_left
            if n_left < min_samples_leaf or n_right < min_samples_leaf:
                continue
            if weighted:
                stat, lo, hi, nonzero = _weighted_log_rank(tb, left_mask, cause_weights)
                if nonzero is not False:
                    candidates_seen.append((feat, float(t), stat, lo, hi, nonzero))
                continue
            stat = score(left_mask)
            if stat > best_stat:
                best_stat = stat
                best_feature = feat
                best_threshold = float(t)

    if weighted and candidates_seen:
        best = _select_weighted(candidates_seen, X, tb, cause_weights)
        if best is not None:
            best_feature, best_threshold, best_stat = best

    return best_feature, best_threshold, best_stat


def _select_weighted(candidates, X, tb, weights) -> tuple[int, float, float] | None:
    """The split with the largest exact statistic, or the first in scan order
    that reaches it when every weight may change by ``_SAME_WEIGHTS``.

    Bounds from floating point settle the usual case. Candidates they cannot
    separate are compared exactly, so the choice does not depend on the units
    of the weights.
    """
    floor = max((c[3] for c in candidates if c[5]), default=0.0)
    close = [c for c in candidates if c[4] >= floor]
    if len(close) == 1 and close[0][5]:
        return close[0][0], close[0][1], close[0][2]
    exact = []
    for feat, t, stat, *_ in close:
        result = _exact_weighted_log_rank(tb, X[:, feat] <= t, weights)
        if result is not None:
            exact.append((feat, t, stat, *result))
    if not exact:
        return None
    top = max(c[3] for c in exact)
    feat, t, stat, *_ = next(c for c in exact if c[4] >= top)
    return feat, t, stat
