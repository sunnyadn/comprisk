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
from comprisk._split_decision import exact_statistic, select, side_key, stat_bounds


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


def _logrank_parts_lau(
    tb: _TimeBinning, left_mask: np.ndarray, cause: int
) -> tuple[float, float, float]:
    """Cause-specific log-rank numerator, variance and the numerator terms'
    absolute sum, with the Lau-inclusive risk set (competing events stay at
    risk), as rfSRC ``logrankCR``. The variance is guarded on standard ``nP >= 2``."""
    if left_mask.all() or (~left_mask).all():
        return 0.0, 0.0, 0.0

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

    # Every time bin has at least one observed subject, so at-risk >= 1.
    expected = d * at_risk_left_inc / at_risk_inc
    numerator = float((d_left - expected).sum())
    magnitude = float((d_left + expected).sum())

    valid = at_risk >= 2
    d_v = d[valid]
    arinc_v = at_risk_inc[valid]
    arlinc_v = at_risk_left_inc[valid]
    variance = (
        d_v * arlinc_v * (arinc_v - arlinc_v) * (arinc_v - d_v) / (arinc_v**2 * (arinc_v - 1))
    )
    return numerator, float(variance.sum()), magnitude


def _logrank_parts_std(
    tb: _TimeBinning, left_mask: np.ndarray, cause: int
) -> tuple[float, float, float]:
    """Cause-specific log-rank numerator, variance and the numerator terms'
    absolute sum, with the standard risk set, as rfSRC ``logrank``.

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
    """Exact cause log-rank statistic, rounded once, as rfSRC 3.6.1
    ``splitrule="logrank"``: standard risk set, ``(Σ_k w_k num_k)² / Σ_k w_k² var_k``.
    Without ``weights``, the single ``cause`` (weight 1 on it)."""
    if left_mask.all() or (~left_mask).all():
        return 0.0
    if weights is None:
        n_causes = max(int(tb.event_sorted.max(initial=0)), cause)
        weights = np.zeros(n_causes)
        weights[cause - 1] = 1.0
    elif n_causes is None:
        raise ValueError("n_causes is required when weights is given")
    if len(weights) != n_causes:
        raise ValueError(f"len(weights)={len(weights)} must equal n_causes={n_causes}")
    weights = np.asarray(weights, dtype=np.float64)
    exact = _exact_weighted_log_rank(tb, left_mask, weights)
    return 0.0 if exact is None else float(exact)


def _weighted_log_rank(
    tb: _TimeBinning, left_mask: np.ndarray, weights: np.ndarray
) -> tuple[float, float, float, bool | None]:
    """Weighted cause-specific log-rank statistic with bounds for split selection.

    ``weights`` are used at their exact binary values. Returns
    ``(stat, lo, hi, nonzero)``. The exact statistic lies in ``[lo, hi]``. ``nonzero`` is True
    when its numerator is certainly not zero, and None when only
    `_exact_weighted_log_rank` can tell.
    """
    eps = np.finfo(np.float64).eps
    # A cause with no variance contributes no contrast. An arbitrarily
    # large weight on it must not erase the other causes on scaling.
    parts = []
    for k, weight in enumerate(weights, start=1):
        if weight == 0:
            continue
        num, var, magnitude = _logrank_parts_std(tb, left_mask, cause=k)
        if var > 0:
            parts.append((float(weight), num, var, magnitude))
    if not parts:
        return 0.0, 0.0, 0.0, False
    if len(parts) == 1:  # one cause: the weight cancels from the statistic
        _, num, var, magnitude = parts[0]
        stat, lo, hi, nonzero = stat_bounds(num, var, magnitude, tb.n_times)
        return float(stat), float(lo), float(hi), True if nonzero else None
    weight, num, var, magnitude = (
        np.array(col, dtype=np.float64) for col in zip(*parts, strict=True)
    )
    weight = scale_by_power_of_two(weight)
    if np.min(np.abs(weight)) < 2.0**-400:  # w * w may underflow
        return 0.0, 0.0, math.inf, None
    terms = weight * num
    num_sum = _sum_sorted(terms.tolist())
    var_sum = _sum_sorted((weight * weight * var).tolist())
    # Rounding bounds: n operations per numerator term, relative for sums of
    # positive terms. Twice the usual unit roundoff, to stay conservative.
    n = tb.n_times + len(parts) + 16
    num_err = n * eps * float(np.sum(np.abs(weight) * magnitude))
    var_rel = n * eps
    nonzero = True if abs(num_sum) > num_err else None
    low = max(abs(num_sum) - num_err, 0.0)
    high = abs(num_sum) + num_err
    lo = low * low / (var_sum * (1 + var_rel))
    hi = high * high / (var_sum * (1 - var_rel))
    return float(num_sum * num_sum / var_sum), lo, hi, nonzero


def _exact_weighted_log_rank(tb: _TimeBinning, left_mask: np.ndarray, weights) -> Fraction | None:
    """Exact statistic for the exact binary values of ``weights``, from the
    integer counts. None when the numerator is zero."""
    A, AL, d, dl = _node_counts(tb, left_mask, len(weights))
    return exact_statistic(1, A, AL, d, dl, weights)


def composite_log_rank_statistic(tb: _TimeBinning, left_mask: np.ndarray, n_causes: int) -> float:
    """Composite log-rank ``(Σ_k num_k)² / Σ_k var_k`` with Lau-inclusive risk
    sets, as rfSRC 3.6.1 ``logRankCR``: signed numerators pool before squaring."""
    return _composite_bounds(tb, left_mask, n_causes)[0]


def _composite_bounds(
    tb: _TimeBinning, left_mask: np.ndarray, n_causes: int
) -> tuple[float, float, float, bool | None]:
    """``(stat, lo, hi, nonzero)`` of the composite statistic, as `_weighted_log_rank`."""
    if left_mask.all() or (~left_mask).all():
        return 0.0, 0.0, 0.0, False
    parts = [_logrank_parts_lau(tb, left_mask, cause=k) for k in range(1, n_causes + 1)]
    var_sum = _sum_sorted([var for _, var, _ in parts])
    if var_sum <= 0.0:  # each variance term is >= 0, so the exact variance is 0
        return 0.0, 0.0, 0.0, False
    num_sum = _sum_sorted([num for num, _, _ in parts])
    magnitude = _sum_sorted([mag for _, _, mag in parts])
    stat, lo, hi, nonzero = stat_bounds(num_sum, var_sum, magnitude, (tb.n_times + 1) * n_causes)
    return float(stat), float(lo), float(hi), True if nonzero else None


def _node_counts(tb: _TimeBinning, left_mask: np.ndarray, n_causes: int):
    """Integer at-risk ``A``, ``AL`` and events ``d``, ``dl`` [cause, time] of a split."""
    left = left_mask[tb.order]
    A = reverse_cumsum(tb.n_total.astype(np.int64))
    AL = reverse_cumsum(
        np.bincount(tb.inverse, weights=left, minlength=tb.n_times).astype(np.int64)
    )
    d = np.empty((n_causes, tb.n_times), dtype=np.int64)
    dl = np.empty((n_causes, tb.n_times), dtype=np.int64)
    for k in range(n_causes):
        is_cause = tb.event_sorted == k + 1
        d[k] = np.bincount(tb.inverse, weights=is_cause, minlength=tb.n_times)
        dl[k] = np.bincount(tb.inverse, weights=is_cause & left, minlength=tb.n_times)
    return A, AL, d, dl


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
    ``cause_weights``, statistics are compared exactly at the weights'
    binary values, so exactly proportional weights select the same split.
    """
    if splitrule not in ("logrankCR", "logrank"):
        raise ValueError(f"splitrule must be 'logrankCR' or 'logrank'; got {splitrule!r}")
    if nsplit < 0:
        raise ValueError(f"nsplit must be >= 0; got {nsplit}")
    if nsplit > 0 and rng is None:
        raise ValueError("nsplit > 0 requires an rng")

    n_samples, n_features = X.shape
    tb = bin_times(time, event)
    if splitrule == "logrank":
        # A single cause is the weight vector with one nonzero entry, so
        # cause=k and that vector choose by the same exact rule.
        if cause_weights is None:
            cause_weights = np.zeros(n_causes)
            cause_weights[cause - 1] = 1.0
        elif len(cause_weights) != n_causes:
            raise ValueError(f"len(weights)={len(cause_weights)} must equal n_causes={n_causes}")
        weights = np.asarray(cause_weights, dtype=np.float64)

        def bounds(left_mask):
            return _weighted_log_rank(tb, left_mask, weights)

        def exact(left_mask):
            return _exact_weighted_log_rank(tb, left_mask, weights)

        causes = [k for k in range(n_causes) if weights[k] != 0]
    else:

        def bounds(left_mask):
            return _composite_bounds(tb, left_mask, n_causes)

        def exact(left_mask):
            return exact_statistic(0, *_node_counts(tb, left_mask, n_causes))

        causes = list(range(n_causes))

    candidates = []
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
            thresholds = rng.choice(midpoints_all, size=k, replace=False)
        else:
            thresholds = midpoints_all

        for t in thresholds:
            left_mask = col <= t
            n_left = int(left_mask.sum())
            if n_left < min_samples_leaf or n_samples - n_left < min_samples_leaf:
                continue
            stat, lo, hi, nonzero = bounds(left_mask)
            if nonzero is not False:
                candidates.append(((feat, float(t)), stat, lo, hi, nonzero))

    def mask_of(ident):
        feat, t = ident
        return X[:, feat] <= t

    def key_of(ident):
        A, AL, d, dl = _node_counts(tb, mask_of(ident), n_causes)
        return side_key(AL, A, dl[causes], d[causes])

    chosen = select(candidates, lambda ident: exact(mask_of(ident)), key_of)
    if chosen is None:
        return -1, -1.0, 0.0
    (feat, t), stat = chosen
    return feat, t, stat
