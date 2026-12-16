"""Weighted risk sets of the Fine-Gray partial likelihood.

Shared by :mod:`comprisk.fine_gray`, :mod:`comprisk.penalized_fine_gray` and
:mod:`comprisk.cause_specific_cox`: the risk sets of one data set, computed
once per fit (:class:`RiskSetContext`: its censoring weights, which subjects
enter the cause-of-interest risk sets, and the centre of the design), their sums with one offset (:func:`_psh_working`,
:class:`_PLAlong`), or per risk set on the log scale with centred moments
when the linear predictors are too far apart for one offset or a second
moment minus a squared mean would cancel (:func:`_stable_risk_sets`), the
Newton line search (:func:`_armijo_step`) and the separation test
(:meth:`_PLAlong.separated`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import NamedTuple

import numpy as np
from numba import njit


def _is_competing(event: np.ndarray, cause: int) -> np.ndarray:
    """Subjects with an event other than the cause of interest (0 is censoring)."""
    return (event != cause) & (event != 0)


def _risk_set_members(
    time: np.ndarray,
    event: np.ndarray,
    cause: int,
    event_times: np.ndarray,
    cg_index: np.ndarray,
    g_e: np.ndarray,
):
    """Subjects that enter at least one cause-of-interest risk set.

    Everyone still followed at the first event time, and every competing-event
    subject whose IPCW weight is positive at a later event time: with the
    censoring strata ``cg_index`` and ``G`` at the event times ``g_e``, its
    stratum must still be followed there. A subject censored before the first
    event enters none. Every argument is required: the strata and ``G`` decide
    who is a member, so leaving them out must fail rather than give another
    definition. Without censoring weights (the Cox fit), pass the unit weights
    of one stratum explicitly. Call it through :meth:`RiskSetContext.build`.
    """
    enters = _is_competing(event, cause)
    if enters.any():
        fe = np.searchsorted(event_times, time[enters], side="right")
        later = fe < event_times.size
        w = np.zeros(fe.size, dtype=bool)
        w[later] = g_e[fe[later], cg_index[enters][later]] > 0.0
        enters[enters] = w
    if event_times.size:
        enters |= time >= event_times[0]
    return enters if enters.any() else np.ones_like(enters)


@dataclass(frozen=True, eq=False)
class RiskSetContext:
    """The weighted risk sets of one data set, computed once per fit.

    Holds the data that define the risk sets (times, internal event codes,
    censoring strata, the cause, the event-time grid and the censoring
    weights ``G`` at the event times ``g_e`` and at the subjects' own times
    ``g_s``), which subjects enter some risk set (``members``,
    :func:`_risk_set_members`), and where the fit centres the columns of its
    design (``centre``, :func:`_shift_centre`; ``None`` for a context built
    without a design). Every consumer (the fits, standardisation, the
    baseline hazard, the score residuals, the stable sums, the
    cross-validation scores) takes the membership and centre from here, so
    none can derive them with other arguments. A different data set, such as
    a cross-validation training fold, has its own weights and members and
    needs its own context, built from its own rows.
    """

    time: np.ndarray
    event: np.ndarray
    cg_index: np.ndarray
    cause: int
    event_times: np.ndarray
    g_e: np.ndarray  # (n_e, ncg): G_k(t_e-)
    g_s: np.ndarray  # (n,): G_k(T_i-) in subject i's stratum
    members: np.ndarray  # (n,) bool
    centre: np.ndarray | None

    @classmethod
    def build(cls, time, event, cg_index, cause, event_times, g_e, g_s, *, X):
        """The context of one data set. ``X`` (required; ``None`` when no
        design is centred) is the design whose centre the fit uses."""
        members = _risk_set_members(time, event, cause, event_times, cg_index, g_e)
        centre = None if X is None else _shift_centre(X, members)
        return cls(time, event, cg_index, cause, event_times, g_e, g_s, members, centre)

    @property
    def n(self) -> int:
        return self.time.shape[0]

    @property
    def ncg(self) -> int:
        return self.g_e.shape[1]

    @property
    def is_cause(self) -> np.ndarray:
        return self.event == self.cause

    def reference(self, X: np.ndarray) -> np.ndarray:
        """Column medians of ``X`` over the members: the numeric reference of
        the stable sums and the score residuals for the matrix they are given."""
        return _median_ref(X[self.members])

    def _rows_with_same_weights(self, rows: np.ndarray) -> RiskSetContext:
        """The risk sets of ``rows`` alone, with this context's grid and
        censoring weights (not re-estimated), for :meth:`_PLAlong.tail_limit`.
        Not a context of another data set: a training fold needs its own
        weights and is built from its own data."""
        return RiskSetContext.build(
            self.time[rows], self.event[rows], self.cg_index[rows], self.cause,
            self.event_times, self.g_e, self.g_s[rows], X=None,
        )  # fmt: skip

    @cached_property
    def along(self) -> _PLAlong:
        """The data's :class:`_PLAlong` (time order, risk-set indices), built once.

        The index keeps a field-for-field copy of this context (the arrays are
        shared, not copied) instead of ``self``: ``self`` caches the index, so a
        reference back would be a cycle that only the cyclic garbage collector
        frees, and repeated fits would hold the risk-set arrays for longer."""
        return _PLAlong(replace(self))


def _relative_risk(eta: np.ndarray, enters: np.ndarray) -> tuple[np.ndarray, float]:
    """``(exp(eta - m), m)`` with ``m`` the largest ``eta`` among ``enters``; 0 for the rest.

    Offsetting by the largest linear predictor in the risk sets keeps every
    risk-set sum at least 1. An offset taken over all subjects let a large
    linear predictor of someone outside every risk set underflow the sums.
    """
    if eta.size == 0:
        return np.exp(eta), 0.0
    m = float(np.max(eta[enters]))
    return np.exp(np.where(enters, eta - m, -np.inf)), m


# A risk-set sum below this, with the largest relative risk scaled to 1,
# leaves too little range for its square (and 1 / S0^2): those quantities are
# then computed on the log scale per risk set instead (:func:`_stable_risk_sets`).
_SAFE_S0 = 1e-150


def _safe_sums(S0: np.ndarray) -> bool:
    """Whether risk-set sums computed with one offset for all risk sets are usable."""
    return bool(np.all(np.isfinite(S0)) and np.all(S0 >= _SAFE_S0))


# The information sum_e d_e (S2_e / S0_e - xbar_e xbar_e') loses about
# eps * (second moment / variance) of its relative precision to cancellation.
# Above this ratio it is computed per risk set, centred (_stable_risk_sets).
_CANCELLATION = 1e3


def _armijo_step(evaluate, beta, nll, score, step, max_backtrack: int = 20):
    """Backtracking (Armijo) line search for a Newton step on the negative log
    partial likelihood. ``evaluate(beta)`` returns ``(nll, score, info)``.

    Returns ``(beta, nll, score, info)`` at the accepted point, or None. The
    step is halved until the decrease reaches ``1e-4`` of the predicted one.
    If no halving passes, the full step is still taken when it raises the
    likelihood by no more than its rounding (``1e-12`` of it): near the
    maximum the predicted decrease of an exact step can be below that
    rounding, and rejecting it stopped the iterations short of the maximum.
    When the predicted decrease itself is within that rounding, the
    sufficient-decrease test cannot tell steps apart (a halved step that
    leaves the likelihood unchanged passes it), so the full step is taken
    first if it is within rounding, and halving is left for full steps that
    lower the likelihood by more than its rounding.
    """
    full = None
    tiny = abs(float(np.dot(score, step))) <= _rounding(nll)
    for _ in range(max_backtrack):
        beta_new = beta + step
        trial = evaluate(beta_new)
        if full is None:
            full = (beta_new, *trial)
            if tiny and np.isfinite(trial[0]) and trial[0] <= nll + _rounding(nll):
                return full
        if np.isfinite(trial[0]) and trial[0] <= nll + 1e-4 * np.dot(score, step):
            return (beta_new, *trial)
        step = step * 0.5
    if np.isfinite(full[1]) and full[1] <= nll + _rounding(nll):
        return full
    return None


def _imprecise(second_moment, variance) -> bool:
    """Whether ``second_moment - mean^2 = variance`` (per column) lost too much
    precision to cancellation: a covariate far from its risk-set means relative
    to its spread there, or one subject that dominates its risk set."""
    with np.errstate(invalid="ignore"):
        return bool(np.any(np.abs(second_moment) > _CANCELLATION * np.abs(variance)))


@njit(cache=True)
def _lse_add(acc, x):  # pragma: no cover - compiled
    """``log(exp(acc) + exp(x))`` for values that are not both ``+inf``."""
    hi = max(acc, x)
    if hi == -np.inf:
        return -np.inf
    return hi + np.log1p(np.exp(min(acc, x) - hi))


@njit(cache=True)
def _running_lse(big, small, counts):  # pragma: no cover - compiled
    """Log of the running sums of ``exp(big + small)`` over the first ``c``
    items, for each ``c`` in the nondecreasing ``counts``, as a pair.

    ``big`` holds linear predictors and ``small`` the logs of O(1) weights
    (``-inf``: weight 0). Returns ``(top, rel)``: ``top`` is the largest
    ``big`` among the items with a positive weight (``-inf`` if none), the
    value of one of them, and ``rel = log sum exp((big - top) + small)``.
    Each item enters through its difference from ``top``, never through
    ``big + small`` itself: with linear predictors of size 1e16 the sum on
    the natural scale keeps no digit of an O(1) ``rel`` (two tied subjects
    that hold all of a risk set's weight lose ``log 2`` to rounding).
    """
    nq = counts.shape[0]
    top_out = np.empty(nq)
    rel_out = np.empty(nq)
    top = -np.inf
    rel = -np.inf
    c = 0
    for q in range(nq):
        while c < counts[q]:
            if small[c] > -np.inf:
                b = big[c]
                if b > top:
                    if top > -np.inf:
                        rel = rel + (top - b)
                    top = b
                rel = _lse_add(rel, (b - top) + small[c])
            c += 1
        top_out[q] = top
        rel_out[q] = rel
    return top_out, rel_out


@njit(cache=True)
def _running_moments(
    X, rows, big, small, counts, cw, diag=False, factor=False
):  # pragma: no cover - compiled
    """Weighted mean and covariance of ``X[rows[:c]]`` with weights
    ``exp(big[:c] + small[:c])``, for each ``c`` in the nondecreasing ``counts``.

    Items are added one at a time (the weighted update of West 1979): with
    ``f`` the new item's share of the total weight and ``g = 1 - f`` the old
    items', ``mean = g mean + f x`` and ``cov = g (cov + f (x - mean)(x - mean)')``.
    The total weight is kept as in :func:`_running_lse` (the largest ``big``
    and a log-sum relative to it), and both shares are formed as ``exp`` of
    differences of those, so neither loses precision when one item
    dominates or the linear predictors are huge, and no second moment about
    zero is formed. The mean is kept relative to the covariates of the item
    with the largest ``big`` (its frame, moved when another item takes its
    place): a mean within O(1) of a covariate of size 1e16 held by the
    dominant items is then a small number relative to theirs, not a rounding
    of the large one. Returns the mean in the frame per count, the frame's
    row per count (-1 before any item with weight) and ``sum_q cw[q] cov_q``
    (with ``diag``, only its diagonal, as a ``(p, 1)`` array). With ``factor``,
    return rows whose cross-product gives that sum, one per update.
    """
    p = X.shape[1]
    nq = counts.shape[0]
    means = np.empty((nq, p))
    frames = np.empty(nq, dtype=np.int64)
    w = 1 if diag else p
    acc = np.zeros((len(rows), p)) if factor else np.zeros((p, w))
    retain = np.ones(len(rows) if factor else 0)
    mean = np.zeros(p)  # relative to X[frame]
    cov = np.zeros((0, 0)) if factor else np.zeros((p, w))
    dx = np.empty(p)
    top = -np.inf
    rel = -np.inf
    frame = -1
    c = 0
    for q in range(nq):
        while c < counts[q]:
            if small[c] > -np.inf:
                b = big[c]
                i = rows[c]
                old_top, old_rel = top, rel
                if b > top:
                    top = b
                    if frame >= 0:
                        for j in range(p):
                            mean[j] += X[frame, j] - X[i, j]
                    frame = i
                ai = (b - top) + small[c]  # the new item's log weight, relative to top
                prev = old_rel + (old_top - top) if old_top > -np.inf else -np.inf
                rel = _lse_add(prev, ai)
                f = np.exp(ai - rel)
                g = np.exp(prev - rel)
                for j in range(p):
                    xi = X[i, j] - X[frame, j]
                    dx[j] = xi - mean[j]
                    # the convex combination, not mean + f dx: with f near 1
                    # that cancels two values of the size of the frame's x
                    mean[j] = g * mean[j] + f * xi
                if factor:
                    retain[c] = g
                    for j in range(p):
                        acc[c, j] = np.sqrt(g) * np.sqrt(f) * dx[j]
                elif diag:
                    for j in range(p):
                        cov[j, 0] = g * (cov[j, 0] + f * dx[j] * dx[j])
                else:
                    for j in range(p):
                        for k in range(p):
                            cov[j, k] = g * (cov[j, k] + f * dx[j] * dx[k])
            c += 1
        means[q] = mean
        frames[q] = frame
        if not factor and cw[q] != 0.0:
            if diag:
                for j in range(p):
                    acc[j, 0] += cw[q] * cov[j, 0]
            else:
                for j in range(p):
                    for k in range(p):
                        acc[j, k] += cw[q] * cov[j, k]
    if factor:
        # Each later update multiplies all earlier covariances by g.
        # Sweep back through the event times, collecting the weight of
        # each update over every risk set in which it participates.
        weight = 0.0
        for q in range(nq - 1, -1, -1):
            weight += cw[q]
            start = counts[q - 1] if q else 0
            for i in range(counts[q] - 1, start - 1, -1):
                for j in range(p):
                    acc[i, j] *= np.sqrt(weight)
                weight *= retain[i]
    return means, frames, acc


@njit(cache=True)
def _lse_scan_kernel(a, small, scale):  # pragma: no cover - compiled
    """Running ``(ref, S)`` with ``ref`` the largest ``a`` so far among the
    items with some finite ``small`` and ``S[:, c] = log sum exp(scale (a -
    ref) + small[:, c])`` (see :func:`_prefix_scan`)."""
    m, q = small.shape
    ref_out = np.zeros(m)
    s_out = np.empty((m, q))
    ref = -np.inf
    acc = np.full(q, -np.inf)
    for i in range(m):
        live = False
        for c in range(q):
            if small[i, c] > -np.inf:
                live = True
        if live:
            if a[i] > ref:
                if ref > -np.inf:
                    for c in range(q):
                        acc[c] = acc[c] + scale * (ref - a[i])
                ref = a[i]
            d = scale * (a[i] - ref)
            for c in range(q):
                acc[c] = _lse_add(acc[c], d + small[i, c])
        ref_out[i] = ref if ref > -np.inf else 0.0
        for c in range(q):
            s_out[i, c] = acc[c]
    return ref_out, s_out


def _prefix_scan(a: np.ndarray, small: np.ndarray, scale: float = 1.0):
    """Prefix log-sums of ``exp(scale * a + small)`` (rows of ``small``: one
    per item, columns: separate sums), as pairs ``(ref, S)`` with a leading
    empty row (``ref`` 0, ``S`` ``-inf``).

    ``a`` holds linear predictors (or their negatives), ``small`` O(1) logs.
    ``ref[k]`` is the largest ``a`` among the first ``k`` items and
    ``S[k] = log sum exp(scale (a - ref[k]) + small)``, so a term
    ``exp(scale * (eta_i + a_e) + small_e)`` summed over a prefix is
    ``exp(scale * (eta_i + ref) + S)``, where ``eta_i + ref`` is a difference
    of two linear predictors: exact for close ones, however large both are.
    """
    small2 = np.asarray(small, dtype=np.float64)
    vec = small2.ndim == 1
    small2 = small2.reshape(small2.shape[0], -1)
    ref, s = _lse_scan_kernel(np.ascontiguousarray(a, dtype=np.float64),
                              np.ascontiguousarray(small2), float(scale))  # fmt: skip
    ref = np.concatenate([[0.0], ref])
    s = np.concatenate([np.full((1, small2.shape[1]), -np.inf), s])
    return ref, (s[:, 0] if vec else s)


def _suffix_scan(a: np.ndarray, small: np.ndarray, scale: float = 1.0):
    """:func:`_prefix_scan` over the suffixes, with a trailing empty row."""
    ref, s = _prefix_scan(a[::-1], np.asarray(small)[::-1], scale)
    return ref[::-1], s[::-1]


def _log_parts(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``log(max(v, 0))`` and ``log(max(-v, 0))`` (``-inf`` where zero)."""
    with np.errstate(divide="ignore"):
        return np.log(np.where(v > 0.0, v, 0.0)), np.log(np.where(v < 0.0, -v, 0.0))


def _rounding(x: float) -> float:
    """Rounding tolerance for comparing objective values near ``x``."""
    return 1e-12 * max(abs(x), 1.0)


def _median_ref(X: np.ndarray) -> np.ndarray:
    """Column medians of ``X`` (zeros when it has no rows): the centre that a
    shift of a column does not change and an outlier does not move."""
    if not X.shape[0]:
        return np.zeros(X.shape[1])
    with np.errstate(over="ignore", invalid="ignore"):
        med = np.median(X, axis=0)
    bad = ~np.isfinite(med) & np.all(np.isfinite(X), axis=0)
    if bad.any():
        # The mean of the two middle values overflowed (both near the largest
        # float); halve them first, which is exact at that size.
        n = X.shape[0]
        mid = np.partition(X[:, bad], [(n - 1) // 2, n // 2], axis=0)
        med[bad] = 0.5 * mid[(n - 1) // 2] + 0.5 * mid[n // 2]
    return med


def _shift_centre(X: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Where to centre the columns of ``X`` before fitting: the column median
    for a column far from zero relative to its spread (median squared above
    ``_CANCELLATION`` times the variance), else 0.

    The partial likelihood does not depend on a shift of a column, but with
    a column at 1e7 the linear predictors are of that size and the log
    partial likelihood keeps only about ``eps * 1e7`` of absolute precision,
    too little for the line search to converge. Ordinary columns are left
    alone, so their fits are unchanged to the last bit.
    """
    # The reference comes from the subjects that enter a risk set
    # (``members``): the others do not change the partial likelihood, so they
    # must not move the centre away from those who do.
    if members.any() and not members.all():
        X = X[members]
    X_m = X
    ref_x = _median_ref(X)
    # The test compares squares: it runs on each column scaled by the power
    # of two that brings its median's magnitude into [0.5, 1), so the
    # decision does not depend on the column's power-of-two unit. There the
    # median's square is in range; a spread too small for its square
    # underflows to 0 (far) and one too large overflows to inf (not far),
    # as the comparison would come out exactly. Values that overflow in
    # this unit are far from the median and only enter the variance.
    finite = np.isfinite(ref_x) & (ref_x != 0.0)
    power = np.where(finite, np.frexp(np.where(finite, ref_x, 1.0))[1], 0)
    with np.errstate(over="ignore"):
        X = np.ldexp(X, -power)
    ref = np.ldexp(ref_x, -power)
    with np.errstate(invalid="ignore", over="ignore"):
        far = ref * ref > _CANCELLATION * X.var(axis=0)
        # One far value (a subject censored before any event, say) inflates
        # the variance and would switch the centring off, so the median is
        # also compared with a spread that one value cannot move: the median
        # absolute deviation, or, where most values equal the median, the
        # smallest nonzero distance from it.
        far |= ref * ref > _CANCELLATION * _robust_spread(X, ref) ** 2
        # A column whose members lie at both ends of float64's range cannot
        # be shifted by their median (the difference overflows): it is fitted
        # as given, which the working units of the fit handle.
        shifted = X_m - ref_x
        far &= np.all(np.isfinite(shifted), axis=0)
        # A distant cluster can have its own fine structure. Subtracting
        # the median of the larger cluster can round distinct values there
        # together. Check adjacent contrasts only when the shift lost bits.
        for j in np.flatnonzero(far):
            if np.array_equal(shifted[:, j] + ref_x[j], X_m[:, j]):
                continue
            values = np.unique(X_m[:, j])
            gaps = np.diff(values)
            error = np.abs(np.diff(values - ref_x[j]) - gaps)
            if np.any(error > np.sqrt(np.finfo(float).eps) * gaps):
                far[j] = False
    return np.where(far, ref_x, 0.0)


def _fit_design(X: np.ndarray, centre: np.ndarray, members: np.ndarray) -> np.ndarray:
    """``X - centre``, the design a fit works on. A subject outside every
    risk set has no part in the partial likelihood, so where its difference
    overflows (it lies at the other end of float64's range) its row is set
    to 0 there, as the fit's working copies do."""
    if not centre.any():
        return X
    with np.errstate(over="ignore", invalid="ignore"):
        Xc = X - centre
    bad = ~np.isfinite(Xc) & ~members[:, None]
    return np.where(bad, 0.0, Xc) if bad.any() else Xc


def _robust_spread(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per column, the median absolute deviation from ``ref``, or the smallest
    nonzero absolute deviation when that is 0 (inf for a constant column, so a
    constant column is judged by the variance test alone)."""
    out = np.full(X.shape[1], np.inf)
    if X.shape[0] == 0:
        return out
    dev = np.abs(X - ref)
    mad = np.median(dev, axis=0)
    for j in range(X.shape[1]):
        if mad[j] > 0.0:
            out[j] = mad[j]
        else:
            nz = dev[:, j][dev[:, j] > 0.0]
            if nz.size:
                out[j] = nz.min()
    return out


def _competing_strata(is_comp, cg_index, ncg, time):
    """Per censoring stratum ``k`` with competing-event subjects, ``(k, idx)``:
    their rows, in time order (stable)."""
    for k in range(ncg):
        idx = np.flatnonzero(is_comp & (cg_index == k))
        if idx.size:
            yield k, idx[np.argsort(time[idx], kind="stable")]


class _StableSums(NamedTuple):
    s0_ref: np.ndarray  # (n_e,) largest linear predictor in each weighted risk set
    s0_rel: np.ndarray  # (n_e,) log S0(t_e) - s0_ref, the O(1) part of log S0
    xbar: np.ndarray  # (n_e, p) S1 / S0, the weighted risk-set means
    # xbar = X[frame] + xbar_rel: the mean relative to the covariates of the
    # subject with the largest linear predictor in the risk set (frame: its row)
    frame: np.ndarray  # (n_e,) int
    xbar_rel: np.ndarray  # (n_e, p)
    information: np.ndarray  # (p, p) sum_e d_e (weighted risk-set covariance of X); (p, 1) diagonal
    drag: np.ndarray | None  # (n,) sum_e d_e w_ie exp(eta_i) / S0_e
    drag2: np.ndarray | None  # (n,) sum_e d_e (w_ie exp(eta_i) / S0_e)^2
    drag_x: np.ndarray | None  # (n, p) sum_e d_e w_ie exp(eta_i) / S0_e * xbar_e
    d_e: np.ndarray  # (n_e,) cause-of-interest events per event time (>= 1)
    log_d: np.ndarray  # (n_e,) log d_e
    # per stratum (k, idx, eta[idx], -log G_k(T_j-) (-inf at 0), log G_k at event times)
    comp: list

    @property
    def log_s0(self) -> np.ndarray:
        """``log S0(t_e)`` on the natural scale, rounded to the size of the
        linear predictors: for display and range checks only. Every quantity
        the fit uses is formed from ``s0_ref`` and ``s0_rel``."""
        return self.s0_ref + self.s0_rel

    @property
    def empty(self) -> bool:
        """Whether some event time's weighted risk set is empty (log S0 = -inf)."""
        return not np.all(np.isfinite(self.s0_rel))

    def loglik(self, eta: np.ndarray, is_cause: np.ndarray, eidx: np.ndarray) -> float:
        """The weighted log partial likelihood, ``sum_i (eta_i - log S0(t_i))``
        over the cause-of-interest events ``i`` (``eidx``: their event-time
        indices).

        Each event's term is ``(eta_i - s0_ref) - s0_rel``: the event's linear
        predictor minus the largest in its risk set, then the O(1) log-sum.
        ``eta_i - log S0`` with ``log S0`` on the natural scale keeps only
        ``eps * |eta|`` of absolute precision, which at 1e16 is more than the
        ``log 2`` of a risk set held by two tied subjects.
        """
        return float(np.sum((eta[is_cause] - self.s0_ref[eidx]) - self.s0_rel[eidx]))


def _centered_score(X, time, is_cause, event_times, st: _StableSums) -> np.ndarray:
    """Score ``sum_i (x_i - xbar_e(i))`` over the cause-of-interest events, each
    centred at its risk-set mean before summing: ``(x_i - x_frame) - xbar_rel``
    in the frame of the risk set (:class:`_StableSums`), so a mean within O(1)
    of huge covariate values is not rounded to their spacing."""
    return _event_residuals(X, time, is_cause, event_times, st).sum(axis=0)


def _event_residuals(X, time, is_cause, event_times, st: _StableSums) -> np.ndarray:
    """``x_i - xbar_e(i)`` per cause-of-interest event, in the risk set's frame."""
    eidx = np.searchsorted(event_times, time[is_cause])
    return (X[is_cause] - X[st.frame[eidx]]) - st.xbar_rel[eidx]


def _stable_risk_sets(
    eta, X, ctx: RiskSetContext, drags: bool = True, diag: bool = False, *, factor: bool = False
):
    """Weighted risk-set quantities of the Fine-Gray partial likelihood, on the log scale.

    The same quantities the cumulative sums of :func:`_negative_log_pl`,
    :func:`_baseline_subdist_hazard`, :func:`_score_residuals` and the
    penalized solver compute with a single offset, each risk set here scaled
    by its own largest linear predictor ``s0_ref`` (:func:`_running_lse`), so
    no risk set underflows however far apart the linear predictors are. A
    subject with a large linear predictor that leaves after the first event
    used to make every later sum 0. ``log S0`` is kept as that offset plus
    the O(1) log-sum ``s0_rel`` relative to it, and every term that uses it
    is formed from differences of linear predictors (``eta_i - s0_ref``,
    :func:`_prefix_scan`): on the natural scale a log-sum of the size of the
    linear predictors keeps only ``eps * |eta|`` of absolute precision. ``w_ie``
    is 1 for the at-risk subjects and ``G_k(t_e-) / G_k(T_i-)`` for a
    competing-event subject of stratum ``k`` with ``T_i < t_e``. The
    risk-set means ``xbar`` and the information (``sum_e d_e`` times the
    weighted risk-set covariance of ``X``) are formed from centred moments
    (:func:`_running_moments`), never as a second moment minus a squared mean,
    so a subject far out in its risk set or a covariate far from zero does
    not cancel them away. Used where the single offset leaves a sum below
    ``_SAFE_S0``, that cancellation would lose precision (:func:`_imprecise`),
    or the offset is too large to add an O(1) log-sum to (``_EXACT_OFFSET``);
    slower, and equal to the one-offset sums up to rounding elsewhere. ``ctx``
    holds the data and censoring weights. With ``diag`` only the diagonal of
    the information is formed, as a ``(p, 1)`` array. With ``factor`` the
    information field holds F such that F.T @ F is the information.
    The rows are the within-part updates and the between-part differences
    of means, each scaled by the square root of its weight.
    """
    time, event, cengroup_index, cause = ctx.time, ctx.event, ctx.cg_index, ctx.cause
    event_times, G_e, G_s = ctx.event_times, ctx.g_e, ctx.g_s
    n, p = X.shape
    n_e = event_times.shape[0]
    order = np.argsort(time, kind="stable")
    idx_e = np.searchsorted(time[order], event_times, side="left")
    # The parts of each risk set: the at-risk subjects (a suffix in time,
    # added latest first) and each stratum's competing-event subjects before
    # it (a prefix). Per part: rows in the order they are added, their linear
    # predictors and log weights, the count added at each step, the event time
    # of each step, and the part's log weight factor per event time.
    rows1 = order[::-1]
    parts = [(rows1, eta[rows1], np.zeros(n), (n - idx_e)[::-1], np.arange(n_e)[::-1],
              np.zeros(n_e))]  # fmt: skip
    is_comp = _is_competing(event, cause)
    with np.errstate(divide="ignore"):
        log_gs = np.log(G_s)
        log_ge_all = np.log(G_e)
    comp = []
    for k, idx in _competing_strata(is_comp, cengroup_index, G_e.shape[1], time):
        small = np.where(G_s[idx] > 0.0, -log_gs[idx], -np.inf)
        ie = np.searchsorted(time[idx], event_times, side="left")  # #{T_j < t_e}
        log_ge = log_ge_all[:, k]
        parts.append((idx, eta[idx], small, ie, np.arange(n_e), log_ge))
        comp.append((k, idx, eta[idx], small, log_ge))
    # Each part's (largest linear predictor, log-sum relative to it) per event
    # time, then the risk set's: the largest over the parts that have weight.
    tops, rels = [], []
    for _, big, small, counts, ev, log_factor in parts:
        t_q, r_q = _running_lse(np.ascontiguousarray(big, dtype=np.float64),
                                np.ascontiguousarray(small, dtype=np.float64),
                                counts.astype(np.int64))  # fmt: skip
        top = np.empty(n_e)
        rel = np.empty(n_e)
        top[ev], rel[ev] = t_q, r_q + log_factor[ev]
        rel[~np.isfinite(rel)] = -np.inf
        top[rel == -np.inf] = -np.inf
        tops.append(top)
        rels.append(rel)
    s0_ref = np.max(tops, axis=0)
    finite = s0_ref > -np.inf
    base = np.where(finite, s0_ref, 0.0)
    with np.errstate(invalid="ignore"):
        s0_rel = np.full(n_e, -np.inf)
        for top, rel in zip(tops, rels, strict=True):
            s0_rel = np.logaddexp(s0_rel, np.where(rel > -np.inf, (top - base) + rel, -np.inf))
    s0_rel[~finite] = -np.inf
    eidx = np.searchsorted(event_times, time[event == cause])
    d_e = np.bincount(eidx, minlength=n_e).astype(np.float64)
    # d_e >= 1 on a fit's own grid; a subset of subjects (as in
    # _PLAlong.tail_limit) can have none at some times (-inf there)
    with np.errstate(divide="ignore"):
        log_d = np.log(d_e)
    xbar_rel = np.zeros((n_e, p))
    frame = np.zeros(n_e, dtype=np.int64)
    if factor and diag:
        raise ValueError("factor and diag are mutually exclusive")
    factors = []
    information = np.empty((0, p)) if factor else np.zeros((p, 1 if diag else p))
    if p:
        # Each part's share of each risk set's weight, normalized to sum to 1
        # so the risk-set mean is a convex combination of the parts' means.
        shares = []
        for top, rel in zip(tops, rels, strict=True):
            with np.errstate(invalid="ignore"):
                shares.append(
                    np.where(finite & (rel > -np.inf), np.exp((top - base) + rel - s0_rel), 0.0)
                )
        total = np.sum(shares, axis=0)
        shares = [sh / np.where(total > 0.0, total, 1.0) for sh in shares]
        # Means (each in its part's frame) and covariances per part
        # (_running_moments), combined per risk set in the frame of the part
        # with the largest linear predictor: the mean is the parts' weighted
        # mean, the covariance theirs plus that of the means.
        xc = np.ascontiguousarray(X, dtype=np.float64)
        means, frames = [], []
        for (rows, big, small, counts, ev, _), share in zip(parts, shares, strict=True):
            m_q, f_q, acc = _running_moments(
                xc, rows.astype(np.int64), np.ascontiguousarray(big, dtype=np.float64),
                np.ascontiguousarray(small, dtype=np.float64), counts.astype(np.int64),
                (d_e * share)[ev], diag, factor,
            )  # fmt: skip
            mean = np.empty((n_e, p))
            mean[ev] = m_q
            fr = np.empty(n_e, dtype=np.int64)
            fr[ev] = f_q
            if factor:
                factors.append(acc)
            else:
                information += acc
            means.append(mean)
            frames.append(fr)
        lead = np.argmax(tops, axis=0)  # the part holding s0_ref (the first on a tie)
        frame = np.asarray(frames)[lead, np.arange(n_e)]
        frame = np.where(frame >= 0, frame, 0)
        for share, mean, fr in zip(shares, means, frames, strict=True):
            # the part's mean in the risk set's frame (zero weight: unused)
            used = share > 0.0
            mean[used] += X[fr[used]] - X[frame[used]]
            mean[~used] = 0.0
            xbar_rel += share[:, None] * mean
        for share, mean in zip(shares, means, strict=True):
            delta = mean - xbar_rel
            if factor:
                if len(shares) > 1:
                    factors.append(delta * np.sqrt(d_e * share)[:, None])
            elif diag:
                information[:, 0] += (delta * delta * (d_e * share)[:, None]).sum(0)
            else:
                information += (delta * (d_e * share)[:, None]).T @ delta
        if factor:
            information = np.vstack(factors)
    xbar = X[frame] + xbar_rel if p else np.zeros((n_e, p))
    xbar[~finite] = np.nan
    if not drags or not np.all(finite):
        return _StableSums(
            s0_ref, s0_rel, xbar, frame, xbar_rel, information, None, None, None, d_e, log_d, comp
        )
    # Per event time, d_e / S0_e = exp(-s0_ref + (log d_e - s0_rel)): the scans
    # sum exp(eta_i - s0_ref_e + ...) over the event times of each subject as
    # exp((eta_i + ref) + S), ref = -s0_ref of the dominant time.
    b1 = log_d - s0_rel
    b2 = log_d - 2.0 * s0_rel
    xbp, xbn = _log_parts(xbar)
    neg_ref = -s0_ref
    # Stream 1: subject i is at risk at every event time t_e <= T_i.
    n_le = np.searchsorted(event_times, time, side="right")
    r1, s1 = _prefix_scan(neg_ref, np.column_stack([b1, b1[:, None] + xbp, b1[:, None] + xbn]))
    r2, s2 = _prefix_scan(neg_ref, b2, 2.0)
    lin = eta + r1[n_le]  # eta_i minus the dominant time's s0_ref
    drag = np.exp(lin + s1[n_le, 0])
    drag2 = np.exp(2.0 * (eta + r2[n_le]) + s2[n_le])
    drag_x = np.exp(lin[:, None] + s1[n_le, 1 : 1 + p]) - np.exp(lin[:, None] + s1[n_le, 1 + p :])
    # Stream 2: a competing-event subject stays, weighted, at every t_e > T_j.
    for _, idx, big, small, log_ge in comp:
        fe = n_le[idx]
        c1 = b1 + log_ge
        r1, s1 = _suffix_scan(neg_ref, np.column_stack([c1, c1[:, None] + xbp, c1[:, None] + xbn]))
        r2, s2 = _suffix_scan(neg_ref, b2 + 2.0 * log_ge, 2.0)
        lin = (big + r1[fe]) + small
        with np.errstate(invalid="ignore"):
            drag[idx] += np.where(small > -np.inf, np.exp(lin + s1[fe, 0]), 0.0)
            drag2[idx] += np.where(
                small > -np.inf, np.exp(2.0 * ((big + r2[fe]) + small) + s2[fe]), 0.0
            )
            drag_x[idx] += np.where(
                (small > -np.inf)[:, None],
                np.exp(lin[:, None] + s1[fe, 1 : 1 + p]) - np.exp(lin[:, None] + s1[fe, 1 + p :]),
                0.0,
            )
    return _StableSums(
        s0_ref, s0_rel, xbar, frame, xbar_rel, information, drag, drag2, drag_x, d_e, log_d, comp
    )


# An offset (a linear predictor) up to this size keeps an O(1) log-sum added
# to it to within eps * 2^10 (2.3e-13): the one-offset log likelihood is then
# summed as before. A larger one would round the log-sums away.
_EXACT_OFFSET = 2.0**10


def _offset_loglik(eta_events, offset: float, d_e, log_s0_rel) -> float:
    """The log partial likelihood from one offset for all risk sets, each
    event's term formed as ``(eta_i - offset) - log s0_e`` (``log s0_e``: the
    risk-set sums relative to ``offset``).

    Summing the linear predictors and ``d_e (log s0_e + offset)`` separately,
    as the one-offset sums did, cancels two totals of the size of the offset
    and keeps ``eps * |offset|`` of absolute precision per term: nothing of a
    risk set's O(1) log-sum when the linear predictors are of size 1e16. That
    sum is kept for offsets up to ``_EXACT_OFFSET``, so ordinary fits are
    unchanged to the last bit, and this one is used beyond.
    """
    return float(np.sum(eta_events - offset)) - float(d_e @ log_s0_rel)


class _PLAlong:
    """The weighted partial likelihood along one coordinate, evaluated in O(n).

    Built once per fit from its :class:`RiskSetContext` (``ctx.along``); ``(eta, x)`` gives
    ``-pl(eta) / n`` and its first and second derivatives along ``x`` (the
    exact ones, not the diagonal working curvature). The time order, the
    risk-set indices and membership, which do not depend on ``eta``, are
    computed once and also serve :func:`_psh_working`.
    """

    def __init__(self, ctx: RiskSetContext) -> None:
        time, event, cg_index, cause = ctx.time, ctx.event, ctx.cg_index, ctx.cause
        event_times, g_e, g_s = ctx.event_times, ctx.g_e, ctx.g_s
        self.n = time.shape[0]
        self.ctx = ctx
        self.enters = ctx.members
        self.order = np.argsort(time, kind="stable")
        # S_k(t_e) sums the at-risk subjects {time >= t_e}: a suffix in time order.
        self.idx_e = np.searchsorted(time[self.order], event_times, side="left")
        self.n_le = np.searchsorted(event_times, time, side="right")  # event times <= T_i
        self.cause_idx = np.flatnonzero(event == cause)
        self.eidx = np.searchsorted(event_times, time[self.cause_idx])
        self.d_e = np.bincount(self.eidx, minlength=event_times.shape[0]).astype(np.float64)
        self._separated: dict = {}
        # Per censoring stratum k with competing-event subjects ``idx`` (in time
        # order): the last of them before each event time ``ie`` where there is
        # one (``valid``), G_k there, and 1 / G_k(T_j-) or G_k(T_j-) (NaN at 0).
        self.competing = []
        is_comp = _is_competing(event, cause)
        for k, idx in _competing_strata(is_comp, cg_index, ctx.ncg, time):
            ie = np.searchsorted(time[idx], event_times, side="left") - 1
            valid = ie >= 0
            gj = g_s[idx]
            inv_g = np.where(gj > 0.0, 1.0 / np.where(gj > 0.0, gj, 1.0), np.nan)
            g_safe = np.where(gj > 0.0, gj, np.nan)
            self.competing.append((k, idx, ie[valid], valid, g_e[valid, k], inv_g, g_safe))

    def offset_sums(self, eta: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """``(r, eta_max, S0)``: relative risks ``exp(eta - eta_max)`` with one
        offset (:func:`_relative_risk`) and the weighted risk-set sums on that scale."""
        r, eta_max = _relative_risk(eta, self.enters)
        # standard at-risk part ({i : time_i >= t_e})
        r_rev = np.cumsum(r[self.order][::-1])[::-1]
        s0 = np.append(r_rev, 0.0)[self.idx_e].astype(np.float64)
        # competing-event part, per censoring stratum
        for _, idx, ie, valid, ge, _, g_safe in self.competing:
            s0[valid] += ge * np.cumsum(r[idx] / g_safe)[ie]
        return r, eta_max, s0

    def log_s0_parts(self, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``log S0(t_e)`` as ``(offset, rel)``, ``log S0 = offset + rel`` with
        ``offset`` a linear predictor and ``rel`` the log-sum relative to it:
        one offset for all risk sets (:meth:`offset_sums`) where that is safe,
        each risk set's own largest (:func:`_stable_risk_sets`) otherwise."""
        _, eta_max, s0 = self.offset_sums(eta)
        if _safe_sums(s0):
            return np.full(s0.shape, eta_max), np.log(s0)
        st = _stable_risk_sets(eta, np.zeros((self.n, 0)), self.ctx, drags=False)
        return st.s0_ref, st.s0_rel

    @staticmethod
    def _suffix(a: np.ndarray, at: np.ndarray) -> np.ndarray:
        c = np.cumsum(a[::-1])[::-1]
        return np.where(at < a.shape[0], c[np.minimum(at, a.shape[0] - 1)], 0.0)

    def __call__(
        self, eta: np.ndarray, x: np.ndarray, centred: bool = True
    ) -> tuple[float, float, float]:
        """``-pl / n`` and its first two derivatives along ``x`` at ``eta``.

        With ``centred`` (see below) a cancelling risk-set mean is recomputed
        per risk set; a search towards infinity along a separated ``x`` passes
        False, where it always cancels and only the safeguards use the
        derivatives (the search stops where they round to zero).
        """
        r, m = _relative_risk(eta, self.enters)
        rx = r * x
        rxx = rx * x
        o, at = self.order, self.idx_e
        s0 = self._suffix(r[o], at)
        s1 = self._suffix(rx[o], at)
        s2 = self._suffix(rxx[o], at)
        for _, idx, ie, valid, ge, inv_g, _ in self.competing:
            w = r[idx] * inv_g
            s0[valid] += ge * np.cumsum(w)[ie]
            wx = w * x[idx]
            s1[valid] += ge * np.cumsum(wx)[ie]
            s2[valid] += ge * np.cumsum(wx * x[idx])[ie]
        if not _safe_sums(s0):
            return self._stable(eta, x)
        m1, m2 = s1 / s0, s2 / s0
        d = self.d_e
        ci = self.cause_idx
        log_s0 = np.log(s0)
        if abs(m) <= _EXACT_OFFSET:
            loglik = float(np.sum(eta[ci])) - float(d @ (log_s0 + m))
        else:
            loglik = _offset_loglik(eta[ci], m, d, log_s0)
        grad = float(np.sum(x[ci])) - float(d @ m1)
        second = float(d @ m2)
        info = float(d @ (m2 - m1 * m1))
        if centred and _imprecise(second, info):
            # A risk-set mean close to large values of x relative to the spread
            # there: x_i - mean loses the digits the score depends on, and with
            # them the minimizer along the coordinate (the mean of a risk set
            # held by two subjects at x = 2^54 is rounded to their spacing, 4).
            # Per risk set, in its frame (_stable_risk_sets).
            return self._stable(eta, x)
        return -loglik / self.n, -grad / self.n, info / self.n

    def curvatures(self, eta: np.ndarray, X: np.ndarray, drag: np.ndarray) -> np.ndarray:
        """Exact second derivative of ``-pl / n`` along each column of ``X`` at ``eta``.

        ``drag`` is ``sum_e d_e w_ie exp(eta_i) / S0_e`` per subject (the
        cause indicator minus the score residual of :func:`_psh_working`), so
        ``sum_e d_e S2_e / S0_e = sum_i drag_i x_i^2`` and only ``S1`` is summed.
        """
        r, _ = _relative_risk(eta, self.enters)
        a = np.concatenate([r[:, None], r[:, None] * X], axis=1)
        c = np.cumsum(a[self.order][::-1], axis=0)[::-1]
        s = np.concatenate([c, np.zeros((1, a.shape[1]))])[self.idx_e]
        for _, idx, ie, valid, ge, inv_g, _ in self.competing:
            s[valid] += ge[:, None] * np.cumsum(a[idx] * inv_g[:, None], axis=0)[ie]
        s0, s1 = s[:, 0], s[:, 1:]
        if _safe_sums(s0):
            xbar = s1 / s0[:, None]
            second = drag @ (X * X)
            out = (second - self.d_e @ (xbar * xbar)) / self.n
            redo = np.abs(second) > _CANCELLATION * np.abs(out * self.n)
        else:
            out = np.empty(X.shape[1])
            redo = np.ones(X.shape[1], dtype=bool)
        if redo.any():  # centred, per risk set
            cols = np.flatnonzero(redo)
            st = _stable_risk_sets(eta, X[:, cols], self.ctx, drags=False)
            out[cols] = np.diag(st.information) / self.n
        return out

    def _stable(self, eta: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
        """``__call__`` with per-risk-set scaling (:func:`_stable_risk_sets`)."""
        ctx = self.ctx
        st = _stable_risk_sets(eta, x[:, None], ctx, drags=False)
        if st.empty:
            return np.inf, np.inf, 0.0
        loglik = st.loglik(eta, ctx.is_cause, self.eidx)
        grad = float(_centered_score(x[:, None], ctx.time, ctx.is_cause, ctx.event_times, st)[0])
        info = float(st.information[0, 0])
        return -loglik / self.n, -grad / self.n, info / self.n

    def _extreme(self, v: np.ndarray, fn, fill: float) -> np.ndarray:
        """``fn`` (``np.maximum`` or ``np.minimum``) of ``v`` over each event
        time's risk set: the at-risk subjects and the competing-event subjects
        whose IPCW weight there is positive."""
        acc = np.append(fn.accumulate(v[self.order][::-1])[::-1], fill)
        out = acc[self.idx_e]
        for _, idx, ie, valid, ge, inv_g, _ in self.competing:
            pre = fn.accumulate(np.where(np.isfinite(inv_g), v[idx], fill))
            out[valid] = fn(out[valid], np.where(ge > 0.0, pre[ie], fill))
        return out

    def _separation(self, sx: np.ndarray) -> tuple[bool, np.ndarray]:
        """Whether ``-pl / n`` decreases for ever along ``sx``, and the largest
        ``sx`` in each risk set (see :meth:`separated`)."""
        hi = self._extreme(sx, np.maximum, -np.inf)
        if np.any(sx[self.cause_idx] < hi[self.eidx]):
            return False, hi
        return bool(np.any(self._extreme(sx, np.minimum, np.inf) < hi)), hi

    def separated(self, x: np.ndarray, sign: float, key=None) -> bool:
        """Whether ``-pl / n`` decreases for ever along ``sign * x``.

        As the coefficient grows, each event's term tends to a slope of (the
        largest ``sign * x`` in its risk set) minus (the event subject's own).
        The loss keeps decreasing exactly when every event subject has the
        largest value in its risk set and some risk set has a smaller one:
        separation, where no finite coefficient minimizes it. It depends on
        ``x`` and ``sign`` only, so it is cached under ``key`` (the column).
        """
        if key is not None and (key, sign) in self._separated:
            return self._separated[key, sign]
        out = self._separation(sign * x)[0]
        if key is not None:
            self._separated[key, sign] = out
        return out

    def fine_unit(self, x: np.ndarray, key=None) -> float:
        """``1 /`` the smallest gap between two distinct values of ``x`` among
        the risk-set members (0 if ``x`` is constant there), cached under ``key``."""
        if key is not None and ("fine", key) in self._separated:
            return self._separated["fine", key]
        gaps = np.diff(np.unique(x[self.enters]))
        gaps = gaps[gaps > 0.0]
        out = float(1.0 / gaps.min()) if gaps.size else 0.0
        if key is not None:
            self._separated["fine", key] = out
        return out

    def tail_limit(self, eta: np.ndarray, x: np.ndarray, sign: float, key=None) -> float | None:
        """Limit of ``-pl / n`` along ``eta + sign * t * x`` as ``t -> inf``
        under separation (:meth:`separated`); None otherwise.

        The limit keeps, in each risk set, only the subjects at its largest
        ``sign * x``. Their risk-set sums are taken for each distinct largest
        value over the subjects that have it: each distinct largest value
        rescans the subjects and the event grid, so the cost grows with the
        number of distinct values times (n + number of event times).
        """
        if key is not None and not self.separated(x, sign, key):
            return None
        sx = sign * x
        separated, hi = self._separation(sx)
        if not separated:
            return None
        # log S0 of each event time's limiting risk set, as (offset, rel)
        # pairs (see _StableSums.loglik)
        s0_ref = np.empty(hi.shape)
        s0_rel = np.empty(hi.shape)
        for v in np.unique(hi):
            at_v = hi == v
            sub = sx == v  # only these subjects count in the risk sets at value v
            st = _stable_risk_sets(
                eta[sub], np.zeros((int(sub.sum()), 0)),
                self.ctx._rows_with_same_weights(sub), drags=False,
            )  # fmt: skip
            s0_ref[at_v], s0_rel[at_v] = st.s0_ref[at_v], st.s0_rel[at_v]
        e = self.eidx
        loglik = float(np.sum((eta[self.cause_idx] - s0_ref[e]) - s0_rel[e]))
        return -loglik / self.n


@njit(cache=True)
def _running_spread(big, small, u, gid, counts):  # pragma: no cover - compiled
    """Per count (as in :func:`_running_lse`): the largest ``big`` with weight,
    the row group ``gid`` of its item, and, relative to it, the total weight,
    the weight of the items in the same row group, and the weight times ``u``
    of all items and of those."""
    nq = counts.shape[0]
    out = np.empty((nq, 6))
    top = -np.inf
    top_gid = -1
    s = s_top = su = su_top = 0.0
    c = 0
    for q in range(nq):
        while c < counts[q]:
            if small[c] > -np.inf:
                b = big[c]
                if b > top:
                    k = np.exp(top - b) if top > -np.inf else 0.0
                    s, su = s * k, su * k
                    s_top = su_top = 0.0
                    top = b
                    top_gid = gid[c]
                w = np.exp((b - top) + small[c])
                s += w
                su += w * u[c]
                if gid[c] == top_gid:
                    s_top += w
                    su_top += w * u[c]
            c += 1
        out[q, 0], out[q, 1], out[q, 2], out[q, 3], out[q, 4] = top, s, s_top, su, su_top
        out[q, 5] = top_gid
    return out


# The log likelihood may be uncertain by up to this fraction of its size
# (at least 1) before a fit says its linear predictors are too large.
_RESOLUTION = 1e-8


def _unresolved(
    X: np.ndarray,
    beta: np.ndarray,
    ctx: RiskSetContext,
    loglik: float,
    *,
    ties: np.ndarray | None = None,
    err: np.ndarray | None = None,
) -> float:
    """How far the log likelihood ``loglik`` at ``beta`` can be off because the linear
    predictors ``X beta`` are too large for float64 to resolve the differences
    that decide the risk sets, if beyond ``_RESOLUTION`` (else 0).

    Each risk set is computed relative to its largest linear predictor, so only
    differences of linear predictors enter; each is known to the rounding of
    the products, ``p * eps * (|X| @ |beta|)`` per subject. Subjects with the
    same covariates as the largest (tied rows) have the same rounding, which
    cancels; equal linear predictors alone do not (they may be rounded equal).
    The bound is ``sum_i (u_i + u_top)`` over the events ``i`` not tied with
    their risk set's largest, plus each event's risk-set share of the others.
    Columns with a zero coefficient change no linear predictor and no
    rounding, so rows are tied when they agree in the other columns.

    ``X`` may be a design computed from the covariates ``ties`` (same columns)
    with per-entry rounding at most ``err``: then rows are tied only when
    their covariates are equal, and the rounding of the design adds
    ``err @ |beta|`` to each subject's.
    """
    active = np.asarray(beta) != 0.0
    if not active.any():
        return 0.0
    X, beta = X[:, active], np.asarray(beta)[active]
    n, p = X.shape
    u = max(p, 1) * np.finfo(float).eps * (np.abs(X) @ np.abs(beta))
    if err is not None:
        u = u + np.asarray(err)[:, active] @ np.abs(beta)
    tol = _RESOLUTION * max(1.0, abs(loglik))
    d_total = float(np.sum(ctx.is_cause))
    if not np.any(ctx.members) or 2.0 * float(np.max(u[ctx.members])) * d_total <= tol:
        return 0.0  # ordinary designs: nothing more to compute
    tie_rows = X if ties is None else np.asarray(ties)[:, active]
    eta = X @ beta
    gid = np.unique(tie_rows, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)
    time, event, cause, event_times = ctx.time, ctx.event, ctx.cause, ctx.event_times
    n_e = event_times.shape[0]
    order = np.argsort(time, kind="stable")
    idx_e = np.searchsorted(time[order], event_times, side="left")
    rows = order[::-1]
    parts = [(rows, np.zeros(n), (n - idx_e)[::-1], np.arange(n_e)[::-1], np.zeros(n_e))]
    is_comp = _is_competing(event, cause)
    with np.errstate(divide="ignore"):
        log_gs, log_ge = np.log(ctx.g_s), np.log(ctx.g_e)
    for k, idx in _competing_strata(is_comp, ctx.cg_index, ctx.ncg, time):
        small = np.where(ctx.g_s[idx] > 0.0, -log_gs[idx], -np.inf)
        ie = np.searchsorted(time[idx], event_times, side="left")
        parts.append((idx, small, ie, np.arange(n_e), log_ge[:, k]))
    stats = []
    for rows, small, counts, ev, factor in parts:
        q = _running_spread(np.ascontiguousarray(eta[rows]), np.ascontiguousarray(small),
                            np.ascontiguousarray(u[rows]), gid[rows],
                            counts.astype(np.int64))  # fmt: skip
        st = np.empty((n_e, 6))
        st[ev] = q
        with np.errstate(invalid="ignore"):
            st[:, 1:5] *= np.exp(factor)[:, None]
        st[~(st[:, 1] > 0.0), 0] = -np.inf
        stats.append(st)
    lead = np.argmax([st[:, 0] for st in stats], axis=0)  # the first part on a tie
    top = np.asarray([st[:, 0] for st in stats])[lead, np.arange(n_e)]
    top_gid = np.asarray([st[:, 5] for st in stats])[lead, np.arange(n_e)]
    tot = np.zeros(n_e)
    other = np.zeros(n_e)  # weight of the subjects not tied with the top
    other_u = np.zeros(n_e)
    u_top = np.zeros(n_e)
    for st in stats:
        live = st[:, 0] > -np.inf
        k = np.where(live, np.exp(np.where(live, st[:, 0], 0.0) - np.where(live, top, 0.0)), 0.0)
        at_top = live & (st[:, 0] == top) & (st[:, 5] == top_gid)
        tot += k * st[:, 1]
        other += k * np.where(at_top, st[:, 1] - st[:, 2], st[:, 1])
        other_u += k * np.where(at_top, st[:, 3] - st[:, 4], st[:, 3])
        has = at_top & (st[:, 2] > 0.0)
        u_top[has] = np.maximum(u_top[has], st[has, 4] / st[has, 2])
    with np.errstate(invalid="ignore", divide="ignore"):
        per_set = np.where(tot > 0.0, (other_u + other * u_top) / tot, 0.0)
    ci = np.flatnonzero(event == cause)
    eidx = np.searchsorted(event_times, time[ci])
    own = np.where(gid[ci] == top_gid[eidx], 0.0, u[ci] + u_top[eidx])
    bound = float(np.sum(per_set[eidx] + own))
    return bound if bound > tol else 0.0


def _psh_working(eta: np.ndarray, ctx: RiskSetContext):
    """Per-subject score residuals, curvatures and the weighted log PL.

    Returns ``(st, w, loglik, log_s0)`` where, with linear predictor
    ``eta``:

    * ``st[j] = dl/d(eta_j)``  -- the subdistribution score residual of
      subject ``j``; ``sum_j st[j] x_jk`` is the gradient of ``pl`` in
      coefficient ``k``.
    * ``w[j] = -d^2 l / d(eta_j)^2`` (the diagonal of the Breslow
      information w.r.t. ``eta``, dropping the off-diagonal mean-square
      term, after Simon et al. 2011) -- a non-negative working weight.
    * ``loglik`` -- the IPCW-weighted Breslow partial log-likelihood.
    * ``log_s0`` -- ``log S0(t_e)`` at every unique cause-of-interest
      event time, on the natural (un-shifted) scale.

    Returns ``None`` if the weighted risk set degenerates.

    The subdistribution risk set of a cause-of-interest event at time
    ``t`` is the standard at-risk set ``{i : time_i >= t}`` plus the
    competing-event subjects with ``time_i < t``, the latter down-weighted
    by ``G_k(t-) / G_k(time_i-)`` where ``G_k`` is the Kaplan-Meier of the
    censoring distribution in subject ``i``'s censoring stratum ``k``.
    Everything is assembled by reverse cumulative sums over the unique
    event-time grid -- no ``O(n^2)`` risk-set scan and no materialized
    Geskus expansion. The data's :class:`_PLAlong` (``ctx.along``) supplies
    the sort order and risk-set indices.
    """
    index = ctx.along
    time, event, cause = ctx.time, ctx.event, ctx.cause
    event_times, g_at_event_times = ctx.event_times, ctx.g_e
    r, eta_max, s0 = index.offset_sums(eta)
    if not _safe_sums(s0):
        # Linear predictors too far apart for one offset: per-risk-set scaling.
        st = _stable_risk_sets(eta, np.zeros((time.shape[0], 0)), ctx)
        if st.empty:
            return None
        is_cause = event == cause
        w = st.drag - st.drag2
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        eidx = np.searchsorted(event_times, time[is_cause])
        return np.where(is_cause, 1.0, 0.0) - st.drag, w, st.loglik(eta, is_cause, eidx), st.log_s0

    # ---- cause-of-interest event counts d_e and log S0 (natural scale) ----
    is_cause = event == cause
    d_e = index.d_e
    log_s0 = np.log(s0) + eta_max
    if abs(eta_max) <= _EXACT_OFFSET:
        loglik = float(np.sum(eta[is_cause])) - float(np.sum(d_e * log_s0))
    else:
        loglik = _offset_loglik(eta[is_cause], eta_max, d_e, np.log(s0))

    # ---- per-subject cumulative drag over the event grid ----
    w1 = d_e / s0  # sum_e d_e / S0_e  building block
    w2 = d_e / (s0 * s0)
    cum_a = np.append(0.0, np.cumsum(w1))
    cum_a2 = np.append(0.0, np.cumsum(w2))
    n_le = index.n_le  # number of event times <= time_j
    a_j = cum_a[n_le]
    a2_j = cum_a2[n_le]

    st = np.where(is_cause, 1.0, 0.0)
    st -= r * a_j  # standard at-risk membership (all subjects)
    w = r * a_j - (r * r) * a2_j

    for k, idx, _, _, _, _, g_safe in index.competing:
        ge = g_at_event_times[:, k]
        gw1 = ge * w1
        gw2 = (ge * ge) * w2
        suf1 = np.append(np.cumsum(gw1[::-1])[::-1], 0.0)
        suf2 = np.append(np.cumsum(gw2[::-1])[::-1], 0.0)
        fe = n_le[idx]  # first event index with t_e > time_j
        cfac = r[idx] / g_safe
        st[idx] -= cfac * suf1[fe]
        w[idx] += cfac * suf1[fe] - (cfac * cfac) * suf2[fe]

    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    if not np.all(np.isfinite(st)):
        return None
    return st, w, loglik, log_s0
