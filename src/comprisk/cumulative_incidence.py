"""Aalen-Johansen cumulative incidence with Greenwood-corrected variance.

Non-parametric estimation of the cause-specific cumulative incidence function
(CIF) under right-censored competing-risks data. The point estimator is the
classical Aalen-Johansen estimator (Aalen, 1978; Aalen & Johansen, 1978),
which generalises the Kaplan-Meier survival estimator to multi-state data.
The pointwise variance is the discrete-time finite-sample form with a
Greenwood-style tie correction (Pepe, 1991).

This module is a clean-room implementation written from the mathematical
specification only; no third-party survival-analysis source code (Fortran,
R, or otherwise) was consulted while writing it. Variable names follow the
statistical literature rather than any specific implementation.

References
----------
Aalen, O.O. (1978). "Nonparametric inference for a family of counting
processes." *Annals of Statistics* 6(4):701-726.

Aalen, O.O., Johansen, S. (1978). "An empirical transition matrix for
non-homogeneous Markov chains based on censored observations."
*Scandinavian Journal of Statistics* 5(3):141-150.

Pepe, M.S. (1991). "Inference for events with dependent risks in multiple
endpoint studies." *Biometrics* 47(3):1003-1014.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta, norm

from comprisk._estimators import _finish_cif
from comprisk._validation import (
    as_array,
    check_cause,
    check_groups,
    check_prediction_times,
    check_time_event,
    prediction_indices,
)

__all__ = ["CIFCurve", "CumulativeIncidence"]


@dataclass
class CIFCurve:
    """Cause-specific cumulative incidence step function.

    Stores the CIF jump times and corresponding step values plus pointwise
    variance estimates. The step function is right-continuous: the CIF at a
    query time ``q`` is the value at the latest jump time ``<= q``, or zero
    if ``q`` lies before the first jump. Beyond the stratum's last observed
    time it is NaN, as in ``cmprsk::timepoints``: no subject is followed there.

    Attributes
    ----------
    times : np.ndarray of shape (n_jumps,)
        Distinct event times for the cause of interest, in ascending order.
    cif : np.ndarray of shape (n_jumps,)
        Cumulative incidence values at the jump times.
    var : np.ndarray of shape (n_jumps,)
        Pointwise variance estimates at the jump times.
    last_time : float
        Last observed time (event or censoring) in the stratum.
    """

    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cif: np.ndarray = field(default_factory=lambda: np.zeros(0))
    var: np.ndarray = field(default_factory=lambda: np.zeros(0))
    last_time: float = np.inf

    def evaluate(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the right-continuous step function at query times.

        Parameters
        ----------
        t : array-like
            Query times.

        Returns
        -------
        cif_at_t : np.ndarray
            CIF values at the query times. Zero below the first jump, the
            value at the last jump up to ``last_time``, NaN beyond it.
        var_at_t : np.ndarray
            Pointwise variance at the query times, with the same step
            convention.
        """
        t = as_array(t, "Prediction times", np.float64)
        idx = prediction_indices(self.times, t)
        if self.times.size == 0:
            cif_out, var_out = np.zeros_like(t), np.zeros_like(t)
        else:
            # Right-continuous: index of latest jump time <= q.
            cif_out = np.where(idx >= 0, self.cif[np.clip(idx, 0, None)], 0.0)
            var_out = np.where(idx >= 0, self.var[np.clip(idx, 0, None)], 0.0)
        beyond = t > self.last_time
        return np.where(beyond, np.nan, cif_out), np.where(beyond, np.nan, var_out)


def _tie_corrected(d: float, y: float) -> float:
    """``d`` events among ``y`` at risk, times the Greenwood-style tie
    correction ``(y - d) / (y - 1)`` (1 when ``d <= 1`` or ``y <= 1``)."""
    return d if d <= 1 or y <= 1 else d * (1.0 - (d - 1.0) / (y - 1.0))


def _aalen_johansen_curves(
    time: np.ndarray, event: np.ndarray, requested_causes: list[int]
) -> dict[int, CIFCurve]:
    """Compute Aalen-Johansen CIF curves for one stratum.

    Implements the recursion in the module docstring. A single forward pass
    over the unique event times jointly tracks the Kaplan-Meier survival
    ``surv`` and per-cause cumulative incidence ``cif_k``, plus three running
    accumulators for the Pepe (1991) variance.

    The recursion always runs over *every* competing cause observed in the
    stratum: the survival decrement ``S(t) = S(t-)·(y - d)/y`` uses the total
    event count ``d`` across all causes, so every cause's CIF and variance
    depend on events the caller may not have requested. ``requested_causes``
    only selects which curves are returned; a requested cause with no events
    in this stratum yields an empty :class:`CIFCurve`.

    Returns a dict mapping each requested cause code to a ``CIFCurve``.
    """
    # --- group counts at unique event times -----------------------------------
    last_time = float(time.max())
    is_event = event > 0
    event_times = np.unique(time[is_event])
    if event_times.size == 0:
        return {k: CIFCurve(last_time=last_time) for k in requested_causes}

    # Recurse over all observed causes, not just the requested subset, so the
    # at-risk dynamics and cross-cause variance terms are complete.
    cause_codes = sorted(int(c) for c in np.unique(event[is_event]))

    # at_risk[j] = number of subjects with time >= event_times[j]
    sort_idx = np.argsort(time, kind="mergesort")
    sorted_time = time[sort_idx]
    # n_at_or_after(t) = n - searchsorted(sorted_time, t, side='left')
    at_risk = (sorted_time.size - np.searchsorted(sorted_time, event_times, side="left")).astype(
        np.float64
    )

    # d_k[j] = number of cause-k events at event_times[j]
    n_t = event_times.size
    cause_event_counts: dict[int, np.ndarray] = {}
    t_idx = np.searchsorted(event_times, time)
    in_grid = (t_idx < n_t) & is_event
    for k in cause_codes:
        mask = in_grid & (event == k)
        cause_event_counts[k] = np.bincount(t_idx[mask], minlength=n_t).astype(np.float64)
    d_total = sum(cause_event_counts.values())

    # --- forward recursion ----------------------------------------------------
    # Per-cause running CIF jump records (one append per cause-k event time).
    jump_times: dict[int, list[float]] = {k: [] for k in cause_codes}
    jump_cif: dict[int, list[float]] = {k: [] for k in cause_codes}
    jump_var: dict[int, list[float]] = {k: [] for k in cause_codes}

    # Per-cause running CIF and variance accumulators.
    # Clean-room implementation of the Aalen-Johansen-with-Pepe-variance
    # recursion: written from the mathematical specification only, no GPL
    # source consulted. Each cause maintains its own (acc_ff, acc_fb, acc_bb)
    # so that the variance treatment is symmetric across causes.
    cif_running: dict[int, float] = {k: 0.0 for k in cause_codes}
    acc_ff: dict[int, float] = {k: 0.0 for k in cause_codes}
    acc_fb: dict[int, float] = {k: 0.0 for k in cause_codes}
    acc_bb: dict[int, float] = {k: 0.0 for k in cause_codes}

    surv = 1.0  # left-continuous KM survival, S(t-)
    causes_seen: set[int] = set()

    for j in range(n_t):
        y = at_risk[j]
        d = d_total[j]
        if y <= 0 or d <= 0:
            continue

        surv_left = surv  # S(t-)
        # Update per-cause CIFs using S(t-).
        cif_left = dict(cif_running)  # snapshot F(t-)
        for k in cause_codes:
            d_k = cause_event_counts[k][j]
            if d_k > 0:
                cif_running[k] = cif_left[k] + surv_left * d_k / y
        # Update KM survival.
        surv = surv_left * (y - d) / y
        causes_seen.update(k for k in cause_codes if cause_event_counts[k][j] > 0)
        if surv == 0.0 and len(causes_seen) == 1:
            # Everyone is accounted for and every event so far is this cause,
            # so its CIF is exactly 1. The running sum only reaches 1 up to
            # rounding (0.9999999999999999 or 1.0000000000000002), which would
            # put the estimate just inside or outside the [0, 1] boundary.
            (only,) = causes_seen
            cif_running[only] = 1.0

        # Variance accumulator updates use the post-jump F(t) and S(t). For
        # cause m, F_m(t) depends on this time's hazard increments through
        # dLambda_m (directly and through S) and through the other causes only
        # by their sum (through S), with the same derivative for each. So the
        # other causes enter as one pooled count, d - d_m: its variance under
        # the tie correction includes the negative covariances between the
        # other causes, and splitting a competing cause into two codes leaves
        # every variance unchanged.
        for m in cause_codes:
            d_m = cause_event_counts[m][j]
            d_other = d - d_m
            if surv > 0.0:
                b = 1.0 / surv
                a_other = cif_running[m] / surv
                a_self = 1.0 + a_other
            else:
                # Nobody is left after this time, so no later jump of F_m
                # depends on S(t): only the direct term remains.
                b = 0.0
                a_other = 0.0
                a_self = 1.0
            if d_m > 0:
                sigma = surv_left * surv_left * _tie_corrected(d_m, y) / (y * y)
                acc_ff[m] += a_self * a_self * sigma
                acc_fb[m] += a_self * b * sigma
                acc_bb[m] += b * b * sigma
            if d_other > 0 and surv > 0.0:
                sigma = surv_left * surv_left * _tie_corrected(d_other, y) / (y * y)
                acc_ff[m] += a_other * a_other * sigma
                acc_fb[m] += a_other * b * sigma
                acc_bb[m] += b * b * sigma

        # Emit a jump record for each cause that had an event at this time.
        for k in cause_codes:
            if cause_event_counts[k][j] > 0:
                f_now = cif_running[k]
                v_now = acc_ff[k] + f_now * f_now * acc_bb[k] - 2.0 * f_now * acc_fb[k]
                jump_times[k].append(float(event_times[j]))
                jump_cif[k].append(float(f_now))
                jump_var[k].append(float(v_now))

    fitted = {
        k: CIFCurve(
            times=np.asarray(jump_times[k], dtype=np.float64),
            cif=_finish_cif(np.asarray(jump_cif[k], dtype=np.float64), n_t),
            var=np.asarray(jump_var[k], dtype=np.float64),
            last_time=last_time,
        )
        for k in cause_codes
    }
    return {k: fitted.get(k, CIFCurve(last_time=last_time)) for k in requested_causes}


class CumulativeIncidence:
    """Aalen-Johansen cumulative incidence estimator with Pepe variance.

    Estimates the cause-specific cumulative incidence function and pointwise
    variance for one or more competing event types, optionally stratified by
    a grouping variable.

    Parameters
    ----------
    cause_codes : list of int, optional
        Positive integer event codes to fit. If ``None`` (default) the codes
        are inferred from the data as the sorted unique positive values of
        ``event``.

    Attributes
    ----------
    curves_ : dict
        Maps ``(group, cause)`` to a :class:`CIFCurve`. When ``group`` is
        not supplied, keys take the form ``(None, cause)``.

    Notes
    -----
    Event coding: ``0`` denotes censoring; positive integers index the
    competing causes. The estimator is consistent under independent
    right-censoring with discrete or continuous event-time distributions
    (Aalen & Johansen, 1978).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import CumulativeIncidence
    >>> ci = CumulativeIncidence().fit(time=time, event=event)
    >>> cif, var = ci.curves_[(None, 1)].evaluate(np.array([0.5, 1.0]))
    >>> bool(np.all((cif >= 0) & (cif <= 1)))
    True
    """

    def __init__(self, cause_codes: list[int] | None = None) -> None:
        self.cause_codes = cause_codes

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(
        self,
        time: np.ndarray | None = None,
        event: np.ndarray | None = None,
        *,
        group: np.ndarray | None = None,
    ) -> CumulativeIncidence:
        """Fit the estimator.

        Parameters
        ----------
        time : array-like of shape (n,)
            Observed times: finite and non-negative.
        event : array-like of shape (n,)
            Event codes: ``0`` = censored, positive integers = causes.
            Whole-number floats such as ``1.0`` are accepted; negative or
            fractional codes raise ``ValueError``.
        group : array-like of shape (n,), optional
            Grouping variable. When supplied, a separate CIF is fit per
            ``(group, cause)`` pair. A missing label raises ``ValueError``.

        Returns
        -------
        self : CumulativeIncidence
            Fitted estimator. ``self.curves_`` exposes the fitted curves.
        """
        if time is None or event is None:
            raise ValueError("`time` and `event` are required.")

        time_arr, event_int = check_time_event(time, event)

        # Determine the cause codes to fit.
        if self.cause_codes is None:
            causes = sorted(int(c) for c in np.unique(event_int) if c > 0)
        else:
            causes = [check_cause(c) for c in self.cause_codes]

        # Determine grouping.
        if group is None:
            group_arr: np.ndarray | None = None
            group_keys: list = [None]
        else:
            group_arr = check_groups(group, "group")
            group_keys = sorted({g.item() if hasattr(g, "item") else g for g in group_arr})

        curves: dict[tuple, CIFCurve] = {}
        for g in group_keys:
            mask = np.ones(time_arr.shape[0], dtype=bool) if group_arr is None else group_arr == g
            stratum_curves = _aalen_johansen_curves(time_arr[mask], event_int[mask], causes)
            for k, curve in stratum_curves.items():
                curves[(g, k)] = curve

        self.curves_ = curves
        return self

    # ------------------------------------------------------------------
    # timepoints
    # ------------------------------------------------------------------
    def timepoints(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate every fitted curve at a common set of query times.

        Curves are returned in a deterministic order: sorted by
        ``(str(group), cause)`` so that single-group fits and grouped fits
        share the same key convention.

        Parameters
        ----------
        t : array-like
            Query times.

        Returns
        -------
        est : np.ndarray of shape (n_curves, n_t)
            Cumulative incidence at the query times. NaN beyond the group's
            last observed time, as in ``cmprsk::timepoints``.
        var : np.ndarray of shape (n_curves, n_t)
            Pointwise variance at the query times, NaN where ``est`` is.
        """
        if not hasattr(self, "curves_"):
            raise RuntimeError("CumulativeIncidence must be fit before timepoints().")

        # Here too, since an all-censored fit has no curve to evaluate.
        t_arr = check_prediction_times(t)
        keys = sorted(self.curves_.keys(), key=lambda gk: (str(gk[0]), gk[1]))
        self._timepoints_keys_ = keys

        n_curves = len(keys)
        n_t = t_arr.shape[0]
        est = np.zeros((n_curves, n_t), dtype=np.float64)
        var = np.zeros((n_curves, n_t), dtype=np.float64)
        for i, key in enumerate(keys):
            est[i], var[i] = self.curves_[key].evaluate(t_arr)
        return est, var


CI_METHODS = ("loglog", "conservative")


def _cif_interval(
    time: np.ndarray,
    event: np.ndarray,
    t: float,
    *,
    cause: int = 1,
    level: float = 0.95,
    method: str = "loglog",
) -> tuple[float, float, float]:
    """Aalen-Johansen cumulative incidence of ``cause`` at ``t`` with a confidence interval.

    Returns ``(estimate, lower, upper)``.

    ``method="loglog"`` is the interval of R ``tidycmprsk::cuminc``, the method
    Pintilie (2006) recommends: the Aalen-Johansen variance on the log(-log) scale,
    ``F ** exp(±z · se / (F · log F))``. It is undefined, and returned as NaN,
    when the estimate is 0 or 1. The variance changes only at target-event
    times, so censoring after the last target event before ``t`` does not
    widen this interval. Beyond the last observed time (``t > max(time)``) the
    estimate and this interval are NaN, as in ``cmprsk::timepoints``.

    ``method="conservative"`` gives Clopper-Pearson limits on the bin size
    ``n``. The lower limit counts only the target events observed by ``t``.
    The upper limit also counts every subject censored before ``t`` as a target
    event. Each subject's true outcome at ``t`` lies between these two counts,
    so for independent, identically distributed subjects the coverage is at
    least ``level`` for any censoring pattern. These limits stay defined beyond
    the last observed time. The interval is wide when much of the follow-up is
    censored before ``t``.

    Pintilie, M. (2006). *Competing Risks: A Practical Perspective*. Wiley.
    https://doi.org/10.1002/9780470870709
    """
    if method not in CI_METHODS:
        raise ValueError(f"method must be one of {CI_METHODS}, got {method!r}")
    curve = (
        CumulativeIncidence(cause_codes=[cause]).fit(time=time, event=event).curves_[(None, cause)]
    )
    cif_at, var_at = curve.evaluate(np.array([t], dtype=np.float64))
    est, var = float(cif_at[0]), float(var_at[0])
    alpha = 1.0 - level
    if method == "loglog":
        if not 0.0 < est < 1.0:
            return est, float("nan"), float("nan")
        z = float(norm.ppf(1.0 - alpha / 2.0))
        shift = z * np.sqrt(var) / (est * np.log(est))
        # A huge shift (estimate near 0 or 1) overflows exp; the limits then
        # go to 0 and 1, as in R.
        with np.errstate(over="ignore"):
            lo, hi = sorted((est ** np.exp(shift), est ** np.exp(-shift)))
        return est, float(lo), float(hi)
    n = time.size
    known = int(np.count_nonzero((event == cause) & (time <= t)))
    possible = known + int(np.count_nonzero((event == 0) & (time < t)))
    lo = 0.0 if known == 0 else float(beta.ppf(alpha / 2.0, known, n - known + 1))
    hi = 1.0 if possible == n else float(beta.ppf(1.0 - alpha / 2.0, possible + 1, n - possible))
    return est, lo, hi
