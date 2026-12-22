"""Competing-risks evaluation: time-dep AUC + Brier/IBS + iAUC + calibration.

Modelled on R ``riskRegression::Score`` for competing risks. One entry
point :func:`score_cr` accepts a dict of model name to (n_test,
n_eval_times) CIF probability matrix and returns per-(model, time) AUC
and Brier with optional bootstrap CIs, plus integrated AUC and IBS.
:func:`calibration_cr` produces tidy quantile-decile calibration plot
data — predicted bin midpoint, Aalen-Johansen empirical CIF on bin
subjects, and a per-bin 95% CI — to feed a facet_wrap-style plot.

References
----------
Blanche, P., Dartigues, J.-F., Jacqmin-Gadda, H. (2013). "Estimating and
comparing time-dependent areas under receiver operating characteristic
curves for censored event times with competing risks." *Statistics in
Medicine* 32(30): 5381-5397.

Gerds, T.A., Schumacher, M. (2006). "Consistent estimation of the
expected Brier score in general survival models with right-censored
event times." *Biometrical Journal* 48(6): 1029-1040.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from comprisk._validation import as_array, check_cause, check_time_event
from comprisk.cumulative_incidence import CI_METHODS, _cif_interval
from comprisk.metrics import _ghat_at, _ghat_minus, _km_censoring_cr

__all__ = ["ScoreResult", "calibration_cr", "score_cr"]


@dataclass
class ScoreResult:
    """Container for :func:`score_cr` output.

    Attributes
    ----------
    auc : pandas.DataFrame
        Columns ``model, times, AUC, lower, upper``. ``lower``/``upper``
        are ``NaN`` when ``n_bootstrap == 0``.
    brier : pandas.DataFrame
        Columns ``model, times, Brier, lower, upper``.
    iauc : pandas.DataFrame
        Columns ``model, iAUC, lower, upper``.
    ibs : pandas.DataFrame
        Columns ``model, IBS, lower, upper``. IBS is the trapezoidal
        average of Brier(t) over the eval times where it is defined, divided
        by the length of that span. riskRegression's ``IBS`` instead
        integrates from time 0 to each eval time, so the two agree only on the
        same span.
    calibration : pandas.DataFrame
        Quantile-decile calibration plot data, populated when
        ``score_cr(..., calibration_at=...)`` is supplied. Empty
        DataFrame with the canonical schema otherwise. Columns:
        ``model, times, predicted_decile, observed_freq, lower_ci,
        upper_ci, bin_n, n_at_risk``.
    """

    auc: pd.DataFrame
    brier: pd.DataFrame
    iauc: pd.DataFrame
    ibs: pd.DataFrame
    calibration: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=_CALIB_COLS))


# ---------------------------------------------------------------------------
# KM-of-censoring under CR with the events-first tie convention
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Per-time AUC + Brier for one model on one (sub)sample
# ---------------------------------------------------------------------------


def _per_time_auc_brier(
    probs: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    eval_times: np.ndarray,
    t_unique: np.ndarray,
    G: np.ndarray,
    cause: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Time-dep AUC (Blanche 2013) + IPCW Brier (Gerds-Schumacher 2006,
    CR-extended) for one model.

    Parameters
    ----------
    probs : (n, T) ndarray
        Predicted CIF for ``cause`` at each ``eval_times[k]``.
    time, event : (n,) ndarrays
    eval_times : (T,) ndarray
    t_unique, G : ndarrays
        KM-censoring estimator (sorted unique knots + survivor).
    cause : int
        Cause of interest.

    Returns
    -------
    (auc, brier) : (T,) ndarrays
    """
    n, T = probs.shape
    auc_out = np.full(T, np.nan)
    brier_out = np.full(T, np.nan)

    G_left_T = _ghat_minus(t_unique, G, time)
    G_at_eval = _ghat_at(t_unique, G, eval_times)

    is_known = event != 0
    is_cause = event == cause
    t_max = time.max()

    # Case-side weight 1/G(T_i^-); guard against zero G_left_T.
    # Subjects censored before t (event==0 & time<=t) contribute zero.
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_GleftT = np.where(G_left_T > 0, 1.0 / G_left_T, 0.0)

    for k in range(T):
        t = float(eval_times[k])
        if t > t_max:
            break  # nobody is followed to t (eval_times increase)
        p = probs[:, k]
        G_t = float(G_at_eval[k])
        is_cont = time > t
        has_cont = bool(is_cont.any())
        if has_cont and not (np.isfinite(G_t) and G_t > 0.0):
            continue  # 1/G(t) is needed for the subjects still followed
        # 1/G(t) only weights subjects still followed; with none, G(t) can be 0.
        G_cont = G_t if has_cont else 1.0

        # is_case: experienced cause-of-interest by t
        # is_cont: still at risk past t (event-free past t)
        # is_other_event: experienced any event by t with known status (cases or competing-by-t)
        is_case = is_cause & (time <= t)
        is_event_by_t = is_known & (time <= t)

        # ---- IPCW Brier ----
        # Three contribution paths (subjects censored before t are dropped):
        #   case        : (1 - p)^2 / G(T_i^-)
        #   competing   : (0 - p)^2 / G(T_i^-)
        #   control     : (0 - p)^2 / G(t)
        is_comp_by_t = is_event_by_t & ~is_cause
        sq_case = np.where(is_case, (1.0 - p) ** 2 * inv_GleftT, 0.0)
        sq_comp = np.where(is_comp_by_t, p**2 * inv_GleftT, 0.0)
        sq_cont = np.where(is_cont, p**2 / G_cont, 0.0)
        brier_out[k] = float(sq_case.sum() + sq_comp.sum() + sq_cont.sum()) / n

        # ---- IPCW AUC (Blanche 2013, cumulative-cases / dynamic-controls) ----
        # Controls are everyone whose status at t is observed and is NOT
        # a cause-of-interest event by t. Two control sub-populations:
        #   - T_j > t (event-free past t)              weight 1 / G(t)
        #   - competing event at time <= t             weight 1 / G(T_j^-)
        case_idx = np.flatnonzero(is_case)
        cont_surv_idx = np.flatnonzero(is_cont)
        cont_comp_idx = np.flatnonzero(is_comp_by_t)
        if case_idx.size == 0 or (cont_surv_idx.size + cont_comp_idx.size) == 0:
            continue

        w_i = inv_GleftT[case_idx]
        if w_i.sum() <= 0:
            continue

        cont_idx = np.concatenate([cont_surv_idx, cont_comp_idx])
        w_j = np.empty(cont_idx.size, dtype=float)
        w_j[: cont_surv_idx.size] = 1.0 / G_cont
        w_j[cont_surv_idx.size :] = inv_GleftT[cont_comp_idx]

        # Sort-based concordance count weighted by w_i, w_j.
        p_i = p[case_idx]
        p_j = p[cont_idx]
        order = np.argsort(p_j, kind="stable")
        p_j_sorted = p_j[order]
        w_j_sorted = w_j[order]
        cum_w = np.concatenate(([0.0], np.cumsum(w_j_sorted)))

        left = np.searchsorted(p_j_sorted, p_i, side="left")
        right = np.searchsorted(p_j_sorted, p_i, side="right")
        W_lt = cum_w[left]
        W_eq = cum_w[right] - cum_w[left]

        denom = float(w_i.sum() * w_j.sum())
        if denom <= 0:
            continue
        numer = float((w_i * (W_lt + 0.5 * W_eq)).sum())
        auc_out[k] = numer / denom

    return auc_out, brier_out


def _trap_mean(times: np.ndarray, vals: np.ndarray, window: np.ndarray | None = None) -> float:
    """Trapezoidal time-average of ``vals`` over ``times``.

    Without ``window`` the average runs over the times where ``vals`` is
    finite. With a boolean ``window`` it runs over exactly those times, and is
    NaN if any of them is not finite, so averages that share a window are
    over the same span. Returns ``NaN`` if fewer than two values remain or
    the time span is zero.
    """
    times = np.asarray(times, dtype=float)
    vals = np.asarray(vals, dtype=float)
    if window is None:
        mask = np.isfinite(vals) & np.isfinite(times)
    else:
        mask = np.asarray(window, dtype=bool)
        if not np.all(np.isfinite(vals[mask])):
            return float("nan")
    times = times[mask]
    vals = vals[mask]
    if times.size < 2:
        return float("nan")
    span = float(times[-1] - times[0])
    if span <= 0:
        return float("nan")
    return float(np.trapezoid(vals, times) / span)


# ---------------------------------------------------------------------------
# Bootstrap workhorse
# ---------------------------------------------------------------------------

# (per-time label, time-averaged label, ``metrics`` key), in auc/brier order.
_METRICS = (("AUC", "iAUC", "auc"), ("Brier", "IBS", "brier"))


def _pct_interval(boot, lo_q, hi_q, defined=None):
    """Percentile interval over the replicate axis, ignoring NaN replicates;
    NaN where every replicate is NaN or where ``defined`` is False."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices
        lo = np.nanpercentile(boot, lo_q, axis=0)
        hi = np.nanpercentile(boot, hi_q, axis=0)
    if defined is not None:
        lo[~defined] = np.nan
        hi[~defined] = np.nan
    return lo, hi


def _bootstrap_one(
    seed: int,
    pred_arrs: list,
    time: np.ndarray,
    event: np.ndarray,
    eval_times: np.ndarray,
    cause: int,
) -> np.ndarray:
    """One bootstrap iteration. Refits KM-censoring on the resample.

    Returns a ``(n_models, T, 2)`` array stacking ``[auc, brier]`` along
    the last axis.
    """
    rng = np.random.default_rng(seed)
    n = time.size
    idx = rng.integers(0, n, size=n)
    t_b = time[idx]
    e_b = event[idx]
    tu_b, G_b = _km_censoring_cr(t_b, e_b)
    out = np.full((len(pred_arrs), eval_times.size, 2), np.nan)
    for m, p in enumerate(pred_arrs):
        a, b = _per_time_auc_brier(p[idx], t_b, e_b, eval_times, tu_b, G_b, cause)
        out[m, :, 0] = a
        out[m, :, 1] = b
    return out


# ---------------------------------------------------------------------------
# Quantile-decile calibration (Phase 2)
# ---------------------------------------------------------------------------


_CALIB_COLS = [
    "model",
    "times",
    "predicted_decile",
    "observed_freq",
    "lower_ci",
    "upper_ci",
    "bin_n",
    "n_at_risk",
]


def _quantile_bins(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign each entry of ``p`` to a quantile-decile bin in ``0..n_bins-1``.

    Mirrors R's ``cut(quantile(p, probs=seq(0, 1, length.out=q+1)),
    include.lowest=TRUE)``: bins are right-closed except the leftmost
    which is closed on both ends.
    """
    breaks = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    inner = breaks[1:-1]
    return np.digitize(p, inner, right=True).astype(np.intp)


def _calibration_one_model(
    name: str,
    probs: np.ndarray,
    test_time: np.ndarray,
    test_event: np.ndarray,
    eval_times: np.ndarray,
    cause: int,
    n_bins: int,
    level: float,
    ci_method: str,
) -> list[dict]:
    """Per-(time, bin) calibration rows for one model."""
    rows: list[dict] = []
    for k, t in enumerate(eval_times.tolist()):
        p_t = probs[:, k]
        bin_id = _quantile_bins(p_t, n_bins)
        for b in range(n_bins):
            mask = bin_id == b
            bin_count = int(mask.sum())
            if bin_count == 0:
                continue
            bin_time = test_time[mask]
            obs, lo, hi = _cif_interval(
                bin_time, test_event[mask], t, cause=cause, level=level, method=ci_method
            )
            rows.append(
                {
                    "model": name,
                    "times": t,
                    "predicted_decile": float(p_t[mask].mean()),
                    "observed_freq": obs,
                    "lower_ci": lo,
                    "upper_ci": hi,
                    "bin_n": bin_count,
                    "n_at_risk": int(np.count_nonzero(bin_time >= t)),
                }
            )
    return rows


def _check_eval_inputs(predictions, test_time, test_event, eval_times, cause):
    """Validate the inputs ``score_cr`` and ``calibration_cr`` share.

    Times and ``eval_times`` must be finite, times non-negative, event
    codes non-negative integers with 0 for censoring, ``cause`` a positive code (a warning if it never
    occurs in ``test_event``), and every prediction a finite
    ``(n_test, n_eval_times)`` matrix.
    """
    test_time, test_event = check_time_event(test_time, test_event)
    eval_times = as_array(eval_times, "eval_times", float)
    n, T = test_time.size, eval_times.size
    if eval_times.ndim != 1 or T == 0:
        raise ValueError("eval_times must be non-empty and one-dimensional")
    if not np.all(np.isfinite(eval_times)):
        raise ValueError("eval_times must be finite (no NaN or infinite values)")
    if not np.all(np.diff(eval_times) > 0):
        raise ValueError("eval_times must be strictly increasing")
    if not predictions:
        raise ValueError("predictions must contain at least one model")
    cause = check_cause(cause)
    if not np.any(test_event == cause):
        warnings.warn(
            f"no events of cause {cause} in test_event; the scores for this cause are not "
            "informative.",
            RuntimeWarning,
            stacklevel=3,
        )
    arrays = {}
    for name, arr in predictions.items():
        probs = as_array(arr, f"predictions[{name!r}]", float)
        if probs.shape != (n, T):
            raise ValueError(f"predictions[{name!r}] shape {probs.shape} != expected ({n}, {T})")
        if not np.all(np.isfinite(probs)):
            raise ValueError(f"predictions[{name!r}] contains missing or non-finite values")
        if np.any((probs < 0.0) | (probs > 1.0)):
            raise ValueError(f"predictions[{name!r}] must be probabilities in [0, 1]")
        arrays[name] = probs
    return arrays, test_time, test_event, eval_times, cause


def calibration_cr(
    predictions: Mapping[str, np.ndarray],
    test_time: np.ndarray,
    test_event: np.ndarray,
    eval_times: np.ndarray,
    *,
    cause: int = 1,
    n_bins: int = 10,
    confidence_level: float = 0.95,
    ci_method: str = "loglog",
) -> pd.DataFrame:
    """Quantile-decile calibration plot data with a per-bin confidence interval.

    Tidy / long-form one-call replacement for the R
    ``riskRegression::plotCalibration(method="quantile", q=10)`` block.
    For every ``(model, eval_time)`` pair the predicted CIF values are
    partitioned into ``n_bins`` quantile bins; per bin the predicted
    midpoint is the bin mean of predicted CIF, the observed frequency is
    the Aalen-Johansen empirical cumulative incidence (cause of interest)
    fit on the bin's subjects and evaluated at the eval time.

    The default interval (``ci_method="loglog"``) is the one R
    ``tidycmprsk::cuminc`` reports: the Aalen-Johansen variance on the
    log(-log) scale. It is NaN when the observed frequency is 0 or 1. When the
    eval time is beyond the last observed time in a bin, the observed
    frequency and this interval are NaN, as in tidycmprsk.

    The default interval is approximate and pointwise, and assumes censoring
    independent of the outcome within a bin. It widens with censoring, but
    when most of a bin is censored well before the eval time it can be much
    too narrow. The variance changes only at target-event times, so censoring
    after the last target event does not widen it at all. ``n_at_risk``, the
    number of bin subjects still followed at the eval time, flags these bins.

    ``ci_method="conservative"`` gives Clopper-Pearson limits that treat each
    subject censored before the eval time as having no target event (lower
    limit) or a target event (upper limit). For independent, identically
    distributed subjects within a bin its coverage is at least
    ``confidence_level`` for any censoring pattern, and it also gives limits
    for bins with no target events. It is wide when much of the bin is
    censored early.

    Parameters
    ----------
    predictions : Mapping[str, ndarray]
        ``model_name -> CIF`` array of shape ``(n_test, n_eval_times)``
        evaluated at the same ``eval_times``. Each value must be a probability in [0, 1].
    test_time, test_event : array-like
        Held-out fold time and event code (``0`` = censoring; ``cause``
        = cause of interest; other positive ints = competing events).
    eval_times : array-like of float
        Times at which calibration is evaluated, finite and strictly
        increasing. The same eval-time column index is used across all models.
    cause : int, default 1
    n_bins : int, default 10
        Number of quantile bins per (model, time). Mirrors R's
        ``q`` parameter.
    confidence_level : float, default 0.95
        Confidence level of the per-bin interval.
    ci_method : {"loglog", "conservative"}, default "loglog"
        Per-bin interval, as described above.

    Returns
    -------
    pandas.DataFrame
        Long-form, one row per (model, eval_time, bin). Columns:
        ``model, times, predicted_decile, observed_freq, lower_ci,
        upper_ci, bin_n, n_at_risk``. ``n_at_risk`` is the number of
        bin subjects still under follow-up at the eval time. Rows for empty
        bins are dropped.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import calibration_cr
    >>> pred = rng.uniform(0, 0.6, (200, 1))  # predicted cause-1 CIF at t = 1
    >>> calib = calibration_cr({"model": pred}, time, event, np.array([1.0]), n_bins=4)
    >>> len(calib)
    4
    >>> list(calib.columns)
    ['model', 'times', 'predicted_decile', 'observed_freq', 'lower_ci', 'upper_ci', 'bin_n', 'n_at_risk']
    """
    arrays, test_time, test_event, eval_times, cause = _check_eval_inputs(
        predictions, test_time, test_event, eval_times, cause
    )
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be in (0, 1)")
    if ci_method not in CI_METHODS:
        raise ValueError(f"ci_method must be one of {CI_METHODS}, got {ci_method!r}")

    rows: list[dict] = []
    for name, probs in arrays.items():
        rows.extend(
            _calibration_one_model(
                name,
                probs,
                test_time,
                test_event,
                eval_times,
                cause,
                n_bins,
                confidence_level,
                ci_method,
            )
        )
    return pd.DataFrame(rows, columns=_CALIB_COLS)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _calibration_columns(grid, times):
    """Prefer exact matches. Accept one rounding step only if unambiguous."""
    requested = as_array(times, "calibration_at", float)
    if requested.ndim != 1 or not requested.size or not np.isfinite(requested).all():
        raise ValueError("calibration_at must be non-empty, finite and one-dimensional")
    pos = np.searchsorted(grid, requested)
    left = np.maximum(pos - 1, 0)
    right = np.minimum(pos, grid.size - 1)
    exact = grid[right] == requested
    with np.errstate(over="ignore", under="ignore"):
        below = (pos > 0) & (grid[left] == np.nextafter(requested, -np.inf))
        above = (pos < grid.size) & (grid[right] == np.nextafter(requested, np.inf))
    missing = ~exact & ~(below ^ above)
    if missing.any():
        raise ValueError(
            f"calibration_at entries {requested[missing].tolist()} are not in eval_times "
            "or have two adjacent grid points as possible matches"
        )
    return np.where(exact | above, right, left)


def score_cr(
    predictions: Mapping[str, np.ndarray],
    test_time: np.ndarray,
    test_event: np.ndarray,
    eval_times: np.ndarray,
    *,
    cause: int = 1,
    metrics: Sequence[str] = ("auc", "brier"),
    n_bootstrap: int = 0,
    confidence_level: float = 0.95,
    n_jobs: int = -1,
    random_state: int | None = None,
    calibration_at: Sequence[float] | None = None,
    calibration_n_bins: int = 10,
    calibration_ci_method: str = "loglog",
) -> ScoreResult:
    """Competing-risks time-dep AUC, Brier, IBS, iAUC.

    One-call replacement for the AUC/Brier block of R
    ``riskRegression::Score`` in CR mode. Accepts an arbitrary number of
    candidate models as a dict of name to (n_test, n_eval_times) CIF
    probability matrix at the cause of interest.

    Parameters
    ----------
    predictions : Mapping[str, ndarray]
        ``model_name -> CIF`` array of shape ``(n_test, n_eval_times)``
        evaluated at the same ``eval_times``. Each value must be a probability in [0, 1].
    test_time : array-like of float
        Observed time per test subject.
    test_event : array-like of int
        Event code per test subject. ``0`` is censoring; ``cause`` is
        the cause of interest; any other positive integer is a competing
        event.
    eval_times : array-like of float
        Times at which the metrics are evaluated, finite and strictly
        increasing. Must align with the columns of every prediction matrix.
    cause : int, default 1
        Cause of interest.
    metrics : sequence of str, default ``("auc", "brier")``
        Subset of ``{"auc", "brier"}``. iAUC is reported when ``"auc"``
        is present; IBS when ``"brier"`` is present.
    n_bootstrap : int, default 0
        Number of bootstrap resamples for 95% CIs. ``0`` skips CI
        computation and leaves ``lower``/``upper`` as ``NaN``.
    confidence_level : float, default 0.95
    n_jobs : int, default -1
        Number of parallel workers for the bootstrap loop.
    random_state : int or None, default None
        Seed for the bootstrap.
    calibration_at : sequence of float, optional
        When supplied, populates ``ScoreResult.calibration`` by
        delegating to :func:`calibration_cr` at these times. The
        prediction columns at each ``calibration_at`` time are taken from
        the matching ``eval_times`` column; every entry of
        ``calibration_at`` must be present in ``eval_times``. An exact match
        takes precedence. If only one neighbour is one floating-point step
        away, both prediction and observation use that grid time.
    calibration_n_bins : int, default 10
        Number of quantile bins for the calibration block.
    calibration_ci_method : {"loglog", "conservative"}, default "loglog"
        Per-bin interval for the calibration block. See :func:`calibration_cr`.

    Returns
    -------
    ScoreResult

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 3))
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import CompetingRiskForest, score_cr
    >>> forest = CompetingRiskForest(n_estimators=20, random_state=0).fit(X[:150], time[:150], event[:150])
    >>> eval_times = np.array([0.5, 1.0])
    >>> cif = forest.predict_cif(X[150:], times=eval_times)[:, 0, :]  # cause 1
    >>> res = score_cr({"forest": cif}, time[150:], event[150:], eval_times, cause=1)
    >>> list(res.auc.columns[:3])
    ['model', 'times', 'AUC']
    """
    arrays, test_time, test_event, eval_times, cause = _check_eval_inputs(
        predictions, test_time, test_event, eval_times, cause
    )
    T = eval_times.size

    metric_set = {m.lower() for m in metrics}
    bad = metric_set - {"auc", "brier"}
    if bad:
        raise ValueError(f"unknown metrics: {sorted(bad)}; expected subset of {{'auc','brier'}}")
    if not metric_set:
        raise ValueError("metrics must be non-empty")

    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be in (0, 1)")

    model_names: list[str] = list(arrays)
    pred_arrs: list[np.ndarray] = list(arrays.values())
    beyond = eval_times > test_time.max()
    if beyond.any():
        warnings.warn(
            f"eval_times {eval_times[beyond].tolist()} are beyond the last observed time "
            f"({test_time.max():g}); AUC and Brier are NaN there and iAUC and IBS average "
            "over the remaining times.",
            RuntimeWarning,
            stacklevel=2,
        )

    tu, G = _km_censoring_cr(test_time, test_event)

    # Point estimates
    n_m = len(model_names)
    auc_pt = np.full((n_m, T), np.nan)
    brier_pt = np.full((n_m, T), np.nan)
    for m, p in enumerate(pred_arrs):
        a, b = _per_time_auc_brier(p, test_time, test_event, eval_times, tu, G, cause)
        auc_pt[m] = a
        brier_pt[m] = b

    # iAUC and IBS average over the eval times where the point estimate is
    # defined (AUC is undefined before the first case). Bootstrap replicates
    # use the same window, so the interval describes the same average.
    auc_window = np.isfinite(auc_pt)
    brier_window = np.isfinite(brier_pt)
    windows = (auc_window, brier_window)
    for (label, avg, metric), window in zip(_METRICS, windows, strict=True):
        undefined = ~window.all(axis=0) & ~beyond
        if metric in metric_set and undefined.any():
            warnings.warn(
                f"{label} is not estimable at eval_times {eval_times[undefined].tolist()}; "
                f"{avg} averages over the remaining times.",
                RuntimeWarning,
                stacklevel=2,
            )

    # Bootstrap CIs
    auc_lo = np.full_like(auc_pt, np.nan)
    auc_hi = np.full_like(auc_pt, np.nan)
    brier_lo = np.full_like(brier_pt, np.nan)
    brier_hi = np.full_like(brier_pt, np.nan)
    iauc_lo = np.full(n_m, np.nan)
    iauc_hi = np.full(n_m, np.nan)
    ibs_lo = np.full(n_m, np.nan)
    ibs_hi = np.full(n_m, np.nan)

    if n_bootstrap > 0:
        ss = np.random.SeedSequence(random_state)
        seeds = ss.generate_state(n_bootstrap)
        boot = Parallel(n_jobs=n_jobs)(
            delayed(_bootstrap_one)(
                int(seeds[b]), pred_arrs, test_time, test_event, eval_times, cause
            )
            for b in range(n_bootstrap)
        )
        boot = np.stack(boot, axis=0)  # (B, n_m, T, 2)
        alpha = 1.0 - confidence_level
        lo_q = 100.0 * alpha / 2.0
        hi_q = 100.0 * (1.0 - alpha / 2.0)
        auc_b = boot[..., 0]
        brier_b = boot[..., 1]
        for (label, avg, metric), vals, window in zip(
            _METRICS, (auc_b, brier_b), windows, strict=True
        ):
            n_short = int((np.isnan(vals) & window).any(axis=(1, 2)).sum())
            if metric in metric_set and n_short:
                warnings.warn(
                    f"In {n_short} of {n_bootstrap} bootstrap replicates {label} could not be "
                    f"scored at some eval times; they are left out of the {label} interval "
                    f"at those times and out of the {avg} interval.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        # No interval where the point estimate itself is undefined.
        auc_lo, auc_hi = _pct_interval(auc_b, lo_q, hi_q, auc_window)
        brier_lo, brier_hi = _pct_interval(brier_b, lo_q, hi_q, brier_window)

        iauc_b = np.array(
            [
                [_trap_mean(eval_times, auc_b[b, m], auc_window[m]) for m in range(n_m)]
                for b in range(n_bootstrap)
            ]
        )
        ibs_b = np.array(
            [
                [_trap_mean(eval_times, brier_b[b, m], brier_window[m]) for m in range(n_m)]
                for b in range(n_bootstrap)
            ]
        )
        iauc_lo, iauc_hi = _pct_interval(iauc_b, lo_q, hi_q)
        ibs_lo, ibs_hi = _pct_interval(ibs_b, lo_q, hi_q)

    # Pack DataFrames
    auc_rows = []
    brier_rows = []
    iauc_rows = []
    ibs_rows = []
    for m, name in enumerate(model_names):
        for k in range(T):
            auc_rows.append(
                {
                    "model": name,
                    "times": float(eval_times[k]),
                    "AUC": float(auc_pt[m, k]),
                    "lower": float(auc_lo[m, k]),
                    "upper": float(auc_hi[m, k]),
                }
            )
            brier_rows.append(
                {
                    "model": name,
                    "times": float(eval_times[k]),
                    "Brier": float(brier_pt[m, k]),
                    "lower": float(brier_lo[m, k]),
                    "upper": float(brier_hi[m, k]),
                }
            )
        iauc_rows.append(
            {
                "model": name,
                "iAUC": _trap_mean(eval_times, auc_pt[m], auc_window[m]),
                "lower": float(iauc_lo[m]),
                "upper": float(iauc_hi[m]),
            }
        )
        ibs_rows.append(
            {
                "model": name,
                "IBS": _trap_mean(eval_times, brier_pt[m], brier_window[m]),
                "lower": float(ibs_lo[m]),
                "upper": float(ibs_hi[m]),
            }
        )

    auc_cols = ["model", "times", "AUC", "lower", "upper"]
    brier_cols = ["model", "times", "Brier", "lower", "upper"]
    iauc_cols = ["model", "iAUC", "lower", "upper"]
    ibs_cols = ["model", "IBS", "lower", "upper"]
    auc_df = (
        pd.DataFrame(auc_rows, columns=auc_cols)
        if "auc" in metric_set
        else pd.DataFrame(columns=auc_cols)
    )
    brier_df = (
        pd.DataFrame(brier_rows, columns=brier_cols)
        if "brier" in metric_set
        else pd.DataFrame(columns=brier_cols)
    )
    iauc_df = (
        pd.DataFrame(iauc_rows, columns=iauc_cols)
        if "auc" in metric_set
        else pd.DataFrame(columns=iauc_cols)
    )
    ibs_df = (
        pd.DataFrame(ibs_rows, columns=ibs_cols)
        if "brier" in metric_set
        else pd.DataFrame(columns=ibs_cols)
    )

    if calibration_at is None:
        calib_df = pd.DataFrame(columns=_CALIB_COLS)
    else:
        col_idx = _calibration_columns(eval_times, calibration_at)
        # A column and its observed outcomes must refer to the same time.
        calib_at = eval_times[col_idx]
        calib_preds = {name: pred_arrs[m][:, col_idx] for m, name in enumerate(model_names)}
        calib_df = calibration_cr(
            calib_preds,
            test_time,
            test_event,
            calib_at,
            cause=cause,
            n_bins=calibration_n_bins,
            confidence_level=confidence_level,
            ci_method=calibration_ci_method,
        )

    return ScoreResult(auc=auc_df, brier=brier_df, iauc=iauc_df, ibs=ibs_df, calibration=calib_df)
