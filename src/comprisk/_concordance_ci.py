"""Closed-form influence-function confidence intervals for the cause-specific
IPCW concordance of Wolbers et al. (2014), *Biostatistics* 15(3):526-539.

The point estimate is :func:`comprisk.metrics.concordance_index_uno_cr` (eq. 3.4;
matches ``pec::cindex``). Its influence function has a pair term (the
U-statistic part with the censoring weights held fixed) and a censoring term
that propagates the Kaplan-Meier estimate of the censoring distribution
through every weight. Only ``event == 0`` is censoring; competing events are
observed events. For a held-out evaluation the predicted risks are held fixed,
so ``Var(C-hat) = sum_k phi_k^2 / n^2``. For two models on the same subjects
the paired covariance is analytic via ``phi^A_k - phi^B_k``.

Checked against the numerical derivative of a pair-by-pair evaluation of the
estimator, the nonparametric bootstrap, and simulated coverage
(``tests/test_concordance_ci.py``).
In the right tail, where few subjects remain uncensored, the weights grow
large; truncating the cases at ``tau`` keeps the variance stable.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from comprisk.metrics import _wolbers_influence

_LEGACY_WEIGHT_KWARGS = frozenset({"ess_frac", "ess_min", "eps", "eps_keep"})


def _legacy_args(gmin, weight_kwargs):
    unknown = set(weight_kwargs) - _LEGACY_WEIGHT_KWARGS
    if unknown:
        raise TypeError(f"unexpected keyword argument(s): {', '.join(sorted(unknown))}")
    if gmin != "auto" or weight_kwargs:
        warnings.warn(
            "gmin and weight keyword arguments no longer apply: the estimator is "
            "Wolbers et al. (2014) with Kaplan-Meier censoring weights. Use tau to "
            "truncate the right tail. These arguments will be removed in 0.12.0.",
            FutureWarning,
            stacklevel=3,
        )


@dataclass(frozen=True)
class ConcordanceCI:
    """Result of :func:`concordance_index_ci`."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n: int


@dataclass(frozen=True)
class DeltaConcordanceCI:
    """Result of :func:`concordance_index_delta_ci` (model A minus model B)."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    pvalue: float
    confidence_level: float
    n: int


def concordance_index_ci(
    event,
    time,
    estimate,
    *,
    cause: int = 1,
    confidence_level: float = 0.95,
    gmin: float | str = "auto",
    tau: float | None = None,
    transform: str = "logit",
    **weight_kwargs,
) -> ConcordanceCI:
    """Cause-specific IPCW concordance (Wolbers et al. 2014) with a closed-form
    influence-function confidence interval (no bootstrap).

    The estimate equals :func:`concordance_index_uno_cr`. The standard error
    comes from the influence function, including the uncertainty from
    estimating the censoring distribution, at ``O(n log n)`` cost. Rows with a
    NaN estimate are dropped.

    Parameters
    ----------
    event, time, estimate : array-like
        Event code (0 = censored, ``cause`` = event of interest, other positive
        = competing), observed time, predicted risk score for ``cause``.
    cause : int, default 1
        Cause of interest.
    confidence_level : float, default 0.95
        Two-sided confidence level.
    gmin : deprecated
        No longer used; passing anything other than ``"auto"`` warns.
    tau : float, optional
        Truncation time for the cases (``time <= tau``); comparators are not
        restricted. Recommended under heavy censoring: in the sparse right
        tail the censoring weights grow and the standard error comes out too
        small. In a simulation with 70% censoring and 400 subjects, the
        standard error without ``tau`` was about 20% low and 95% intervals
        covered about 87-90%; with ``tau`` set where many subjects were still
        uncensored, coverage was 94-95%.
    transform : {"logit", "none"}, default "logit"
        ``"logit"`` builds the interval on the log-odds scale (better small-sample
        coverage for a bounded statistic) and back-transforms; ``"none"`` is a
        symmetric Wald interval.

    Returns
    -------
    ConcordanceCI

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import concordance_index_ci
    >>> score = rng.normal(size=200)  # predicted cause-1 risk
    >>> res = concordance_index_ci(event, time, score, cause=1)
    >>> bool(res.ci_low <= res.estimate <= res.ci_high)
    True
    """
    if transform not in ("logit", "none"):
        raise ValueError(f"transform must be 'logit' or 'none', got {transform!r}")
    _legacy_args(gmin, weight_kwargs)
    C, phi = _wolbers_influence(time, event, estimate, cause, tau=tau)
    n = phi.size
    if not np.isfinite(C):
        return ConcordanceCI(C, float("nan"), float("nan"), float("nan"), confidence_level, n)
    se = float(np.sqrt((phi**2).sum()) / n)
    z = float(norm.ppf(0.5 + confidence_level / 2.0))
    if transform == "logit" and 0.0 < C < 1.0:
        # interval on the log-odds scale, back-transformed (better small-n coverage)
        lodds = np.log(C / (1.0 - C))
        se_l = se / (C * (1.0 - C))
        lo = float(1.0 / (1.0 + np.exp(-(lodds - z * se_l))))
        hi = float(1.0 / (1.0 + np.exp(-(lodds + z * se_l))))
    else:  # "none", or "logit" at the C in {0,1} boundary -> symmetric Wald
        lo = float(C - z * se)
        hi = float(C + z * se)
    return ConcordanceCI(float(C), se, lo, hi, confidence_level, n)


def concordance_index_delta_ci(
    event,
    time,
    estimate_a,
    estimate_b,
    *,
    cause: int = 1,
    confidence_level: float = 0.95,
    gmin: float | str = "auto",
    tau: float | None = None,
    **weight_kwargs,
) -> DeltaConcordanceCI:
    """Paired difference in IPCW concordance, ``C(A) - C(B)``, with a closed-form
    influence-function CI and a two-sided Wald p-value.

    Both models are scored on the same subjects (rows where both estimates are
    finite) and the same censoring weights, so the paired covariance is captured
    analytically by ``phi_A - phi_B`` -- no shared bootstrap resampling needed.

    Parameters
    ----------
    event, time : array-like
        Event code (0 = censored) and observed time.
    estimate_a, estimate_b : array-like
        Predicted risk scores for ``cause`` from models A and B.
    cause, confidence_level, gmin, tau
        As in :func:`concordance_index_ci`.

    Returns
    -------
    DeltaConcordanceCI

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import concordance_index_delta_ci
    >>> a, b = rng.normal(size=200), rng.normal(size=200)  # two models' risk scores
    >>> res = concordance_index_delta_ci(event, time, a, b, cause=1)
    >>> bool(0.0 <= res.pvalue <= 1.0)
    True
    """
    _legacy_args(gmin, weight_kwargs)
    a = np.asarray(estimate_a, dtype=float)
    b = np.asarray(estimate_b, dtype=float)
    both = ~np.isnan(a) & ~np.isnan(b)  # the same subjects for both models
    t = np.asarray(time, dtype=float)[both]
    ev = np.asarray(event)[both]
    Ca, phi_a = _wolbers_influence(t, ev, a[both], cause, tau=tau)
    Cb, phi_b = _wolbers_influence(t, ev, b[both], cause, tau=tau)
    n = phi_a.size
    delta = float(Ca - Cb)
    if not np.isfinite(delta):
        return DeltaConcordanceCI(
            delta, float("nan"), float("nan"), float("nan"), float("nan"), confidence_level, n
        )
    se = float(np.sqrt(((phi_a - phi_b) ** 2).sum()) / n)
    z = float(norm.ppf(0.5 + confidence_level / 2.0))
    lo = delta - z * se
    hi = delta + z * se
    pvalue = float(2.0 * norm.sf(abs(delta) / se)) if se > 0 else (1.0 if delta == 0 else 0.0)
    return DeltaConcordanceCI(delta, se, lo, hi, pvalue, confidence_level, n)
