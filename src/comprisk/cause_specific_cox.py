"""Cause-specific Cox proportional-hazards regression for competing risks.

Fits a Cox PH model under the cause-specific framing: subjects who
experience a competing event are treated as censored at their event time.
Targets parity with ``survival::coxph(..., method="breslow")`` on
``Surv(time, event == cause)``.

References
----------
Cox, D.R. (1972). "Regression models and life-tables." *Journal of the
Royal Statistical Society B* 34(2):187-220.

Prentice, R.L., Kalbfleisch, J.D., Peterson, A.V., Flournoy, N., Farewell,
V.T., Breslow, N.E. (1978). "The analysis of failure times in the presence
of competing risks." *Biometrics* 34(4):541-554.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator

from comprisk._risk_sets import RiskSetContext, _fit_design
from comprisk._sklearn_compat import (
    ConcordanceScoreMixin,
    _linear_risk_score,
    _no_estimate,
    resolve_time_event,
)
from comprisk._validation import (
    check_finite_X,
    recode_censoring,
    record_feature_names,
    validate_predict_X,
)
from comprisk.fine_gray import (
    _build_event_time_grid,
    _check_rank,
    _diagnose_fit,
    _in_unit_of_x,
    _inverse_information,
    _negative_log_pl,
    _newton_raphson_fg,
    _rechecked_information,
    _separation_check,
    _stop_short,
    _unresolved_curvature,
)

__all__ = ["CauseSpecificCox"]


def _unit_context(time: np.ndarray, event: np.ndarray, X: np.ndarray | None) -> RiskSetContext:
    """The risk sets that make the Fine-Gray partial likelihood the Breslow Cox
    one: no competing events (``event`` is the 0/1 cause indicator), one
    censoring stratum and unit weights, ``G = 1``, passed explicitly as "no
    censoring weights". ``X`` is the design to centre (``None``: none)."""
    event_times = _build_event_time_grid(time, event, 1)
    n_e = event_times.shape[0]
    return RiskSetContext.build(
        time, event, np.zeros(time.shape[0], dtype=np.int64), 1, event_times,
        np.ones((n_e, 1)), np.ones(time.shape[0]), X=X,
    )  # fmt: skip


def _cox_breslow_pl(
    beta: np.ndarray,
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,  # 0/1 indicator (cause-specific failure)
) -> tuple[float, np.ndarray, np.ndarray]:
    """Negative log Breslow partial likelihood, score, observed info.

    The Fine-Gray partial likelihood with no competing events and unit weights
    (:func:`_unit_context`), so the risk-set sums share its numerics: offset by
    the largest linear predictor among subjects that enter a risk set, and per
    risk set on the log scale when they are too far apart for one offset.
    """
    return _negative_log_pl(beta, X, _unit_context(time, event, None))


class CauseSpecificCox(ConcordanceScoreMixin, BaseEstimator):
    """Cause-specific Cox proportional-hazards regression.

    Fits a Cox PH model with the cause-specific censoring rule: subjects
    experiencing a competing event are censored at that event time. Parity
    target: ``survival::coxph(Surv(time, event == cause) ~ X, method="breslow")``.

    Parameters
    ----------
    cause : int, default 1
        Cause-of-interest event code. All other positive event codes are
        competing events; ``0`` denotes administrative censoring. Both
        non-cause categories receive identical (censored) treatment.
    cencode : int, default 0
        Event code for censoring, as in :class:`FineGrayRegression`. The fit
        does not depend on it; :meth:`score` uses it to tell censoring from
        competing events.
    max_iter : int, default 25
    gtol : float, default 1e-9
        Convergence tolerance on the Newton step still to take, in standard
        errors (see :class:`~comprisk.FineGrayRegression`).
    separation_check : {"basic", "thorough"}, default "basic"
        How ``fit`` looks for separation: a combination of covariates along
        which the partial likelihood keeps increasing, so that some
        coefficients are infinite. ``"basic"`` checks each covariate and the
        fitted linear predictor ``X @ coef_``. ``"thorough"`` also searches for a
        separating combination of the columns, with a linear program over the
        risk sets. It finds
        cases ``"basic"`` misses, for example a categorical covariate whose
        reference level has no target events, but it makes ``fit`` slower
        (a fit with
        100,000 subjects and 30 columns took 3.6 s against 0.6 s in one
        simulation) and has a
        time budget; when the check does not finish, ``fit`` warns so. Use
        ``"thorough"`` when a coefficient or standard error is very large, when
        the fit does not converge, or when a categorical covariate has levels
        with few or no target events.

    Attributes
    ----------
    coef_ : ndarray, shape (n_features,)
    se_ : ndarray, shape (n_features,)
    var_ : ndarray, shape (n_features, n_features)
        The covariance of ``coef_``, stored in float64. With nearly dependent
        columns (close to the rank check's cutoff), the variance of a contrast
        along the near-dependence can lose all its digits, even its sign, in
        the stored matrix. To get it, refit on an equivalent full-rank design
        in which the contrast is one coefficient: for ``b1 + b2``, replace
        columns ``x1, x2`` by ``(x1 + x2) / 2`` and ``(x1 - x2) / 2`` and read
        the first one's standard error.
    n_iter_ : int
    converged_ : bool
        When the partial likelihood keeps increasing along a single covariate
        or along the fitted linear predictor ``X @ coef_`` (separation), or,
        with ``separation_check="thorough"``, along another combination of
        covariates,
        ``fit`` warns, as ``coxph`` does ("beta may be infinite"), and
        ``converged_`` can still be True with ``coef_`` and ``se_`` where the
        iterations stopped. A standard error the information cannot resolve
        (flat along a combination of covariates) warns, gives NaN and
        ``converged_`` False.
        A coefficient beyond float64 in the unit of ``X`` leaves no estimate. ``fit`` warns,
        ``converged_`` is False, and ``se_``, ``var_``, ``predict`` and ``score`` are NaN.
    log_likelihood_ : float
    log_likelihood_null_ : float

    Examples
    --------
    >>> import numpy as np
    >>> from comprisk import CauseSpecificCox, Surv
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> X = rng.normal(size=(n, 3))
    >>> time = rng.exponential(1.0, size=n)
    >>> event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
    >>> y = Surv.from_arrays(event=event, time=time)
    >>> cs = CauseSpecificCox(cause=1).fit(X, y)
    >>> cs.coef_.shape
    (3,)
    """

    def __init__(
        self,
        *,
        cause: int = 1,
        cencode: int = 0,
        max_iter: int = 25,
        gtol: float = 1e-9,
        separation_check: Literal["basic", "thorough"] = "basic",
    ) -> None:
        self.cause = cause
        self.cencode = cencode
        self.max_iter = max_iter
        self.gtol = gtol
        self.separation_check = separation_check

    def __setstate__(self, state: dict) -> None:
        """A model pickled before separation_check existed checks as it did then."""
        state.setdefault("separation_check", "basic")
        super().__setstate__(state)

    def fit(self, X, time=None, event=None, *, y=None) -> CauseSpecificCox:
        """Fit cause-specific Cox PH.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        time : array-like of shape (n_samples,), or structured array
            Observed times. For the scikit-learn form ``fit(X, y)``, pass a
            structured array with ``time`` and ``event`` fields here (see
            :class:`comprisk.Surv`) and leave ``event`` as ``None``.
        event : array-like of shape (n_samples,), optional
            Event codes: ``0`` is censoring, ``1..K`` are the competing causes.
        y : structured array, optional
            The same structured array passed by keyword, ``fit(X, y=...)``.
        """
        _separation_check(self)
        names_from = X
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D; got shape {X.shape}")
        check_finite_X(X)
        time_arr, event_arr = resolve_time_event(time, event, y, self.cencode)
        time_arr = np.asarray(time_arr, dtype=np.float64)
        event_arr = np.asarray(event_arr, dtype=np.int64)
        n = X.shape[0]
        if time_arr.shape[0] != n or event_arr.shape[0] != n:
            raise ValueError("time/event length must match X")

        # Cause-specific indicator.
        event_arr, cause = recode_censoring(event_arr, self.cause, self.cencode)
        is_event = (event_arr == cause).astype(np.int64)
        if not np.any(is_event):
            raise ValueError(f"no cause-{self.cause} events; cannot fit")

        # The Fine-Gray fit with no competing events and unit weights is the
        # Breslow Cox fit, so the same Newton iteration and risk-set numerics
        # apply. Columns far from zero are centred (ctx.centre); nothing
        # reported depends on a shift of a column.
        ctx = _unit_context(time_arr, is_event, X)
        centre = ctx.centre
        X_fit = _fit_design(X, centre, ctx.members)
        _check_rank(self, X_fit, ctx.members)
        beta, _, info, nll, n_iter, converged, shift = _newton_raphson_fg(
            X_fit, ctx, max_iter=self.max_iter, gtol=self.gtol
        )

        if _no_estimate(beta):
            var_info, basis, score_w = info, None, None
        else:
            var_info, basis, _, score_w = _rechecked_information(beta, X_fit, ctx, info, shift)
        inv_info = _inverse_information(var_info)
        singular = not _no_estimate(beta) and _unresolved_curvature(
            var_info, inv_info, basis is not None
        )
        short = None if singular else _stop_short(converged, score_w, inv_info, self.gtol)
        if _no_estimate(beta) or singular:
            inv_info = np.full_like(inv_info, np.nan)
        elif basis is not None:
            inv_info = basis @ inv_info @ basis.T
            inv_info = (inv_info + inv_info.T) / 2
        se, inv_info = _in_unit_of_x(inv_info, shift)

        # The null likelihood does not depend on X; zeros keep its unused
        # score and information finite in any unit of X.
        nll0, _, _ = _negative_log_pl(np.zeros_like(beta), np.zeros_like(X_fit), ctx)
        converged = _diagnose_fit(
            self, X_fit, beta, ctx, nll, converged, singular=singular, short=short
        )
        self.coef_ = beta
        self.var_ = inv_info
        self.se_ = se
        self.n_iter_ = int(n_iter)
        self.converged_ = bool(converged)
        self.log_likelihood_ = -float(nll)
        self.log_likelihood_null_ = -float(nll0)
        self.n_features_in_ = X.shape[1]
        record_feature_names(self, names_from)
        return self

    def predict(self, X) -> np.ndarray:
        """Linear predictor ``X @ coef_``, a relative risk score.

        This estimator gives the cause-specific hazard ratio only, not an
        absolute risk. For cumulative incidence use :class:`FineGrayRegression`
        or :class:`CompetingRiskForest`.

        The score is ``X @ coef_`` as given, not centred: for a column far
        from zero relative to its spread (say values near 1e14), it keeps
        only about ``eps * |x| * |coef|`` of absolute resolution, so nearby
        rows can come out tied. :meth:`score` ranks rows by their exact
        linear predictors and is not affected.
        """
        X = validate_predict_X(self, X)
        return _linear_risk_score(X, self.coef_)
