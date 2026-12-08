"""Penalized Fine-Gray subdistribution-hazard regression for competing risks.

Variable selection (LASSO / ridge / elastic-net / SCAD / MCP) for the
proportional subdistribution-hazards model of Fine & Gray (1999), fit by
cyclic coordinate descent on the IPCW-weighted partial (pseudo-)likelihood.

The optimization target is

    minimize   -(1/n) * pl(beta)  +  sum_j p_lambda(|beta_j|)

where ``pl`` is the IPCW-weighted Breslow partial log-likelihood (the
Geskus (2011) expanded-dataset weighted Cox reformulation, evaluated
without materializing the expansion -- see :mod:`comprisk.fine_gray`) and
``p_lambda`` is one of the separable penalties

* LASSO / elastic-net : ``lambda * (alpha |t| + (1 - alpha) t^2 / 2)``
* ridge               : ``lambda * t^2 / 2``  (elastic-net with alpha = 0)
* MCP (Zhang 2010)    : ``lambda |t| - t^2 / (2 gamma)`` for ``|t| <= gamma lambda``
* SCAD (Fan & Li 2001): the smoothly-clipped quadratic of Fan & Li

with an optional ridge admixture (``alpha`` blend) for MCP/SCAD.

Each coordinate is updated by the soft-/firm-thresholding rule applied to
a one-term Taylor expansion of the partial likelihood (Simon et al. 2011's
quadratic approximation with the diagonal of the partial-likelihood
information w.r.t. the linear predictor), warm-started along a
data-driven ``lambda`` path from ``lambda_max`` (the smallest value that
zeroes every penalized coefficient) down to ``lambda_min_ratio * lambda_max``.

References
----------
Fine, J.P., Gray, R.J. (1999). "A proportional hazards model for the
subdistribution of a competing risk." *JASA* 94(446):496-509.

Geskus, R.B. (2011). "Cause-specific cumulative incidence estimation and
the Fine and Gray model under both left truncation and right censoring."
*Biometrics* 67(1):39-49.

Fu, Z., Parikh, C.R., Zhou, B. (2017). "Penalized variable selection in
competing risks regression." *Lifetime Data Analysis* 23:353-376.

Kawaguchi, E.S., Shen, J.I., Suchard, M.A., Li, G. (2021). "Scalable
algorithms for large competing risks data." *JCGS* 30(3):685-693.

Simon, N., Friedman, J., Hastie, T., Tibshirani, R. (2011).
"Regularization paths for Cox's proportional hazards model via coordinate
descent." *Journal of Statistical Software* 39(5):1-13.

Breheny, P., Huang, J. (2011). "Coordinate descent algorithms for
nonconvex penalized regression, with applications to biological feature
selection." *Annals of Applied Statistics* 5(1):232-253.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from comprisk._sklearn_compat import ConcordanceScoreMixin, resolve_time_event
from comprisk._validation import (
    recode_censoring,
    record_feature_names,
    validate_predict_X,
    warn_if_not_converged,
)
from comprisk.fine_gray import (
    _baseline_subdist_hazard,
    _build_event_time_grid,
    _km_censoring_left_limit,
    _negative_log_pl,
)

__all__ = ["PenalizedFineGrayRegression"]

_VALID_PENALTIES = ("lasso", "ridge", "elasticnet", "mcp", "scad")
# Drop-near-constant covariate columns at this standardized-scale floor
# (matches the convention used by penalized-regression toolkits).
_SCALE_FLOOR = 1e-6
# Coordinate updates landing this close to zero on the standardized scale
# are snapped to exactly zero -- a soft-threshold step at |z| just above
# the L1 boundary returns a value of size O(machine eps), which would
# otherwise spuriously inflate the active set and blow up the |beta|^-1
# penalty-curvature term in the sandwich SE.
_NUMERICAL_ZERO = 1e-10


# ---------------------------------------------------------------------------
# Proximal / threshold operators
#
# Each returns the minimizer over ``b`` of
#     (v / 2) (b - z / v)^2  +  (l2 / 2) b^2  +  p_l1(|b|)
# where ``v`` is the working curvature, ``l1 = lambda * alpha`` the L1 weight
# and ``l2 = lambda * (1 - alpha)`` the ridge weight (elastic-net admixture).
# Completing the square in the quadratic part gives effective curvature
# ``v_eff = v + l2``; the MCP and SCAD prox formulas below are Breheny &
# Huang (2011) Eq. (3.7) -- the general working-curvature firm-thresholding
# rule -- with ``v_j`` taken as ``v_eff``. Eq. (3.7) generalises Eq. (2.6)
# (the orthonormal / standardized-design case ``v = 1`` that the prior
# crforest implementation tacitly assumed); Eq. (2.6) is wrong when ``v != 1``,
# which is the typical regime for the Fine-Gray IRLS-style CD here.
# ---------------------------------------------------------------------------


def _soft_threshold(z: float, t: float) -> float:
    """``sign(z) * max(|z| - t, 0)``."""
    if z > t:
        return z - t
    if z < -t:
        return z + t
    return 0.0


def _prox_lasso(z: float, l1: float, l2: float, v: float) -> float:
    if abs(z) <= l1:
        return 0.0
    return _soft_threshold(z, l1) / (v + l2)


def _prox_mcp(z: float, l1: float, l2: float, gamma: float, v: float) -> float:
    # Breheny & Huang 2011 Eq. (3.7), MCP arm, with effective curvature
    # v_eff = v + l2 from the elastic-net ridge admixture.
    v_eff = v + l2
    if abs(z) <= l1:
        return 0.0
    if abs(z) <= gamma * l1 * v_eff:
        return _soft_threshold(z, l1) / (v_eff - 1.0 / gamma)
    return z / v_eff


def _prox_scad(z: float, l1: float, l2: float, gamma: float, v: float) -> float:
    # Breheny & Huang 2011 Eq. (3.7), SCAD arm.
    v_eff = v + l2
    if abs(z) <= l1:
        return 0.0
    if abs(z) <= l1 * (v_eff + 1.0):
        return _soft_threshold(z, l1) / v_eff
    if abs(z) <= gamma * l1 * v_eff:
        return _soft_threshold(z, gamma * l1 / (gamma - 1.0)) / (v_eff - 1.0 / (gamma - 1.0))
    return z / v_eff


class _Penalty(NamedTuple):
    """One penalty specification shared by the solver and the standard errors.

    The penalty at ``lambda`` is ``p_{lambda*alpha}(|t|) + lambda * (1 - alpha) * t^2 / 2``
    with ``p`` the L1 (``kind="lasso"``), MCP or SCAD penalty. Ridge is
    ``kind="lasso", alpha=0``; elastic-net is ``kind="lasso", 0 < alpha < 1``.
    """

    kind: str
    alpha: float
    gamma: float

    def selected(self, beta: np.ndarray, lam: float) -> np.ndarray:
        """Coefficients the penalty treats as estimated, for the sandwich.

        Only an active L1-type part (``lam * alpha > 0``) sets coefficients to
        exactly zero by selection. With none (ridge, or ``lam = 0``) a zero
        estimate is still an estimate.
        """
        return (beta != 0.0) | (lam * self.alpha == 0.0)

    def curvature(self, abs_beta: np.ndarray, lam: float) -> np.ndarray:
        """``p'_lambda(|beta_j|) / |beta_j|``, the diagonal of the sandwich correction.

        Fan & Li (2001), the approximation in eq. 3.7 and Sigma_lambda after
        eq. 3.9; Fu et al. (2017). The sparse part, with
        weight ``l1 = lam * alpha``, contributes only for nonzero
        coefficients. The ridge part ``l2 = lam * (1 - alpha)`` has derivative
        ``l2 * |beta_j|`` and contributes ``l2`` to every coefficient.
        """
        l1 = lam * self.alpha
        l2 = lam * (1.0 - self.alpha)
        out = np.full(abs_beta.shape, l2, dtype=np.float64)
        nz = abs_beta > 0.0
        b = abs_beta[nz]
        if self.kind == "lasso":
            d = np.full(b.shape, l1)
        elif self.kind == "mcp":
            d = np.maximum(l1 - b / self.gamma, 0.0)
        else:  # scad
            d = np.where(b <= l1, l1, np.maximum(self.gamma * l1 - b, 0.0) / (self.gamma - 1.0))
        out[nz] += d / b
        return out


# ---------------------------------------------------------------------------
# IPCW-weighted partial-likelihood working quantities
# ---------------------------------------------------------------------------


def _psh_working(
    eta: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    cg_index: np.ndarray,
    ncg: int,
    cause: int,
    event_times: np.ndarray,
    g_at_event_times: np.ndarray,  # (n_e, ncg)
    g_at_subject_times: np.ndarray,  # (n,)
):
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
    Geskus expansion.
    """
    n = time.shape[0]
    n_e = event_times.shape[0]
    eta_max = float(np.max(eta)) if n else 0.0
    r = np.exp(eta - eta_max)

    # ---- S0(t_e): standard at-risk part ({i : time_i >= t_e}) ----
    order = np.argsort(time, kind="stable")
    t_sorted = time[order]
    r_rev = np.cumsum(r[order][::-1])[::-1]
    r_rev_p = np.append(r_rev, 0.0)
    idx_e = np.searchsorted(t_sorted, event_times, side="left")
    s0 = r_rev_p[idx_e].astype(np.float64)

    # ---- S0(t_e): competing-event part, per censoring stratum ----
    is_competing = (event != cause) & (event != 0)
    for k in range(ncg):
        m = is_competing & (cg_index == k)
        if not np.any(m):
            continue
        tj = time[m]
        gj = g_at_subject_times[m]
        gj_safe = np.where(gj > 0.0, gj, np.nan)
        oj = np.argsort(tj, kind="stable")
        cum_c = np.cumsum((r[m] / gj_safe)[oj])
        ie = np.searchsorted(tj[oj], event_times, side="left") - 1
        valid = ie >= 0
        if np.any(valid):
            s0[valid] += g_at_event_times[valid, k] * cum_c[ie[valid]]

    if not np.all(np.isfinite(s0)) or np.any(s0 <= 0.0):
        return None

    # ---- cause-of-interest event counts d_e and log S0 (natural scale) ----
    is_cause = event == cause
    eidx_cause = np.searchsorted(event_times, time[is_cause])
    d_e = np.bincount(eidx_cause, minlength=n_e).astype(np.float64)
    log_s0 = np.log(s0) + eta_max
    loglik = float(np.sum(eta[is_cause])) - float(np.sum(d_e * log_s0))

    # ---- per-subject cumulative drag over the event grid ----
    w1 = d_e / s0  # sum_e d_e / S0_e  building block
    w2 = d_e / (s0 * s0)
    cum_a = np.append(0.0, np.cumsum(w1))
    cum_a2 = np.append(0.0, np.cumsum(w2))
    n_le = np.searchsorted(event_times, time, side="right")  # # event times <= time_j
    a_j = cum_a[n_le]
    a2_j = cum_a2[n_le]

    st = np.where(is_cause, 1.0, 0.0)
    st -= r * a_j  # standard at-risk membership (all subjects)
    w = r * a_j - (r * r) * a2_j

    for k in range(ncg):
        m = is_competing & (cg_index == k)
        if not np.any(m):
            continue
        ge = g_at_event_times[:, k]
        gw1 = ge * w1
        gw2 = (ge * ge) * w2
        suf1 = np.append(np.cumsum(gw1[::-1])[::-1], 0.0)
        suf2 = np.append(np.cumsum(gw2[::-1])[::-1], 0.0)
        fe = n_le[m]  # first event index with t_e > time_j
        gj = g_at_subject_times[m]
        gj_safe = np.where(gj > 0.0, gj, np.nan)
        cfac = r[m] / gj_safe
        st[m] -= cfac * suf1[fe]
        w[m] += cfac * suf1[fe] - (cfac * cfac) * suf2[fe]

    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    if not np.all(np.isfinite(st)):
        return None
    return st, w, loglik, log_s0


def _converged(beta: np.ndarray, beta_old: np.ndarray, tol: float) -> bool:
    """Relative-change convergence over the last coordinate sweep.

    Converged unless ``|beta_j - beta_old_j| / |beta_old_j| > tol`` for
    some ``j`` (a coefficient leaving or entering the active set forces
    another sweep; a ``0 -> 0`` coordinate is treated as converged).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(beta - beta_old) / np.abs(beta_old)
    rel = np.where(np.isnan(rel), 0.0, rel)
    return bool(np.all(rel <= tol))


def _fit_path(
    x_std: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    cg_index: np.ndarray,
    ncg: int,
    cause: int,
    event_times: np.ndarray,
    g_at_event_times: np.ndarray,
    g_at_subject_times: np.ndarray,
    lambdas: np.ndarray,
    penalty: _Penalty,
    max_iter: int,
    tol: float,
):
    """Warm-started cyclic coordinate descent over the ``lambda`` path.

    ``x_std`` is the standardized design; coefficients returned are on the
    standardized scale.
    """
    n, p = x_std.shape
    n_lambda = lambdas.shape[0]
    coef_path = np.zeros((p, n_lambda))
    n_iter = np.zeros(n_lambda, dtype=int)
    deviance = np.full(n_lambda, np.nan)
    converged_flags = np.zeros(n_lambda, dtype=bool)

    def work(eta_):
        return _psh_working(
            eta_,
            time,
            event,
            cg_index,
            ncg,
            cause,
            event_times,
            g_at_event_times,
            g_at_subject_times,
        )

    # ``res`` always holds the working quantities at the current ``eta``:
    # carried forward across coordinate sweeps (the post-sweep state of one
    # iteration is the pre-sweep state of the next) and across lambdas
    # (``eta`` is warm-started). One ``_psh_working`` call per sweep, not two.
    res = work(np.zeros(n))
    if res is None:
        raise RuntimeError("weighted Fine-Gray risk set is degenerate at beta = 0")
    null_dev = -2.0 * res[2]

    alpha, gamma = penalty.alpha, penalty.gamma
    if penalty.kind == "mcp":
        prox = lambda z, l1, l2, v: _prox_mcp(z, l1, l2, gamma, v)  # noqa: E731
    elif penalty.kind == "scad":
        prox = lambda z, l1, l2, v: _prox_scad(z, l1, l2, gamma, v)  # noqa: E731
    else:
        prox = _prox_lasso

    beta = np.zeros(p)  # warm-started across lambdas
    eta = np.zeros(n)
    for li in range(n_lambda):
        lam = float(lambdas[li])
        l1 = lam * alpha
        l2 = lam * (1.0 - alpha)
        cur_dev = -2.0 * res[2]
        for _ in range(max_iter):
            if cur_dev - null_dev > 0.99 * null_dev:
                break
            n_iter[li] += 1
            st, w = res[0], res[1]
            with np.errstate(divide="ignore", invalid="ignore"):
                resid = np.where(w > 0.0, st / w, 0.0)  # working residual z - eta
            beta_old = beta.copy()
            for j in range(p):
                xj = x_std[:, j]
                wx = w * xj
                xwx = float(np.dot(wx, xj))
                if xwx <= 0.0:
                    if beta[j] != 0.0:
                        shift = -beta[j]
                        beta[j] = 0.0
                        eta += shift * xj
                        resid -= shift * xj
                    continue
                v = xwx / n
                u = float(np.dot(wx, resid)) / n + v * beta[j]
                bj_new = prox(u, l1, l2, v)
                if abs(bj_new) < _NUMERICAL_ZERO:
                    bj_new = 0.0
                shift = bj_new - beta[j]
                if shift != 0.0:
                    beta[j] = bj_new
                    eta += shift * xj
                    resid -= shift * xj
            res = work(eta)
            if res is None:
                break
            cur_dev = -2.0 * res[2]
            if _converged(beta, beta_old, tol):
                converged_flags[li] = True
                break
        coef_path[:, li] = beta
        deviance[li] = cur_dev
        if res is None:
            break
    return coef_path, n_iter, deviance, null_dev, converged_flags


def _standardize(
    x: np.ndarray, scale_columns: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Center columns and, with ``scale_columns``, scale them to unit
    (population) variance.

    Centring never changes the partial likelihood, but the diagonal curvature
    of the coordinate descent is accurate only for centred columns (uncentred
    ones converge slowly or not at all), so it is always done.

    Returns ``(x_std, center, scale, keep)`` where ``keep`` masks columns
    with non-negligible variance; near-constant columns are dropped from
    ``x_std`` (their fitted coefficient is forced to zero). Without scaling,
    ``scale`` is 1 and every column is kept.
    """
    center = x.mean(axis=0)
    if not scale_columns:
        p = x.shape[1]
        return x - center, center, np.ones(p), np.ones(p, dtype=bool)
    scale = x.std(axis=0, ddof=0)
    keep = scale > _SCALE_FLOOR
    safe_scale = np.where(keep, scale, 1.0)
    x_std = (x - center) / safe_scale
    return x_std[:, keep], center, scale, keep


def _lambda_grid(
    x_std: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    cg_index: np.ndarray,
    ncg: int,
    cause: int,
    event_times: np.ndarray,
    g_at_event_times: np.ndarray,
    g_at_subject_times: np.ndarray,
    alpha: float,
    n_lambda: int,
    lambda_min_ratio: float,
) -> np.ndarray:
    """Descending ``lambda`` path: ``lambda_max`` down to ``ratio * lambda_max``.

    ``lambda_max`` is the smallest ``lambda`` zeroing every penalized
    coefficient -- the KKT bound ``max_j |grad_j pl(0)| / (n * alpha)`` --
    using a floor on ``alpha`` so a usable path is produced for ridge.
    """
    n = x_std.shape[0]
    res0 = _psh_working(
        np.zeros(n),
        time,
        event,
        cg_index,
        ncg,
        cause,
        event_times,
        g_at_event_times,
        g_at_subject_times,
    )
    st0 = res0[0]
    grad0 = x_std.T @ st0
    lambda_max = float(np.max(np.abs(grad0))) / (n * max(alpha, 1e-3))
    if not np.isfinite(lambda_max) or lambda_max <= 0.0:
        lambda_max = 1.0
    log_grid = np.linspace(np.log(lambda_max), np.log(lambda_max * lambda_min_ratio), n_lambda)
    return np.exp(log_grid)


def _sandwich_se_path(
    n: int,
    coef_path_std: np.ndarray,
    lambdas: np.ndarray,
    scale_keep: np.ndarray,
    penalty: _Penalty,
    information,
) -> np.ndarray:
    """Per-lambda sandwich SE on the standardized scale, then unscaled.

    ``se_j(lambda) = sqrt(diag( M I M )) / scale_j`` with
    ``M = pinv(I + n P)``, ``I`` the observed information of the weighted
    Fine-Gray partial likelihood at the fitted coefficients (the full matrix,
    as ``FineGrayRegression`` uses; ``information(b, cols)`` returns it for
    the columns ``cols``), and ``P``
    the diagonal penalty correction ``p'_lambda(|beta_j|) / |beta_j|`` from
    :meth:`_Penalty.curvature`. This is the sandwich of Fan & Li (2001, eq. 3.10)
    in its model-based form: the observed information stands in for the
    covariance of the score. Both are restricted to the selected (nonzero)
    coefficients when the penalty has an active L1-type part.
    Coefficients it sets to zero get NaN. Ridge selects nothing, so every
    coefficient keeps its standard error. As ``lambda -> 0`` this is the
    unpenalized model-based SE (``FineGrayRegression`` with its default
    ``robust_se=False``), and it does not depend on where the covariates
    are centred. crrp uses the diagonal working curvature of the coordinate
    descent in place of ``I``, which is neither.
    """
    se_kept = np.full(coef_path_std.shape, np.nan)  # not selected: no standard error
    for li in range(lambdas.shape[0]):
        b = coef_path_std[:, li]
        lam = float(lambdas[li])
        active = penalty.selected(b, lam)
        if not active.any():
            continue
        # A zero coefficient leaves the linear predictor unchanged, so the
        # information on the active columns alone is the active block exactly.
        info = information(b[active], active)
        pdiag = penalty.curvature(np.abs(b[active]), lam)
        m = np.linalg.pinv(info + n * np.diag(pdiag))
        var = m @ info @ m
        se_kept[active, li] = np.sqrt(np.maximum(np.diag(var), 0.0))
    se_kept = se_kept / scale_keep[:, None]
    return se_kept


# ---------------------------------------------------------------------------
# Fit artifacts container
# ---------------------------------------------------------------------------


@dataclass
class _PFGState:
    """Non-public artifacts needed by ``predict_cumulative_incidence``."""

    baseline_times: np.ndarray
    baseline_cum_hazard: np.ndarray


class PenalizedFineGrayRegression(ConcordanceScoreMixin, BaseEstimator):
    """Penalized Fine-Gray subdistribution-hazard regression.

    Fits the proportional subdistribution-hazards model with a sparsity- or
    shrinkage-inducing penalty by cyclic coordinate descent on the
    IPCW-weighted partial likelihood, warm-started along a ``lambda`` path.
    Mirrors the algorithm of Fu et al. (2017) / Kawaguchi et al. (2021).

    Parameters
    ----------
    penalty : {"lasso", "ridge", "elasticnet", "mcp", "scad"}, default "lasso"
        Penalty family. ``"ridge"`` forces ``l1_ratio = 0``;
        ``"elasticnet"`` blends L1 and L2 by ``l1_ratio``; ``"mcp"`` /
        ``"scad"`` are the nonconvex penalties of Zhang (2010) / Fan & Li
        (2001), optionally admixed with a ridge term by ``l1_ratio``.
    l1_ratio : float, default 1.0
        Elastic-net mixing ``alpha``: penalty is ``lambda (alpha * <penalty>
        + (1 - alpha) * t^2 / 2)``. Ignored when ``penalty == "ridge"``
        (treated as ``0``). Must be in ``(0, 1]`` otherwise.
    gamma : float or None, default None
        Concavity parameter for MCP (> 1; default 2.7) and SCAD (> 2;
        default 3.7). Ignored for the convex penalties.
    n_lambda : int, default 100
        Number of ``lambda`` values on the auto-generated path.
    lambda_min_ratio : float, default 0.001
        Smallest ``lambda`` as a fraction of ``lambda_max``.
    lambdas : array-like or None, default None
        Explicit ``lambda`` grid; overrides ``n_lambda`` /
        ``lambda_min_ratio``. Sorted to descending order internally.
    standardize : bool, default True
        Scale covariates to unit variance before fitting; the penalty then
        acts on the standardized coefficients (coefficients are reported on
        the original scale). Covariates are always centred, which does not
        change the model.
    cause : int, default 1
        Cause-of-interest event code.
    cencode : int, default 0
        Censoring event code.
    cv : int or None, default None
        If a positive integer ``K``, run ``K``-fold cross-validation on the
        weighted cross-validated partial-likelihood deviance and select
        ``lambda``; otherwise ``lambda`` is chosen by BIC over the path.
    cv_random_state : int or None, default None
        Seed for the cross-validation fold split.
    n_jobs : int or None, default None
        Parallelism for the cross-validation folds (``joblib``);
        ``None`` -> serial, ``-1`` -> all cores. The selected ``lambda``
        is unaffected by scheduling. Unused when ``cv`` is ``None``.
    max_iter : int, default 1000
        Maximum coordinate-descent sweeps per ``lambda``.
    tol : float, default 1e-4
        Relative-change convergence tolerance.

    Attributes
    ----------
    coef_ : ndarray, shape (n_features,)
        Coefficients at the selected ``lambda``.
    se_ : ndarray, shape (n_features,)
        Model-based sandwich standard errors at the selected ``lambda`` (Fan &
        Li 2001, eq. 3.10, with the observed partial-likelihood information
        in place of the score covariance), for the selected
        (nonzero) coefficients; NaN for coefficients an L1-type penalty sets
        to zero (ridge keeps every coefficient). As
        ``lambda -> 0`` they equal ``FineGrayRegression``'s model-based
        standard errors (``robust_se=False``, its default).
    lambda_ : float
        Selected penalty value.
    lambda_index_ : int
        Index of the selected ``lambda`` in ``lambdas_``.
    coef_path_ : ndarray, shape (n_features, n_lambda)
        Coefficients along the full path (original scale).
    se_path_ : ndarray, shape (n_features, n_lambda)
        Sandwich SEs along the path.
    lambdas_ : ndarray, shape (n_lambda,)
        The ``lambda`` grid (descending).
    deviance_path_ : ndarray, shape (n_lambda,)
        ``-2 * partial-loglik`` along the path.
    null_deviance_ : float
        Deviance at ``beta = 0``.
    bic_path_ : ndarray, shape (n_lambda,)
        ``deviance + df * log(n)`` along the path (``df`` = #nonzero).
    n_iter_path_ : ndarray of int, shape (n_lambda,)
    converged_path_ : ndarray of bool, shape (n_lambda,)
    lambda_min_ : float or None
        CV-deviance-minimizing ``lambda`` (only when ``cv`` is set).
    lambda_1se_ : float or None
        Largest ``lambda`` within one SE of the CV minimum. ``None`` when only
        one fold is valid, so no standard error exists.
    cv_deviance_ : ndarray or None
        CV deviance per ``lambda``, summed over the valid folds. NaN for a
        ``lambda`` that a valid fold could not score.
    cv_deviance_se_ : ndarray or None
        Standard error of the CV deviance per ``lambda`` (NaN with one valid fold).
    cv_n_valid_folds_ : int or None
        Number of folds with cause-of-interest events in both their training
        and validation parts. Folds without them are skipped. ``fit`` raises
        ``ValueError`` when no fold is valid.

    Examples
    --------
    >>> import numpy as np
    >>> from comprisk import PenalizedFineGrayRegression, Surv
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> X = rng.normal(size=(n, 8))
    >>> eta = 0.7 * X[:, 0] - 0.5 * X[:, 1]
    >>> time = rng.exponential(np.exp(-eta)) + 0.05
    >>> event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
    >>> y = Surv.from_arrays(event=event, time=time)
    >>> fit = PenalizedFineGrayRegression(penalty="lasso", cv=5,
    ...                                   cv_random_state=0).fit(X, y)
    >>> fit.coef_.shape
    (8,)
    """

    def __init__(
        self,
        *,
        penalty: str = "lasso",
        l1_ratio: float = 1.0,
        gamma: float | None = None,
        n_lambda: int = 100,
        lambda_min_ratio: float = 1e-3,
        lambdas=None,
        standardize: bool = True,
        cause: int = 1,
        cencode: int = 0,
        cv: int | None = None,
        cv_random_state: int | None = None,
        n_jobs: int | None = None,
        max_iter: int = 1000,
        tol: float = 1e-4,
    ) -> None:
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.gamma = gamma
        self.n_lambda = n_lambda
        self.lambda_min_ratio = lambda_min_ratio
        self.lambdas = lambdas
        self.standardize = standardize
        self.cause = cause
        self.cencode = cencode
        self.cv = cv
        self.cv_random_state = cv_random_state
        self.n_jobs = n_jobs
        self.max_iter = max_iter
        self.tol = tol

    # -- penalty resolution -------------------------------------------------

    def _resolve_penalty(self) -> _Penalty:
        """Validate the penalty parameters and return them as one :class:`_Penalty`."""
        if self.penalty not in _VALID_PENALTIES:
            raise ValueError(f"penalty must be one of {_VALID_PENALTIES}; got {self.penalty!r}")
        if self.penalty == "ridge":
            alpha = 0.0
        elif self.penalty == "lasso":
            alpha = 1.0
        else:
            alpha = float(self.l1_ratio)
            if not (0.0 < alpha <= 1.0):
                raise ValueError(f"l1_ratio must be in (0, 1]; got {self.l1_ratio}")
        if self.penalty == "mcp":
            prox_kind = "mcp"
            gamma = 2.7 if self.gamma is None else float(self.gamma)
            if gamma <= 1.0:
                raise ValueError(f"gamma must be > 1 for MCP; got {gamma}")
        elif self.penalty == "scad":
            prox_kind = "scad"
            gamma = 3.7 if self.gamma is None else float(self.gamma)
            if gamma <= 2.0:
                raise ValueError(f"gamma must be > 2 for SCAD; got {gamma}")
        else:
            prox_kind = "lasso"
            gamma = float("nan")
        return _Penalty(prox_kind, alpha, gamma)

    # -- input handling -----------------------------------------------------

    def _prepare(self, x, time_arr, event_arr, cengroup):
        """Validate / normalize inputs; build the IPCW machinery once.

        Returns ``(x, time, event_internal, cg_index, cengroups,
        event_times, g_at_event_times, g_at_subject_times, cause_internal)``.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"X must be 2-D; got shape {x.shape}")
        n = x.shape[0]
        time_arr = np.asarray(time_arr, dtype=np.float64)
        event_arr = np.asarray(event_arr, dtype=np.int64)
        if time_arr.shape[0] != n or event_arr.shape[0] != n:
            raise ValueError(f"time/event length must match X.shape[0]={n}")
        if cengroup is None:
            cengroup_arr = np.zeros(n, dtype=np.int64)
        else:
            cengroup_arr = np.asarray(cengroup)  # any labels; strata by np.unique
            if cengroup_arr.shape[0] != n:
                raise ValueError("cengroup length must match X")

        event_internal, cause = recode_censoring(event_arr, self.cause, self.cencode)

        cengroups = np.unique(cengroup_arr)
        cg_index = np.searchsorted(cengroups, cengroup_arr)

        if not np.any(event_internal == cause):
            raise ValueError(
                f"no subjects have event == cause ({self.cause}); "
                f"unique events seen: {sorted(np.unique(event_arr).tolist())}"
            )
        event_times = _build_event_time_grid(time_arr, event_internal, cause)
        if event_times.size == 0:
            raise ValueError("no positive-time cause-of-interest events; cannot fit")

        g_at_event_times = _km_censoring_left_limit(
            time_arr, event_internal, cengroup_arr, event_times
        )
        g_at_subject_times = np.empty(n, dtype=np.float64)
        for ki, cg in enumerate(cengroups):
            mask = cengroup_arr == cg
            if not np.any(mask):
                continue
            g_at_subject_times[mask] = _km_censoring_left_limit(
                time_arr, event_internal, cengroup_arr, time_arr[mask].astype(np.float64)
            )[:, ki]
        return (
            x,
            time_arr,
            event_internal,
            cg_index,
            cengroups,
            event_times,
            g_at_event_times,
            g_at_subject_times,
            cause,
        )

    # -- fit ----------------------------------------------------------------

    def _path(self, X, time_arr, event_arr, cengroup) -> dict:
        """Fit the coefficient path over the lambda grid.

        Shared by :meth:`fit` and the cross-validation folds, which need only
        ``coef_path``. Returns the intermediate arrays :meth:`fit` uses for
        standard errors, BIC and the baseline hazard.
        """
        penalty = self._resolve_penalty()
        (
            x,
            time_arr,
            event_internal,
            cg_index,
            cengroups,
            event_times,
            g_at_event_times,
            g_at_subject_times,
            cause,
        ) = self._prepare(X, time_arr, event_arr, cengroup)
        p = x.shape[1]
        ncg = cengroups.shape[0]

        x_kept, _center, scale, keep = _standardize(x, scale_columns=self.standardize)
        scale_keep = scale[keep]
        # Fortran order makes the per-coordinate column slices in the
        # coordinate-descent sweep contiguous (cache-friendly).
        x_kept = np.asfortranarray(x_kept)

        if self.lambdas is not None:
            lambdas = np.sort(np.asarray(self.lambdas, dtype=np.float64))[::-1].copy()
            if lambdas.size < 1:
                raise ValueError("lambdas must be non-empty")
        else:
            if self.n_lambda < 2:
                raise ValueError("n_lambda must be at least 2")
            lambdas = _lambda_grid(
                x_kept,
                time_arr,
                event_internal,
                cg_index,
                ncg,
                cause,
                event_times,
                g_at_event_times,
                g_at_subject_times,
                penalty.alpha,
                self.n_lambda,
                self.lambda_min_ratio,
            )

        coef_path_std, n_iter_path, deviance_path, null_dev, conv_flags = _fit_path(
            x_kept,
            time_arr,
            event_internal,
            cg_index,
            ncg,
            cause,
            event_times,
            g_at_event_times,
            g_at_subject_times,
            lambdas,
            penalty,
            self.max_iter,
            self.tol,
        )

        # Unstandardize.
        coef_path = np.zeros((p, lambdas.shape[0]))
        coef_path[keep] = coef_path_std / scale_keep[:, None]
        return dict(
            x=x,
            x_kept=x_kept,
            keep=keep,
            scale_keep=scale_keep,
            time_arr=time_arr,
            event_internal=event_internal,
            cg_index=cg_index,
            ncg=ncg,
            event_times=event_times,
            g_at_event_times=g_at_event_times,
            g_at_subject_times=g_at_subject_times,
            cause=cause,
            penalty=penalty,
            lambdas=lambdas,
            coef_path_std=coef_path_std,
            coef_path=coef_path,
            n_iter_path=n_iter_path,
            deviance_path=deviance_path,
            null_dev=null_dev,
            conv_flags=conv_flags,
        )

    def fit(
        self, X, time=None, event=None, *, y=None, cengroup=None
    ) -> PenalizedFineGrayRegression:
        """Fit the penalized Fine-Gray model.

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
        cengroup : array-like of int, shape (n_samples,), optional
            Censoring stratum for each subject. ``None`` -> single stratum.

        Returns
        -------
        self
        """
        if self.cv is not None and not (isinstance(self.cv, (int, np.integer)) and self.cv >= 2):
            raise ValueError("cv must be None or an integer >= 2")
        record_feature_names(self, X)
        time_arr, event_arr = resolve_time_event(time, event, y)
        path = self._path(X, time_arr, event_arr, cengroup)
        x, x_kept, keep, scale_keep = path["x"], path["x_kept"], path["keep"], path["scale_keep"]
        time_arr, event_internal = path["time_arr"], path["event_internal"]
        cg_index, event_times = path["cg_index"], path["event_times"]
        cause = path["cause"]  # internal coding (censoring = 0)
        g_at_event_times = path["g_at_event_times"]
        g_at_subject_times = path["g_at_subject_times"]
        penalty, lambdas = path["penalty"], path["lambdas"]
        coef_path_std, coef_path = path["coef_path_std"], path["coef_path"]
        n_iter_path, deviance_path = path["n_iter_path"], path["deviance_path"]
        null_dev, conv_flags = path["null_dev"], path["conv_flags"]
        n, p = x.shape
        se_path = np.full((p, lambdas.shape[0]), np.nan)

        def information(b, cols):
            return _negative_log_pl(
                b,
                np.ascontiguousarray(x_kept[:, cols]),
                time_arr,
                event_internal,
                cg_index,
                cause,
                event_times,
                g_at_event_times,
                g_at_subject_times,
            )[2]

        se_path[keep] = _sandwich_se_path(
            n, coef_path_std, lambdas, scale_keep, penalty, information
        )

        df = (np.abs(coef_path) > 0.0).sum(axis=0)
        bic_path = deviance_path + df * np.log(n)

        self.coef_path_ = coef_path
        self.se_path_ = se_path
        self.lambdas_ = lambdas
        self.deviance_path_ = deviance_path
        self.null_deviance_ = null_dev
        self.bic_path_ = bic_path
        self.n_iter_path_ = n_iter_path
        self.converged_path_ = conv_flags
        self.n_features_in_ = p

        # lambda selection
        self.lambda_min_ = None
        self.lambda_1se_ = None
        self.cv_deviance_ = None
        self.cv_deviance_se_ = None
        self.cv_n_valid_folds_ = None
        if self.cv is not None:
            cvm, cvse, n_valid = self._cross_validate(X, time_arr, event_arr, cengroup, lambdas)
            self.cv_deviance_ = cvm
            self.cv_deviance_se_ = cvse
            self.cv_n_valid_folds_ = n_valid
            if np.all(np.isnan(cvm)):
                raise ValueError(
                    f"cross-validation could not score any lambda: none of the {self.cv} folds "
                    f"has cause-{self.cause} events in both its training and validation parts. "
                    "Use cv=None to select lambda by BIC."
                )
            if n_valid < self.cv:
                warnings.warn(
                    f"{self.cv - n_valid} of {self.cv} cross-validation folds have no "
                    f"cause-{self.cause} events in their training or validation part and "
                    f"were skipped; lambda was selected on {n_valid} folds.",
                    UserWarning,
                    stacklevel=2,
                )
            i_min = int(np.nanargmin(cvm))
            self.lambda_min_ = float(lambdas[i_min])
            if n_valid > 1:
                within = np.where(cvm <= cvm[i_min] + cvse[i_min])[0]
                self.lambda_1se_ = float(lambdas[int(within.min())])
            else:
                # One valid fold gives no standard error, so no 1-SE rule.
                self.lambda_1se_ = None
            self.lambda_index_ = i_min
        else:
            self.lambda_index_ = int(np.nanargmin(bic_path))

        sel = self.lambda_index_
        self.coef_ = coef_path[:, sel].copy()
        self.se_ = se_path[:, sel].copy()
        self.lambda_ = float(lambdas[sel])
        self.n_iter_ = int(n_iter_path[sel])
        self.converged_ = bool(conv_flags[sel])
        warn_if_not_converged(self)
        self.log_likelihood_ = float(-0.5 * deviance_path[sel])

        bt, bdl = _baseline_subdist_hazard(
            self.coef_,
            x,
            time_arr,
            event_internal,
            cg_index,
            cause,
            event_times,
            g_at_event_times,
            g_at_subject_times,
        )
        self._state = _PFGState(baseline_times=bt, baseline_cum_hazard=np.cumsum(bdl))
        return self

    # -- cross-validation ---------------------------------------------------

    def _cross_validate(self, X, time_arr, event_arr, cengroup, lambdas):
        """K-fold cross-validated weighted partial-likelihood deviance.

        Uses the Verweij & van Houwelingen (1993) cross-validated partial
        likelihood: for each held-out fold, the contribution of its
        cause-of-interest events to the *full-data* weighted partial
        likelihood is evaluated at the coefficients fitted on the other
        folds. Folds run in parallel (``n_jobs``); the result is
        independent of how the folds are scheduled. Returns
        ``(deviance, deviance_se)`` per ``lambda`` and the number of valid folds.
        """
        x = np.asarray(X, dtype=np.float64)
        time_arr = np.asarray(time_arr, dtype=np.float64)
        event_arr = np.asarray(event_arr, dtype=np.int64)
        n = x.shape[0]
        k = int(self.cv)
        rng = np.random.default_rng(self.cv_random_state)
        fold_of = np.tile(np.arange(k), n // k + 1)[:n]
        rng.shuffle(fold_of)

        # Full-data IPCW machinery (shared across folds).
        (
            _x,
            time_full,
            event_full,
            cg_full,
            cengroups_full,
            event_times_full,
            g_e_full,
            g_s_full,
            cause,  # internal coding (censoring = 0), for the full-data quantities
        ) = self._prepare(x, time_arr, event_arr, cengroup)
        ncg_full = cengroups_full.shape[0]
        n_lambda = lambdas.shape[0]
        cengroup_arr = None if cengroup is None else np.asarray(cengroup)
        template = clone(self).set_params(lambdas=lambdas, cv=None)
        cause_rows = event_full == cause

        def _fold(fi):
            train = fold_of != fi
            test_cause = ~train & cause_rows
            if not np.any(cause_rows[train]) or not np.any(test_cause):
                return np.full(n_lambda, np.nan)
            cg_train = None if cengroup_arr is None else cengroup_arr[train]
            coef_path = template._path(x[train], time_arr[train], event_arr[train], cg_train)[
                "coef_path"
            ]
            eidx_test = np.searchsorted(event_times_full, time_full[test_cause])
            dev = np.full(n_lambda, np.nan)
            for li in range(n_lambda):
                eta_full = x @ coef_path[:, li]
                res = _psh_working(
                    eta_full,
                    time_full,
                    event_full,
                    cg_full,
                    ncg_full,
                    cause,
                    event_times_full,
                    g_e_full,
                    g_s_full,
                )
                if res is None:
                    continue
                dev[li] = -2.0 * float(np.sum(eta_full[test_cause] - res[3][eidx_test]))
            return dev

        n_jobs = 1 if self.n_jobs is None else self.n_jobs
        dev_per_fold = np.vstack(Parallel(n_jobs=n_jobs)(delayed(_fold)(fi) for fi in range(k)))

        # A fold is valid when it could be scored at all (cause-of-interest
        # events on both sides of the split). Every lambda is summed over the
        # same valid folds, so the sums are comparable; a lambda that cannot
        # be scored on one of them has no CV deviance (NaN), not a smaller sum.
        valid = ~np.all(np.isnan(dev_per_fold), axis=1)
        n_valid = int(valid.sum())
        if n_valid == 0:
            return np.full(n_lambda, np.nan), np.full(n_lambda, np.nan), 0
        dev = dev_per_fold[valid]
        cvm = dev.sum(axis=0)  # NaN where any valid fold could not score the lambda
        if n_valid > 1:
            cvse = np.sqrt(n_valid) * dev.std(axis=0, ddof=1)
        else:
            cvse = np.full(n_lambda, np.nan)
        return cvm, cvse, n_valid

    # -- predict ------------------------------------------------------------

    def predict(self, X) -> np.ndarray:
        """Linear predictor ``X @ coef_`` at the selected ``lambda``, a relative risk score.

        Not an absolute risk: use :meth:`predict_cumulative_incidence` for the
        cause-specific cumulative incidence.
        """
        check_is_fitted(self, "coef_")
        X = validate_predict_X(self, X)
        return X @ self.coef_

    def predict_cumulative_incidence(self, X, times=None) -> np.ndarray:
        """Predicted cumulative incidence ``F(t | x)`` at the selected ``lambda``.

        ``F(t|x) = 1 - exp(-Lambda_0(t) exp(x' beta))`` with ``Lambda_0``
        the Breslow cumulative baseline subdistribution hazard.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        times : array-like, optional
            Times at which to evaluate; defaults to the training
            cause-of-interest event-time grid.

        Returns
        -------
        F : ndarray, shape (n_samples, n_times)
        """
        check_is_fitted(self, "coef_")
        X = validate_predict_X(self, X)
        eta = X @ self.coef_
        cum_haz = self._state.baseline_cum_hazard
        if times is None:
            lam_at = cum_haz
        else:
            times_arr = np.asarray(times, dtype=np.float64)
            idx = np.searchsorted(self._state.baseline_times, times_arr, side="right") - 1
            lam_at = np.where(idx >= 0, cum_haz[np.clip(idx, 0, None)], 0.0)
        return 1.0 - np.exp(-lam_at[None, :] * np.exp(eta)[:, None])

    def coef_at(
        self, lambda_index: int | None = None, *, lambda_value: float | None = None
    ) -> np.ndarray:
        """Coefficients at a specific path index or (nearest) ``lambda`` value."""
        check_is_fitted(self, "coef_")
        if (lambda_index is None) == (lambda_value is None):
            raise ValueError("specify exactly one of lambda_index= or lambda_value=")
        if lambda_value is not None:
            lambda_index = int(np.argmin(np.abs(self.lambdas_ - lambda_value)))
        return self.coef_path_[:, lambda_index].copy()
