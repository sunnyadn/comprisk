"""Fine-Gray subdistribution-hazard regression for competing risks.

Implements the proportional subdistribution-hazards model of Fine & Gray
(1999) via an IPCW-weighted partial likelihood. Mathematically equivalent
to Geskus (2011) -- which the R `survival` package's `finegray()` exposes
as expanded-dataset + weighted Cox -- without physically expanding the
dataset (avoids the O(n_competing x n_unique_event_times) row blowup).

The estimator targets parity with R `cmprsk::crr()` defaults: Breslow
tie-handling, KM-of-censoring left-limit weights per censoring stratum,
Newton-Raphson with Armijo backtracking, ``gtol=1e-6, max_iter=10``. The
iteration stops when the Newton step still to take is below ``gtol`` standard
errors rather than on crr's scaled gradient, which depends on the covariates'
units; estimates agree with crr to within crr's own stopping point.

References
----------
Fine, J.P., Gray, R.J. (1999). "A proportional hazards model for the
subdistribution of a competing risk." *Journal of the American Statistical
Association* 94(446):496-509.

Geskus, R.B. (2011). "Cause-specific cumulative incidence estimation and
the Fine and Gray model under both left truncation and right censoring."
*Biometrics* 67(1):39-49.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted

from comprisk._risk_sets import (
    _EXACT_OFFSET,
    RiskSetContext,
    _armijo_step,
    _centered_score,
    _event_residuals,
    _fit_design,
    _imprecise,
    _is_competing,
    _log_parts,
    _PLAlong,
    _prefix_scan,
    _relative_risk,
    _safe_sums,
    _stable_risk_sets,
    _suffix_scan,
    _unresolved,
)
from comprisk._separation import jointly_separated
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

__all__ = ["FineGrayRegression"]


def _km_censoring_left_limit(
    time: np.ndarray,
    event: np.ndarray,
    cengroup: np.ndarray,
    eval_times: np.ndarray,
) -> np.ndarray:
    """KM of the censoring distribution, evaluated at ``eval_times`` left-limit.

    For each censoring stratum ``k`` (unique value in ``cengroup``), fit
    Kaplan-Meier to the censoring indicator (``event == 0``), then return its
    left limit ``G_k(t-)``, the value over the observed times strictly before
    ``t``, for every ``t`` in ``eval_times`` (the weight of Fine & Gray 1999,
    eq. 4), computed from the input times as they are. ``cmprsk::crr``
    evaluates its KM at ``t * (1 - 100 eps)``, and ``survival::survfit``,
    which it calls, merges observed times that are very close, so the two
    can differ when observed times are at 0 or very close together. At
    ``t = 0`` ``crr`` includes a censoring at time 0 and so depends on where
    the time origin is.

    Returns
    -------
    G : ndarray, shape (n_eval, n_cengroups)
        ``G[i, k]`` is the censoring-survival probability just before
        ``eval_times[i]`` in stratum ``k``. Cengroups are ordered by
        ``np.unique(cengroup)``.
    """
    cgs = np.unique(cengroup)
    n_eval = eval_times.shape[0]
    G = np.empty((n_eval, cgs.shape[0]), dtype=np.float64)

    for ki, cg in enumerate(cgs):
        mask = cengroup == cg
        t_k = time[mask]
        c_k = (event[mask] == 0).astype(np.float64)  # censoring indicator

        # Per-time aggregation: sort by time, compute (n_cens, n_at) per
        # unique time, build KM.
        order = np.argsort(t_k, kind="stable")
        t_sorted = t_k[order]
        c_sorted = c_k[order]
        u_t, t_idx, n_at_per_unique = np.unique(t_sorted, return_inverse=True, return_counts=True)
        d_cens = np.bincount(t_idx, weights=c_sorted, minlength=u_t.shape[0])
        n_at = np.cumsum(n_at_per_unique[::-1])[::-1].astype(np.float64)
        # KM jump at each unique time: G_k(t) = G_k(t-) * (1 - d_cens / n_at)
        with np.errstate(divide="ignore", invalid="ignore"):
            jumps = np.where(n_at > 0, 1.0 - d_cens / n_at, 1.0)
        G_at_unique = np.cumprod(jumps)
        # Left limit: the largest unique time strictly before t (side="left"
        # minus 1), and G = 1 before the first.
        idx = np.searchsorted(u_t, eval_times, side="left") - 1
        G_col = np.where(idx >= 0, G_at_unique[np.clip(idx, 0, None)], 1.0)
        # Past the stratum's last observed time nobody in it is followed, so
        # its censoring survival is 0, as in cmprsk::crr.
        G_col[eval_times > u_t[-1]] = 0.0
        G[:, ki] = G_col
    return G


def _build_event_time_grid(time: np.ndarray, event: np.ndarray, cause: int) -> np.ndarray:
    """Unique cause-of-interest event times in ascending order."""
    et = np.unique(time[event == cause])
    return et.astype(np.float64)


def _working_units(X: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Per column of ``X``, the power-of-two exponent ``s`` such that
    ``X * 2**s`` spans [0.5, 1) over the risk sets' members: the unit the
    Newton iteration works in. Its information, score, steps and decrement
    then do not depend on the power-of-two unit a column came in (unless that
    unit had rounded it), and do not overflow or underflow where the data's
    own unit would (a column times 2**512 had an infinite information). A
    column constant over the members keeps ``s = 0``; no member's value is
    scaled past 2**1022. Subjects outside every risk set do not enter: the
    iteration sets their rows to 0, since they contribute nothing to it."""
    xm = X[members] if not np.all(members) else X
    if not xm.shape[0]:
        return np.zeros(X.shape[1], dtype=int)
    with np.errstate(over="ignore", invalid="ignore"):
        half = np.ptp(0.5 * xm, axis=0)  # in halves: spans beyond 2**1023 overflow
    shift = np.where(half > 0.0, -(np.frexp(half)[1] + 1), 0)
    return np.minimum(shift, 1022 - np.frexp(np.max(np.abs(xm), axis=0))[1])


def _newton_raphson_fg(
    X: np.ndarray,
    ctx: RiskSetContext,
    *,
    max_iter: int,
    gtol: float,
    max_backtrack: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, bool, np.ndarray]:
    """Maximise weighted Breslow partial likelihood via Newton + Armijo.

    The iteration works on ``X * 2**shift`` (:func:`_working_units`).
    Returns ``(beta, score, info, neg_log_pl, n_iter, converged, shift)``:
    ``beta`` in the unit of ``X``; ``score`` and ``info`` in the working unit
    (in the unit of ``X`` they are ``score * 2**-shift`` and
    ``info * 2**-(shift_j + shift_k)``, which can overflow), so the variance
    is ``2**shift_j * inv(info)_jk * 2**shift_k``.
    """
    shift = _working_units(X, ctx.members)
    if not np.all(ctx.members):
        X = np.where(ctx.members[:, None], X, 0.0)
    X = np.ldexp(X, shift)
    p = X.shape[1]
    beta = np.zeros(p, dtype=np.float64)

    nll, score, info = _negative_log_pl(beta, X, ctx)

    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        # Newton step
        try:
            step = -np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            # Diverging info; fall back to gradient descent at small rate.
            step = -score / (np.abs(np.diag(info)) + 1.0)

        # Armijo backtracking
        found = _armijo_step(
            lambda b: _negative_log_pl(b, X, ctx),
            beta,
            nll,
            score,
            step,
            max_backtrack,
        )
        if found is None:
            break

        # Converged when the Newton step still to take is below gtol in
        # standard errors: its size in the information's metric (the Newton
        # decrement, sqrt(score' info^-1 score)), which no change of the
        # covariates' units moves. (It grows as the root of the sample size
        # with the precision of the estimate.) (cmprsk's rule,
        # max |score_j| * max(|beta_j|, 1) < gtol * max(|nll|, 1), depends on
        # the units: a column multiplied by 2**40 never passed it.)
        beta, nll, score, info = found
        if not (np.all(np.isfinite(score)) and np.all(np.isfinite(info))):
            continue  # no evidence of convergence
        try:
            pending = np.linalg.solve(info, score)
            remaining = float(np.sqrt(abs(score @ pending)))
        except np.linalg.LinAlgError:
            continue
        if remaining < gtol:
            # A tiny decrement may just be a vanishing risk weight: moving
            # another unit in log risk can then remove most of the curvature.
            # If pairwise risk ratios move by at most a factor of two,
            # the weighted variance along the step cannot halve. Otherwise
            # check directly: a distant subject may already have zero weight.
            with np.errstate(over="ignore", invalid="ignore"):
                span = np.ptp((X @ pending)[ctx.members])
            if not span <= np.log(2.0):
                _, _, ahead = _negative_log_pl(beta - pending, X, ctx)
                if not pending @ ahead @ pending >= 0.5 * abs(score @ pending):
                    continue
            converged = True
            break
    with np.errstate(over="ignore"):
        return np.ldexp(beta, shift), score, info, nll, n_iter, converged, shift


def _negative_log_pl(
    beta: np.ndarray, X: np.ndarray, ctx: RiskSetContext
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute negative log partial likelihood, score, observed info.

    Implements Fine-Gray weighted Breslow PL via two cumulative-sum
    streams per cengroup. Numerically stabilised by subtracting the largest
    linear predictor among the risk-set members (``ctx.members``,
    :func:`_relative_risk`).
    """
    time, event, cengroup_index, cause = ctx.time, ctx.event, ctx.cg_index, ctx.cause
    event_times, G_at_event_times, G_at_subject_times = ctx.event_times, ctx.g_e, ctx.g_s
    _, p = X.shape
    n_e = event_times.shape[0]
    ncg = G_at_event_times.shape[1]

    eta = X @ beta
    r, eta_max = _relative_risk(eta, ctx.members)

    # ------ Stream 1: standard at-risk set {i: time_i >= t_e} ------
    # Sort subjects by descending time so reverse-cumsum gives Σ over
    # {i: time_i >= threshold}. We need values at each event time;
    # use searchsorted on ascending unique times.
    order_asc = np.argsort(time, kind="stable")
    t_asc = time[order_asc]
    r_asc = r[order_asc]
    Xr_asc = X[order_asc] * r_asc[:, None]  # (n, p)

    # Σ over {i: t_i >= t_e} via right-cumulative sum.
    # We DON'T materialise the (n, p, p) Hessian tensor — it's 2GB at
    # n=75k p=58. Instead use the algebraic identity
    #     Σ_e (d_e/S0_e) S2[e]
    #   = Σ_i r_i x_i x_i^T * Σ_{e: t_e ≤ t_i} (d_e / S0_e)
    # for the Stream-1 contribution to the info matrix, and an analogous
    # suffix-cumsum trick per cengroup for Stream 2 (see info block below).
    r_rev = np.cumsum(r_asc[::-1])[::-1]
    Xr_rev = np.cumsum(Xr_asc[::-1], axis=0)[::-1]

    idx_e_in_asc = np.searchsorted(t_asc, event_times, side="left")
    pad_zeros_r = np.zeros(1, dtype=r_rev.dtype)
    pad_zeros_X = np.zeros((1, p), dtype=Xr_rev.dtype)
    r_rev_p = np.concatenate([r_rev, pad_zeros_r])
    Xr_rev_p = np.concatenate([Xr_rev, pad_zeros_X], axis=0)
    S0_normal = r_rev_p[idx_e_in_asc]  # (n_e,)
    S1_normal = Xr_rev_p[idx_e_in_asc]  # (n_e, p)

    # ------ Stream 2: competing-event subjects at t_j < t_e ------
    # Per cengroup k:
    #   define c_j = r_j / G_k(t_j-) for j in cengroup k with event==competing
    #   then S0_comp(t_e | k) = G_k(t_e-) * Σ_{j: t_j < t_e} c_j
    is_competing = _is_competing(event, cause)
    S0_comp = np.zeros(n_e, dtype=np.float64)
    S1_comp = np.zeros((n_e, p), dtype=np.float64)

    # For the info matrix we need per-cengroup IPCW-weighted X subsets +
    # a suffix-cumsum of G_k(t_e-) * d_e/S0_e (computed once S0 is known).
    # Cache the Stream-2 inputs we need post-loop.
    stream2_state: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    for k in range(ncg):
        mask = is_competing & (cengroup_index == k)
        if not np.any(mask):
            continue
        t_j = time[mask]
        r_j = r[mask]
        X_j = X[mask]
        G_at_t_j = G_at_subject_times[mask]
        G_safe = np.where(G_at_t_j > 0, G_at_t_j, np.nan)
        c_scalar = r_j / G_safe  # (n_comp_k,)
        c_vec = X_j * c_scalar[:, None]  # (n_comp_k, p)
        order_j = np.argsort(t_j, kind="stable")
        tj_sorted = t_j[order_j]
        cs_scalar = np.cumsum(c_scalar[order_j])
        cs_vec = np.cumsum(c_vec[order_j], axis=0)
        idx_e_in_j = np.searchsorted(tj_sorted, event_times, side="left") - 1
        valid = idx_e_in_j >= 0
        Ge = G_at_event_times[:, k]  # (n_e,)
        if np.any(valid):
            S0_comp[valid] += Ge[valid] * cs_scalar[idx_e_in_j[valid]]
            S1_comp[valid] += Ge[valid, None] * cs_vec[idx_e_in_j[valid]]
        stream2_state.append((mask, c_scalar, X_j, k))

    S0 = S0_normal + S0_comp
    S1 = S1_normal + S1_comp

    def stable():
        # Per-risk-set scaling and centred moments (_stable_risk_sets).
        st = _stable_risk_sets(eta, X, ctx, drags=False)
        if st.empty:
            return np.inf, np.zeros(p), np.eye(p)
        ci = event == cause
        score = _centered_score(X, time, ci, event_times, st)
        eidx = np.searchsorted(event_times, time[ci])
        return -st.loglik(eta, ci, eidx), -score, st.information

    if not _safe_sums(S0):
        return stable()  # linear predictors too far apart for one offset

    log_S0 = np.log(S0)
    s1_over_s0 = S1 / S0[:, None]  # (n_e, p)

    # Cause-of-interest event counts and Σ x_event per t_e
    is_cause = event == cause
    if not np.any(is_cause):
        return np.inf, np.zeros(p), np.eye(p)
    t_e_per_event = time[is_cause]
    X_e_per_event = X[is_cause]
    eta_e_per_event = eta[is_cause] - eta_max

    # Map each event to its event_times index.
    eidx = np.searchsorted(event_times, t_e_per_event)
    d_e = np.bincount(eidx, minlength=n_e).astype(np.float64)
    sumX_e = np.zeros((n_e, p), dtype=np.float64)
    for j in range(p):
        sumX_e[:, j] = np.bincount(eidx, weights=X_e_per_event[:, j], minlength=n_e)
    sum_eta_e = np.bincount(eidx, weights=eta_e_per_event, minlength=n_e)

    # Negative log PL: -Σ (η_event - log S0(t_e))
    nll = -float(np.sum(sum_eta_e - d_e * log_S0))
    # Score: -Σ (x_event - S1/S0)
    score = -np.sum(sumX_e - d_e[:, None] * s1_over_s0, axis=0)

    # Observed info: Σ_e d_e (S2[e]/S0[e] - bar_x[e] bar_x[e]^T)
    # Avoid materialising S2 = (n_e, p, p). Use:
    #   Σ_e d_e/S0[e] * S2[e]
    #     = Σ_i r_i x_i x_i^T * Σ_{e: t_e ≤ t_i} (d_e/S0[e])    (Stream 1)
    #     + Σ_k Σ_{j: comp, k} r_j/G_k(t_j-) x_j x_j^T
    #              * Σ_{e: t_e > t_j} G_k(t_e-) (d_e/S0[e])     (Stream 2)
    # — both expressed as a single weighted X.T @ diag(w) @ X.
    weight_per_e = d_e / S0
    cum_w = np.concatenate([[0.0], np.cumsum(weight_per_e)])
    idx_t_in_e = np.searchsorted(event_times, time, side="right")
    w_subj_stream1 = r * cum_w[idx_t_in_e]
    info = (X.T * w_subj_stream1) @ X
    for mask, c_scalar, X_j, k in stream2_state:
        Ge = G_at_event_times[:, k]
        Gw = Ge * weight_per_e
        suffix_Gw = np.concatenate([np.cumsum(Gw[::-1])[::-1], [0.0]])
        fe = idx_t_in_e[mask]
        w_subj_stream2 = c_scalar * suffix_Gw[fe]
        info += (X_j.T * w_subj_stream2) @ X_j
    second = np.diag(info).copy()
    info -= (s1_over_s0.T * d_e) @ s1_over_s0
    if _imprecise(second, np.diag(info)):
        # The sums and nll are fine, but the second moment minus the squared
        # mean cancels: the score and information from centred moments.
        _, neg_score, info = stable()
        return nll, neg_score, info
    return nll, score, info


def _baseline_subdist_hazard(
    beta: np.ndarray, X: np.ndarray, ctx: RiskSetContext
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple | None]:
    """Breslow-type baseline subdistribution-hazard increments.

    The plug-in estimator of the cumulative baseline subdistribution
    hazard at each cause-of-interest event time ``t_e`` is the Breslow
    form ``dΛ_0(t_e) = d_e / S0(t_e)``, where ``S0`` is the IPCW-weighted
    risk-set sum at that time and ``d_e`` is the number of cause-1 events
    at ``t_e`` (Fine & Gray 1999 §3). Cumulative subdistribution hazard is
    ``np.cumsum(dΛ_0)``.

    Returns ``(event_times, dΛ_0_e, log Λ_0(t_e), parts)``; the log
    cumulative hazard keeps its range when ``dΛ_0`` itself underflows (see
    :func:`_predict_cif`). ``log Λ_0`` is of the size of the linear
    predictors that dominate the risk sets, and on that scale it keeps only
    ``eps * |eta|`` of absolute precision: at 1e16, nothing of the ``-log 2``
    of a risk set held by two tied subjects. So where such a predictor is
    beyond ``_EXACT_OFFSET``, ``parts`` is ``(offset, rel)`` with
    ``log Λ_0 = rel - offset``, ``offset`` the linear predictor that
    dominates the sum, and a prediction forms ``(eta - offset) + rel``
    (exact for a subject like the dominant ones); otherwise ``parts`` is None.
    The risk sets are those of the fit's ``ctx``.
    """
    index = ctx.along
    # Nothing is exponentiated before the increment itself: an offset or a
    # risk-set sum can be out of range where the increment is not.
    eta = X @ beta
    offset, rel = index.log_s0_parts(eta)
    log_d = np.log(index.d_e)  # d_e >= 1 on the grid
    log_dL = log_d - (rel + offset)
    # The ordinary-scale increments are exp(log_dL) where representable (0 or
    # inf beyond); predictions use the log cumulative hazard where they are not.
    with np.errstate(over="ignore", under="ignore"):
        dL = np.exp(log_dL)
    parts = None
    if np.max(np.abs(offset), initial=0.0) > _EXACT_OFFSET:
        # log Λ_0(t_k) = log sum_{e <= k} exp(-offset_e + log d_e - rel_e)
        neg, cum_rel = _prefix_scan(-offset, log_d - rel)
        cum_off = -neg[1:]
        ref_x, ref_at = _offset_subjects(X, eta, offset, ctx)
        parts = (cum_off, cum_rel[1:], ref_x, ref_at)
    return ctx.event_times.copy(), dL, np.logaddexp.accumulate(log_dL), parts


def _undefined_baseline(ctx: RiskSetContext):
    """:func:`_baseline_subdist_hazard`'s output for a fit with no estimate: the
    event times, with the hazard NaN from the first target event on."""
    nan = np.full(ctx.event_times.shape, np.nan)
    return ctx.event_times.copy(), nan, nan.copy(), None


def _offset_subjects(X: np.ndarray, eta: np.ndarray, offset: np.ndarray, ctx: RiskSetContext):
    """The covariates of the subjects whose linear predictors are the offsets
    of the cumulative baseline.

    ``offset[e]`` is the linear predictor that risk set ``e`` is taken
    relative to (:meth:`~comprisk._risk_sets._PLAlong.log_s0_parts`):
    its own largest, or one largest over the subjects that enter a risk set.
    The cumulative baseline at event ``k`` is relative to the smallest of
    ``offset[:k + 1]``. A prediction for a new row ``x`` needs ``x' beta``
    minus it; formed as ``(x - x_ref)' beta`` from the covariates it keeps
    the difference however large both linear predictors are (``x = 2**50 + 1``
    against ``x_ref = 2**50``). The subject is looked up among those in the
    risk set (then among those entering any risk set): a subject outside it
    with the same rounded linear predictor and other covariates would make
    the prediction depend on the row order. Returns ``(ref_x, ref_at)``: the
    distinct subjects' rows and, per event time, its row in ``ref_x``.
    """
    n_e = offset.shape[0]
    # e*(k): the first event up to k whose offset is the smallest so far
    best = np.empty(n_e, dtype=np.int64)
    cur = 0
    for k in range(n_e):
        if offset[k] < offset[cur]:
            cur = k
        best[k] = cur
    members = ctx.members
    competing = _is_competing(ctx.event, ctx.cause)
    subj_of = {}
    for e in np.unique(best):
        cand = np.flatnonzero(eta == offset[e])
        if cand.size:
            t_e = ctx.event_times[e]
            in_set = members[cand] & (
                (ctx.time[cand] >= t_e)
                | (
                    competing[cand]
                    & (ctx.time[cand] < t_e)
                    & (ctx.g_e[e, ctx.cg_index[cand]] > 0.0)
                )
            )
            pool = cand[in_set] if in_set.any() else cand[members[cand]]
            if pool.size == 0:
                pool = cand
        else:  # not expected: the offsets are linear predictors of subjects
            pool = np.array([int(np.argmin(np.abs(eta - offset[e])))])
        # Several with other covariates: the linear predictors cannot tell
        # them apart (the fit warns), and the smallest row in lexicographic
        # order keeps the choice independent of the row order.
        subj_of[int(e)] = (
            int(pool[np.lexsort(X[pool].T[::-1])[0]]) if pool.size > 1 else int(pool[0])
        )
    subj = np.array([subj_of[int(e)] for e in best], dtype=np.int64)
    rows, ref_at = np.unique(subj, return_inverse=True)
    return X[rows].copy(), ref_at.astype(np.int64)


def _q_cumsum(u, comp_time, comp_ipcw, comp_x, event_times, suffix_gw, suffix_gwx):
    """``q_k(u)`` of :func:`_censoring_weight_term` from one-offset cumulative sums.

    ``comp_*`` describe stratum ``k``'s competing-event subjects (``comp_ipcw``
    is ``r_j / G_k(T_j-)``), and ``suffix_gw[e]``, ``suffix_gwx[e]`` are
    ``sum_{e' >= e} (d / S0) G_k(t-)`` and the same times ``xbar``.
    """
    p = comp_x.shape[1]
    # B(u), C(u): competing subjects of the stratum with T_j < u.
    oc = np.argsort(comp_time, kind="stable")
    cum_b = np.concatenate([[0.0], np.cumsum(comp_ipcw[oc])])
    cum_c = np.concatenate([np.zeros((1, p)), np.cumsum(comp_ipcw[oc, None] * comp_x[oc], axis=0)])
    n_before = np.searchsorted(comp_time[oc], u, side="left")
    b_u, c_u = cum_b[n_before], cum_c[n_before]
    # A(u), Ax(u): cause-of-interest event times t_e >= u.
    fe = np.searchsorted(event_times, u, side="left")
    return c_u * suffix_gw[fe, None] - b_u[:, None] * suffix_gwx[fe]


def _censoring_weight_term(
    time: np.ndarray, event: np.ndarray, in_stratum: np.ndarray, p: int, q_fn
) -> np.ndarray:
    """Per-subject ``psi_i``: the censoring-weight part of the score residual.

    The weights ``G_k(t-) / G_k(T_j-)`` of the competing-event subjects use the
    Kaplan-Meier estimate ``G_k`` of censoring stratum ``k``. Fine & Gray
    (1999) add the effect of estimating it to each subject's score
    residual, as ``psi_i = int q_k(u) / R_k(u) dM^c_i(u)`` over the censoring
    martingale of subject ``i`` in stratum ``k``, with ``R_k(u)`` the number at
    risk in the stratum and

        q_k(u) = sum_{e : t_e >= u} (d_e / S0_e) G_k(t_e-)
                     * sum_{j in k competing, T_j < u} r_j / G_k(T_j-) (x_j - xbar_e).

    So ``psi_i = 1{i censored} q_k(T_i) / R_k(T_i)
    - sum_{censoring times u <= T_i} q_k(u) dN^c_k(u) / R_k(u)^2``, as in
    ``cmprsk::crr``, including its convention at a censoring time tied with
    event times (competing events before ``u``, cause events at or after it).
    It is a first-order (influence) approximation of how subject ``i``
    changes the score through the estimate ``G_k``, which enters the
    weights of stratum ``k``'s subjects in the risk set of every
    cause-of-interest event. It is zero without censoring. The sum over
    events therefore runs over every cause-of-interest event; crr's Fortran
    sums only those in stratum ``k``, which drops the cross-stratum part and
    matters only with several censoring strata.

    ``q_fn(u)`` returns ``q_k(u)`` at the stratum's censoring times ``u``:
    :func:`_q_cumsum` from one-offset sums, or the log-scale version of
    :func:`_stable_score_residuals`. The stratum has competing-event
    subjects. Returns an ``(n, p)`` array, zero outside the stratum.
    """
    out = np.zeros((time.shape[0], p))
    cens_mask = in_stratum & (event == 0)
    if not np.any(cens_mask):
        return out
    u, d_c = np.unique(time[cens_mask], return_counts=True)
    q_u = q_fn(u)
    # R(u): subjects of the stratum still at risk at u.
    t_k = np.sort(time[in_stratum])
    r_u = (t_k.shape[0] - np.searchsorted(t_k, u, side="left")).astype(np.float64)
    q_u = np.where(np.isfinite(q_u), q_u, 0.0)  # a weight past G_k = 0 is never used
    drift = np.cumsum(q_u * (d_c / (r_u * r_u))[:, None], axis=0)
    idx = np.flatnonzero(in_stratum)
    last_u = np.searchsorted(u, time[idx], side="right") - 1
    has = last_u >= 0
    out[idx[has]] -= drift[last_u[has]]
    ci = np.flatnonzero(cens_mask)
    at = np.searchsorted(u, time[ci])
    out[ci] += q_u[at] / r_u[at, None]
    return out


def _score_residuals(
    beta: np.ndarray, X: np.ndarray, ctx: RiskSetContext, eta: np.ndarray | None = None
) -> np.ndarray | None:
    """Per-subject score residuals ``eta_i + psi_i`` of Fine & Gray (1999), shape ``(n, p)``.

    ``eta_i`` is subject ``i``'s contribution to the weighted score with the
    censoring weights held fixed (the score residual of the weighted Cox
    model, as ``coxph`` uses on ``survival::finegray`` data). ``psi_i`` is
    the part from estimating those weights (:func:`_censoring_weight_term`).
    ``None`` if a weighted risk set is empty. ``eta``, if given, are the
    linear predictors (``X @ beta`` otherwise), for ``X`` on rotated columns
    with the fit's own linear predictors (:func:`_rechecked_information`).
    """
    time, event, cg_index, cause = ctx.time, ctx.event, ctx.cg_index, ctx.cause
    event_times, G_at_event_times, G_at_subject_times = ctx.event_times, ctx.g_e, ctx.g_s
    n, p = X.shape
    if eta is None:
        eta = X @ beta
    members = ctx.members
    r, _ = _relative_risk(eta, members)
    # Every term is x_i minus a risk-set mean, so a column shift does not
    # change the residuals. Far from zero relative to its spread, a column
    # cancels in x_i * sum(d/S0) - sum(d xbar/S0): it is centred first, at
    # the median of the subjects in some risk set (_running_moments does the
    # same for the information); the others do not enter the residuals' sums.
    ref = ctx.reference(X)
    if _imprecise(ref * ref, X[members].var(axis=0)):
        X = X - ref

    # Recompute S0, S1 at each event time (S2 not needed here).
    n_e = event_times.shape[0]
    ncg = G_at_event_times.shape[1]
    order_asc = np.argsort(time, kind="stable")
    t_asc = time[order_asc]
    r_asc = r[order_asc]
    Xr_asc = X[order_asc] * r_asc[:, None]
    r_rev = np.cumsum(r_asc[::-1])[::-1]
    Xr_rev = np.cumsum(Xr_asc[::-1], axis=0)[::-1]
    pad_zeros_r = np.zeros(1, dtype=r_rev.dtype)
    pad_zeros_X = np.zeros((1, p), dtype=Xr_rev.dtype)
    r_rev_p = np.concatenate([r_rev, pad_zeros_r])
    Xr_rev_p = np.concatenate([Xr_rev, pad_zeros_X], axis=0)
    idx_e_asc = np.searchsorted(t_asc, event_times, side="left")
    S0 = r_rev_p[idx_e_asc].astype(np.float64)
    S1 = Xr_rev_p[idx_e_asc].astype(np.float64)
    is_competing = _is_competing(event, cause)
    for k in range(ncg):
        mask = is_competing & (cg_index == k)
        if not np.any(mask):
            continue
        t_j = time[mask]
        r_j = r[mask]
        X_j = X[mask]
        G_at_t_j = G_at_subject_times[mask]
        G_safe = np.where(G_at_t_j > 0, G_at_t_j, np.nan)
        c_scalar = r_j / G_safe
        c_vec = X_j * c_scalar[:, None]
        order_j = np.argsort(t_j, kind="stable")
        cs_scalar = np.cumsum(c_scalar[order_j])
        cs_vec = np.cumsum(c_vec[order_j], axis=0)
        tj_sorted = t_j[order_j]
        idx_e_j = np.searchsorted(tj_sorted, event_times, side="left") - 1
        valid = idx_e_j >= 0
        Ge = G_at_event_times[:, k]
        if np.any(valid):
            S0[valid] += Ge[valid] * cs_scalar[idx_e_j[valid]]
            S1[valid] += Ge[valid, None] * cs_vec[idx_e_j[valid]]
    if not _safe_sums(S0):
        return _stable_score_residuals(eta, X, ctx)
    s1_over_s0 = S1 / S0[:, None]

    # dN_i (cause events) per subject.
    is_cause = event == cause
    eidx_for_event = np.searchsorted(event_times, time[is_cause])

    # Score residual per subject:
    #   U_i = Σ_e {δ_i I[event=cause, t_i==t_e] (x_i - S1/S0)
    #            - w_i(t_e) r_i [(x_i - S1/S0) (d_e/S0) ]}
    # computed exactly as per-subject contributions to the score:
    # for cause-events at t_e: + (x_i - bar_x_e) per event
    # for risk-set members: - r_i_w_at_e (x_i - bar_x_e) (d_e / S0_e)
    d_e = np.bincount(eidx_for_event, minlength=n_e).astype(np.float64)
    bar_x = s1_over_s0
    weight_per_e = d_e / S0
    # cum_w[k]   = Σ_{e < k} weight_per_e[e]
    # cum_w_bar[k] = Σ_{e < k} weight_per_e[e] * bar_x[e]
    cum_w = np.concatenate([[0.0], np.cumsum(weight_per_e)])
    cum_w_bar = np.concatenate(
        [np.zeros((1, p)), np.cumsum(weight_per_e[:, None] * bar_x, axis=0)],
        axis=0,
    )

    U = np.zeros((n, p), dtype=np.float64)
    # Cause-event contributions: dN_i adds (X_i - bar_x_e) at the event.
    cause_subjects = np.flatnonzero(is_cause)
    U[cause_subjects] += X[cause_subjects] - bar_x[eidx_for_event]

    # Stream 1 risk-set drag: every subject i is at risk for events
    # 0..idx_t_in_e[i]-1, drag is r_i * (X_i * cum_w - cum_w_bar) at upto.
    idx_t_in_e = np.searchsorted(event_times, time, side="right")
    U -= r[:, None] * (X * cum_w[idx_t_in_e, None] - cum_w_bar[idx_t_in_e])

    # Stream 2: competing-event subjects at t_j contribute at events e
    # with t_e > t_j weighted by G_k(t_e-)/G_k(t_j-). Vectorise via
    # per-cengroup suffix-cumsum: for j with first_e = first event index
    # strictly greater than t_j,
    #   Σ_{e ≥ first_e} G_k(t_e-) * weight_per_e[e] * (X_j - bar_x[e])
    #     = X_j * suffix_Gw[first_e] - suffix_Gw_bar[first_e]
    # times the per-subject IPCW factor r_j / G_k(t_j-).
    first_e_all = np.searchsorted(event_times, time, side="right")
    for k in range(ncg):
        mask = is_competing & (cg_index == k)
        if not np.any(mask):
            continue
        Ge = G_at_event_times[:, k]  # (n_e,)
        Gw = Ge * weight_per_e  # (n_e,)
        Gwx = Gw[:, None] * bar_x  # (n_e, p)
        # suffix sums: suffix_Gw[i] = Σ_{e ≥ i} Gw[e].
        suffix_Gw = np.concatenate(
            [np.cumsum(Gw[::-1])[::-1], [0.0]]
        )  # length n_e+1; suffix_Gw[n_e] = 0
        suffix_Gwx = np.concatenate(
            [np.cumsum(Gwx[::-1], axis=0)[::-1], np.zeros((1, p))],
            axis=0,
        )
        G_at_t_j = G_at_subject_times[mask]
        G_safe = np.where(G_at_t_j > 0, G_at_t_j, np.nan)
        ipcw = r[mask] / G_safe  # (n_k,)
        fe = first_e_all[mask]  # (n_k,)
        U[mask] -= ipcw[:, None] * (X[mask] * suffix_Gw[fe, None] - suffix_Gwx[fe])

        # Stream 3: estimating G_k moves every weight above; psi_i for the
        # subjects of stratum k (zero without censoring).
        def q_fn(u, mask=mask, ipcw=ipcw, suffix_Gw=suffix_Gw, suffix_Gwx=suffix_Gwx):
            return _q_cumsum(u, time[mask], ipcw, X[mask], event_times, suffix_Gw, suffix_Gwx)

        U += _censoring_weight_term(time, event, cg_index == k, p, q_fn)

    return U


# _stable_score_residuals computes a subject's row in a frame (a shift of
# the linear predictor) at most _FRAME_SPAN from its own.
_FRAME_SPAN = 64.0


def _stable_score_residuals(eta, X, ctx: RiskSetContext):
    """:func:`_score_residuals` with every risk-set quantity on the log scale
    (:func:`_stable_risk_sets`), for linear predictors too far apart for one
    offset.

    On the log scale a subject's terms are ``exp(eta_i + c)`` with ``c`` of
    the size of the linear predictors, so they keep a relative precision of
    about ``eps * |eta_i|``: at ``|eta_i| = 1e9`` that is 1e-7, and a
    residual formed as the difference of two such terms of size ``x_i``
    can be wrong by ``1e-7 * x_i``. The residuals do not depend on a shift of
    ``eta``, so each subject's row is taken from a shift that puts its own
    linear predictor within ``_FRAME_SPAN`` of zero: the unshifted frame for
    the subjects already there, and for the rest the fewest frames that
    cover them, one pass of the risk sets each. Nor do they depend on a shift
    of ``X`` (each term is a covariate minus a risk-set mean), so a frame
    also subtracts the covariates of its first subject: a subject far from
    the rest that holds all the weight of its risk sets then has a residual
    of exactly zero rather than a difference of two terms of the size of its
    covariates.
    """
    U = _stable_residuals_in_frame(eta, X, ctx)
    if U is None:
        return None
    todo = np.abs(eta) > _FRAME_SPAN
    while todo.any():
        first = np.flatnonzero(todo)[np.argmin(eta[todo])]
        c = float(eta[first]) + _FRAME_SPAN
        rows = todo & (eta <= c + _FRAME_SPAN)
        Uc = _stable_residuals_in_frame(eta - c, X - X[first], ctx)
        U[rows] = Uc[rows]
        todo &= ~rows
    return U


def _stable_residuals_in_frame(eta, X, ctx: RiskSetContext):
    """:func:`_stable_score_residuals` at one shift of ``eta``."""
    time, event, cg_index, cause, event_times = (
        ctx.time, ctx.event, ctx.cg_index, ctx.cause, ctx.event_times,
    )  # fmt: skip
    st = _stable_risk_sets(eta, X, ctx)
    if st.empty:
        return None
    is_cause = event == cause
    U = st.drag_x - st.drag[:, None] * X
    U[is_cause] += _event_residuals(X, time, is_cause, event_times, st)
    xbp, xbn = _log_parts(st.xbar)
    p = X.shape[1]
    for k, idx, big, small, log_ge in st.comp:
        # log of G_k(t_e-) d_e / S0_e is -s0_ref + c1; subject j's log weight
        # eta_j - log G_k(T_j-) is big + small (see _StableSums)
        c1 = st.log_d + log_ge - st.s0_rel
        lxp, lxn = _log_parts(X[idx])
        sm = small[:, None]
        pj = _prefix_scan(big, np.column_stack([small, sm + lxp, sm + lxn]))
        pe = _suffix_scan(-st.s0_ref, np.column_stack([c1, c1[:, None] + xbp, c1[:, None] + xbn]))

        def q_fn(u, idx=idx, pj=pj, pe=pe):
            # q_k(u) = sum_{j: T_j < u} sum_{e: t_e >= u} e^{a_j + c1_e} (x_j - xbar_e),
            # each product formed from the difference of the two scans'
            # linear predictors (eta_j - s0_ref_e, see _prefix_scan)
            nb = np.searchsorted(time[idx], u, side="left")
            fe = np.searchsorted(event_times, u, side="left")
            sj, se = pj[1][nb], pe[1][fe]
            lin = (pj[0][nb] + pe[0][fe])[:, None]
            first = np.exp(lin + sj[:, 1 : 1 + p] + se[:, :1]) - np.exp(
                lin + sj[:, 1 + p :] + se[:, :1]
            )
            second = np.exp(lin + sj[:, :1] + se[:, 1 : 1 + p]) - np.exp(
                lin + sj[:, :1] + se[:, 1 + p :]
            )
            return first - second

        U += _censoring_weight_term(time, event, cg_index == k, X.shape[1], q_fn)
    return U


# _predict_cif multiplies the cumulative hazard by exp(eta) directly while
# both stay in a safe range, and works on the log scale otherwise.
_CIF_MIN_HAZARD = 1e-150
_CIF_MAX_ETA = 345.0
# ... and while their product Λ_0 exp(eta) stays below exp(700).
_CIF_MAX_LOG_PRODUCT = 700.0


def _cumsum_ignoring_overflow(increments: np.ndarray) -> np.ndarray:
    """Cumulative sum where an overflow to ``inf`` is expected, not an error:
    predictions then use the log cumulative hazard."""
    with np.errstate(over="ignore"):
        return np.cumsum(increments)


def _baseline_at(times, baseline_times, values, before):
    """Step function of ``values`` over ``baseline_times`` at ``times`` (``before``
    ahead of the first time); the values themselves if ``times`` is None."""
    if times is None:
        return values
    idx = np.searchsorted(baseline_times, np.asarray(times, dtype=np.float64), side="right") - 1
    return np.where(idx >= 0, values[np.clip(idx, 0, None)], before)


def _predict_cif_v0_11_0(eta, times, baseline_times, cum_haz):
    """``1 - exp(-Λ_0(t) exp(eta))`` exactly as comprisk 0.11.0 computed it, for
    models fitted or saved by 0.11.0 (they have no log cumulative hazard).
    ``eta`` must be 0.11.0's own ``X @ coef``, not the exact linear predictor."""
    lam = _baseline_at(times, baseline_times, cum_haz, 0.0)
    return 1.0 - np.exp(-lam[None, :] * np.exp(eta)[:, None])


#: Largest rounding error accepted in a prediction's linear predictor before it
#: is recomputed exactly. ``exp(eta)`` carries the same relative error, so this
#: bounds the relative error the arithmetic adds to the hazard.
_ETA_ROUNDING_TOL = 1e-9


def _exact_linear(x_row, subtract_rows, coef) -> float:
    """``sum_j (x_j - s1_j - ...) * coef_j`` in exact rational arithmetic,
    rounded once to float64 (``+-inf`` past its range)."""
    total = Fraction(0)
    for j, b in enumerate(coef):
        if b == 0.0:
            continue
        d = Fraction(float(x_row[j]))
        for s in subtract_rows:
            d -= Fraction(float(s[j]))
        total += d * Fraction(float(b))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def _relative_linear(X: np.ndarray, subtract: list, coef: np.ndarray) -> np.ndarray:
    """Per row, ``sum_j (X_j - s1_j - s2_j ...) * coef_j`` for the vectors in
    ``subtract`` (the training centre, an offset subject's row).

    Rows take the ordinary ``(X - s1 - ...) @ coef`` when its rounding error
    is at most ``_ETA_ROUNDING_TOL``. The bound used is
    ``(p + k + 1) * 2**-52 * sum_j |coef_j| * a_j``, where ``a_j`` sums the sizes of
    column ``j``'s intermediate differences (each subtraction's rounding is at
    most half an ulp of its result, so a step that rounds away information a
    later step would have exposed still counts). A row with finite inputs
    whose bound is larger (large terms that cancel) or not finite (a
    difference or term past float64's range) is recomputed exactly from the
    stored operands and rounded once: the correctly rounded linear predictor
    at the stored coefficients, centre and reference rows. If ``eta`` is in
    error by ``delta``, the cumulative incidence ``1 - exp(-H0 exp(eta))`` is
    in error by at most ``|delta| / e``. How a row is computed depends only on
    that row.
    """
    X = np.asarray(X, dtype=float)
    coef = np.asarray(coef, dtype=float)
    if _no_estimate(coef):  # also models saved without the NaN baseline of such a fit
        return np.full(X.shape[0], np.nan)
    subtract = [np.asarray(s, dtype=float) for s in subtract]
    d = X
    with np.errstate(over="ignore", invalid="ignore"):
        size = np.zeros_like(X)
        for s in subtract:
            d = d - s
            size = size + np.abs(d)
        out = d @ coef
        if not subtract:
            size = np.abs(d)
        bound = (size * np.abs(coef)).sum(axis=1)
    k = len(subtract)
    bound = bound * ((X.shape[1] + k + 1) * np.finfo(float).eps)
    finite_in = np.isfinite(X).all(axis=1)
    for s in subtract:
        finite_in &= bool(np.isfinite(s).all())
    redo = finite_in & ~(bound <= _ETA_ROUNDING_TOL)
    rows = np.flatnonzero(redo)
    for i in rows:
        out[i] = _exact_linear(X[i], subtract, coef)
    return out


def _predict_cif(
    eta, times, baseline_times, cum_haz, log_cum_haz, parts=None, x=None, coef=None, centre=None
):
    """``F(t | x) = 1 - exp(-H)`` with ``H = Λ_0(t) exp(eta)``, at ``times`` (the grid if None).

    ``F`` is ``-expm1(-H)``, which keeps its precision for small ``H`` (where
    ``1 - exp(-H)`` rounds to 0). ``H`` is the direct product unless that
    loses range for the entry, judged entry by entry so a row's prediction
    does not depend on the other rows: a cumulative hazard below
    ``_CIF_MIN_HAZARD`` (or not finite), a linear predictor beyond
    ``_CIF_MAX_ETA`` in size, or ``log Λ_0 + eta`` above
    ``_CIF_MAX_LOG_PRODUCT`` (each factor finite, the product not). There
    ``H = exp(log Λ_0 + eta)`` from the log cumulative hazard, so a tiny
    ``Λ_0`` times a huge ``exp(eta)`` is not ``0 * inf``. With ``parts``
    (``(offset, rel)`` of :func:`_baseline_subdist_hazard`, kept where the
    linear predictors that dominate the risk sets are too large for
    ``log Λ_0`` to hold its O(1) part) that is ``(eta - offset) + rel``, and
    with the offset subjects' covariates (``parts[2:]``) and ``x`` and
    ``coef`` given, ``eta - offset`` is ``(x - x_ref) @ coef``, which keeps
    the difference of two linear predictors that ``x @ coef`` would round.
    ``x`` is the new rows as given and ``centre`` the training centre
    (None: none); every difference is formed by :func:`_relative_linear`.
    """
    lam = _baseline_at(times, baseline_times, cum_haz, 0.0)
    log_lam = _baseline_at(times, baseline_times, log_cum_haz, -np.inf)
    rel_eta = None
    if parts is not None:
        offset = _baseline_at(times, baseline_times, parts[0], 0.0)[None, :]
        rel = _baseline_at(times, baseline_times, parts[1], -np.inf)[None, :]
        ref_x, ref_at = parts[2], parts[3]
        if ref_x is not None and len(ref_x):  # None in models saved without them
            shift = [] if centre is None else [centre]
            at = _baseline_at(times, baseline_times, ref_at, 0)
            diffs = [_relative_linear(x, [*shift, r], coef) for r in ref_x]
            rel_eta = np.column_stack(diffs)[:, at]
    col_ok = (lam >= _CIF_MIN_HAZARD) & np.isfinite(lam)
    row_ok = np.abs(eta) <= _CIF_MAX_ETA
    lam2, e2, log2 = lam[None, :], eta[:, None], log_lam[None, :]
    with np.errstate(invalid="ignore"):  # inf + -inf (NaN) takes the entrywise path
        largest = np.max(eta, initial=-np.inf) + np.max(log_lam, initial=-np.inf)
    if col_ok.all() and row_ok.all() and largest <= _CIF_MAX_LOG_PRODUCT:
        return -np.expm1(-(lam2 * np.exp(e2)))  # the whole grid in range: the fast case
    with np.errstate(over="ignore", invalid="ignore"):  # the log path covers those entries
        direct = col_ok[None, :] & row_ok[:, None] & (log2 + e2 <= _CIF_MAX_LOG_PRODUCT)
        H = lam2 * np.exp(e2)
        if parts is None:
            log_h = log2 + e2
        elif rel_eta is None:
            log_h = (e2 - offset) + rel
        else:
            log_h = rel_eta + rel
        np.exp(log_h, out=H, where=~direct)
        # Before the first target event the baseline is exactly 0, so is F,
        # even where the row's linear predictor overflowed to inf.
        H[np.broadcast_to(np.isneginf(log2), H.shape)] = 0.0
    return -np.expm1(-H)  # exp -> inf above gives F = 1


def _warn_if_separated(estimator, X: np.ndarray, beta: np.ndarray, index: _PLAlong) -> None:
    """Warn when the partial likelihood keeps increasing along one column or the
    fitted linear predictor (infinite coefficients). With the estimator's
    ``separation_check="thorough"``, also along a combination of the columns, by
    :func:`~comprisk._separation.jointly_separated`, or when that check did not finish."""
    alone = [j for j in np.flatnonzero(beta) if index.separated(X[:, j], np.sign(beta[j]))]
    if alone:
        where = f"coefficient {', '.join(map(str, alone))} (each on its own)"
    elif index.separated(X @ beta, 1.0):
        where = "the fitted linear predictor"
    elif _separation_check(estimator) != "thorough":
        return
    else:
        joint = jointly_separated(X, index)
        if joint is None:
            warnings.warn(
                f"{type(estimator).__name__}: the check for separation along a "
                "combination of the columns did not finish (its linear program "
                "reached the check's time or iteration limit, or the solver failed), "
                "so separation along a combination of the columns was not checked. "
                "The estimates and standard errors do not depend on this check.",
                ConvergenceWarning,
                stacklevel=4,
            )
        if not joint:
            return
        where = "a combination of the columns"
    warnings.warn(
        f"{type(estimator).__name__}: the partial likelihood keeps increasing along "
        f"{where}, as under separation, so some coefficients may be "
        "infinite. Their estimates and standard errors are where the iterations stopped.",
        ConvergenceWarning,
        stacklevel=4,
    )


def _log_cum_parts_fields(parts) -> dict:
    """The state fields of :func:`_baseline_subdist_hazard`'s ``parts``."""
    if parts is None:
        return {}
    return {
        "baseline_log_cum_hazard_offset": parts[0],
        "baseline_log_cum_hazard_rel": parts[1],
        "baseline_offset_x": parts[2],
        "baseline_offset_at": parts[3],
    }


def _log_cum_parts(state):
    """``(offset, rel)`` of a fitted state for :func:`_predict_cif` (None if not kept)."""
    offset = getattr(state, "baseline_log_cum_hazard_offset", None)
    if offset is None:
        return None
    return (
        offset,
        state.baseline_log_cum_hazard_rel,
        getattr(state, "baseline_offset_x", None),
        getattr(state, "baseline_offset_at", None),
    )


# The design is rank-deficient when, with each column centred and scaled to
# unit length among the subjects in the risk sets, its smallest singular
# value is at most this (a unit combination of the columns moves no subject's
# value by more than about that). The cutoff is fixed, but the smallest
# singular value depends on the whole design: adding a column, even one
# almost uncorrelated with the rest, can move a borderline design across it.
# eps**0.375 = 1.3e-6: its square, the scale
# of the information along that direction, is survival::coxph's toler.chol
# (eps**0.75), below which coxph takes an information matrix as singular.
# Closer to dependence the Newton solve and the standard errors lose most of
# their digits. This is a numerical policy on the design, not coxph's rule
# (coxph applies toler.chol to the Cholesky pivots of the information and
# drops the column): some identified but nearly dependent designs that coxph
# fits raise here (uncentred calendar-year cubics, which crr also refuses;
# two near-identical measurements, which crr fits too); centring a variable
# before taking its powers, or dropping one of the near-identical columns,
# avoids it.
_RANK_TOL = float(np.finfo(np.float64).eps) ** 0.375


def _dependent_columns(X: np.ndarray, members: np.ndarray) -> list[int]:
    """Columns taking part in a linear dependence of the design, exact or
    within ``_RANK_TOL``, among the subjects in the risk sets (the partial
    likelihood depends on a column only through its differences within risk
    sets): a constant column, or the columns with a share in a right singular
    vector whose singular value is at most ``_RANK_TOL``. The decision does
    not depend on the order of the columns. Each column is first scaled by a
    power of two (exact) so that centring cannot overflow."""
    Z = X[members]
    n, p = Z.shape
    if n == 0 or p == 0:
        return []
    with np.errstate(invalid="ignore"):
        _, e = np.frexp(np.max(np.abs(Z), axis=0))
    Z = np.ldexp(Z, -e)
    Z = Z - Z.mean(axis=0)
    size = np.linalg.norm(Z, axis=0)
    if not np.all(np.isfinite(size)):
        return []  # left to the fit, as before
    constant = size == 0.0
    live = np.flatnonzero(~constant)
    out = set(np.flatnonzero(constant).tolist())
    if live.size >= n:  # centred, n rows have rank at most n - 1 < live.size
        out.update(live.tolist())
    elif live.size:
        _, sv, vt = np.linalg.svd(Z[:, live] / size[live], full_matrices=False)
        null = sv <= _RANK_TOL
        if np.any(null):
            share = np.sqrt(np.sum(vt[null] ** 2, axis=0))
            # columns with a real part in the (near-)dependence: an unrelated
            # column's share is of the order of the singular value, so the cut
            # sits well above that (exact dependences keep small loadings) and
            # at most 1e-3 of the largest share
            floor = 1e4 * max(float(sv[null].max()), float(np.finfo(np.float64).eps))
            out.update(live[share > min(1e-3 * share.max(), floor)].tolist())
    return sorted(out)


def _check_rank(estimator, X: np.ndarray, members: np.ndarray) -> None:
    """Raise before the fit when the design is rank-deficient among the
    subjects in the risk sets: the coefficients are not identified, as for
    ``cmprsk::crr`` ("computationally singular")."""
    dependent = _dependent_columns(X, members)
    if dependent:
        columns = ", ".join(map(str, dependent))
        n = int(np.count_nonzero(members)) if members.dtype == bool else len(members)
        wide = f" (it has {X.shape[1]} columns and {n} such subjects)" if X.shape[1] >= n else ""
        raise ValueError(
            f"{type(estimator).__name__}: the design is rank-deficient among the "
            f"subjects in the risk sets{wide}: column(s) {columns} are constant, or linearly "
            f"dependent to within a relative {_RANK_TOL:.1e} (for example a column of "
            "ones, a full set of dummy columns, or a column and a multiple of it), so "
            "their coefficients are not identified, or not to any useful precision. "
            "Remove a redundant column from each dependence, or combine them; for "
            "powers of a variable (year, year^2, year^3), centre the variable before "
            "taking the powers."
        )


def _inverse_information(info: np.ndarray) -> np.ndarray:
    """The inverse of the observed information, in the solver's working unit;
    NaN when it is singular. The design is full rank (:func:`_check_rank`),
    so a singular information at the stopping point means the partial
    likelihood is flat along some combination of the columns, as under
    separation; :func:`_diagnose_fit` warns."""
    try:
        return np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return np.full_like(info, np.nan)


# A singular information where the iterations stopped. Assembled from risk-set
# sums, the information keeps only rounding (about eps times its largest
# entry, of either sign) of the curvature along a nearly flat combination of
# the columns, while an identified design whose information sits in few
# subjects can have a true curvature of 1e-13 (columns scaled to unit
# curvature): no cutoff on the assembled matrix separates the two. Where the
# smallest eigenvalue of the information scaled to a unit diagonal is at most
# _RECHECK_BELOW, the information is recomputed on the columns rotated to its
# eigenvectors (_rechecked_information), so the curvature of each direction
# comes from that direction's own centred moments; the fit is singular when
# the smallest eigenvalue is then at most _SINGULAR_TOL. Both are numerical
# policies: the first lies far above the rounding of the assembled matrix,
# the second is eps, a standard error beyond 1/sqrt(eps) times that of a
# direction of unit curvature.
_RECHECK_BELOW = float(np.finfo(np.float64).eps) ** 0.5
_SINGULAR_TOL = float(np.finfo(np.float64).eps)


def _two_product(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(p, e)`` with ``p = fl(a * b)`` and ``a * b = p + e`` exactly (Dekker's
    product with Veltkamp splitting; the operands here are far from overflow)."""
    p = a * b
    split = 134217729.0  # 2**27 + 1
    t = split * a
    ah = t - (t - a)
    al = a - ah
    t = split * b
    bh = t - (t - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _rotate(X: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``X @ basis`` as if computed in twice the working precision, then
    rounded (Ogita, Rump and Oishi's Dot2). Near a flat combination of the
    columns the rotated column is a difference of nearly equal columns, and a
    plain product loses most of its digits to cancellation (#398)."""
    total, err = _two_product(X[:, :1], basis[:1, :])
    for j in range(1, X.shape[1]):
        h, r = _two_product(X[:, j : j + 1], basis[j : j + 1, :])
        new = total + h
        back = new - total
        q = (total - (new - back)) + (h - back)
        total, err = new, err + (q + r)
    return total + err


def _rechecked_information(
    beta: np.ndarray, X: np.ndarray, ctx: RiskSetContext, info: np.ndarray, shift: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """``(info, basis, eta, score)`` for the variance at ``beta`` (in the unit of ``X``),
    in the solver's working unit (``X * 2**shift``): the information as the
    iterations returned it (``basis`` None), or, where it is nearly singular
    (:data:`_RECHECK_BELOW`), recomputed with centred moments
    (:func:`_stable_risk_sets`) on the working columns rotated to its
    eigenvectors scaled to unit curvature, ``X_w @ basis``, at the linear
    predictors of the fit. The variance in the working unit is then
    ``basis @ inv(info) @ basis.T``, and ``info``'s eigenvalues are the
    curvatures with the columns scaled to unit curvature. ``eta`` are the
    fit's linear predictors (None when not recomputed), for the score
    residuals on the rotated columns, and ``score`` the score recomputed on
    them (:func:`_stop_short`). An information with a non-finite entry
    or a diagonal entry <= 0 is returned as it is."""
    d = np.diag(info)
    if d.size == 0 or not np.all(np.isfinite(info)) or np.any(d <= 0.0):
        return info, None, None, None
    s = 1.0 / np.sqrt(d)
    w, Q = np.linalg.eigh(s[:, None] * info * s[None, :])
    if w[0] > _RECHECK_BELOW:
        return info, None, None, None
    X_w = X if np.all(ctx.members) else np.where(ctx.members[:, None], X, 0.0)
    X_w = np.ldexp(X_w, shift)
    eta = X_w @ np.ldexp(beta, -shift)  # as _negative_log_pl formed them
    basis = s[:, None] * Q
    rotated_x = _rotate(X_w, basis)
    st = _stable_risk_sets(eta, rotated_x, ctx, drags=False)
    if st.empty:
        return info, None, None, None
    rotated = st.information
    score = _centered_score(rotated_x, ctx.time, ctx.is_cause, ctx.event_times, st)
    return (rotated + rotated.T) / 2, basis, eta, score


def _stop_short(converged: bool, score, inv_info: np.ndarray, gtol: float) -> float | None:
    """The Newton decrement from the recomputed score and information
    (:func:`_rechecked_information`) when the iterations stopped as converged
    but it is not below ``gtol``: near a flat combination of the columns the
    assembled score the stopping test used can be mostly rounding (#398).
    None otherwise (not recomputed, not converged, or below ``gtol``)."""
    if not converged or score is None or np.isnan(inv_info).any():
        return None
    remaining = float(np.sqrt(abs(score @ inv_info @ score)))
    return None if remaining < gtol else remaining


def _unresolved_curvature(info: np.ndarray, inv_info: np.ndarray, rechecked: bool) -> bool:
    """Whether some combination of the columns has no variance: ``info`` or
    its inverse has NaN or a diagonal entry <= 0, or ``info`` was recomputed
    (:func:`_rechecked_information`) and its smallest eigenvalue is at most
    :data:`_SINGULAR_TOL` (``info - _SINGULAR_TOL * I`` is not positive
    definite)."""
    if np.isnan(inv_info).any() or np.any(np.diag(inv_info) <= 0.0):
        return True
    if not np.all(np.isfinite(info)) or np.any(np.diag(info) <= 0.0):
        return True
    if info.size == 0 or not rechecked:
        return False
    # whether info - _SINGULAR_TOL * I is positive definite, by a Cholesky
    # factorisation after scaling it to a unit diagonal: an eigenvalue of info
    # itself is resolved only to about eps times the largest one, which a
    # strong direction makes larger than _SINGULAR_TOL
    m = info - _SINGULAR_TOL * np.eye(info.shape[0])
    d = np.diag(m)
    if np.any(d <= 0.0):
        return True
    s = 1.0 / np.sqrt(d)
    try:
        np.linalg.cholesky(s[:, None] * m * s[None, :])
    except np.linalg.LinAlgError:
        return True
    return False


def _in_unit_of_x(var: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(se, var)`` in the unit of X from a variance in the solver's working
    unit (columns scaled by ``2**shift``). The standard errors are taken in
    the working unit: in the unit of X a variance can be beyond float64
    where its root is not. A negative variance (round-off) gives NaN, not 0."""
    d = np.diag(var)
    with np.errstate(invalid="ignore"):
        se = np.ldexp(np.sqrt(np.where(d >= 0.0, d, np.nan)), shift)
    with np.errstate(over="ignore", invalid="ignore"):
        var = np.ldexp(var, shift[:, None] + shift[None, :])
    return se, var


_SEPARATION_CHECKS = ("basic", "thorough")


def _separation_check(estimator) -> str:
    """The estimator's ``separation_check`` ("basic" for models saved before it existed)."""
    value = getattr(estimator, "separation_check", "basic")
    if value not in _SEPARATION_CHECKS:
        raise ValueError(
            f"{type(estimator).__name__}: separation_check must be 'basic' or 'thorough'; "
            f"got {value!r}"
        )
    return value


def _warn_not_converged(estimator) -> None:
    """The iteration-limit ``ConvergenceWarning``, for the caller of ``fit``.
    Warned before any fitted attribute is set, so a warning turned into an
    error leaves an earlier fit as it was."""
    hint = ""
    if _separation_check(estimator) == "basic":
        hint = (
            " If the coefficients keep growing as max_iter increases, the data may be "
            "separated along a combination of the columns; separation_check='thorough' "
            "looks for that."
        )
    warnings.warn(
        f"{type(estimator).__name__} did not converge in {estimator.max_iter} iterations; "
        f"increase max_iter.{hint} converged_ is False.",
        ConvergenceWarning,
        stacklevel=4,
    )


def _no_estimate_text(estimator, rescale: str, nan: str = "se_, var_, predict and score") -> str:
    """The end of the warning for a coefficient beyond float64's range in the unit of X."""
    cif = hasattr(estimator, "predict_cumulative_incidence")
    cif = " The cumulative incidence is NaN from the first target event on." if cif else ""
    return (
        f"there is no estimate to report. Rescale {rescale}. coef_ is not finite, and "
        f"{nan} are NaN.{cif} converged_ is False."
    )


def _diagnose_fit(
    estimator, X_fit, beta, ctx, nll: float, converged: bool, singular=False, short=None
) -> bool:
    """Warn as a Fine-Gray or Cox fit needs (no estimate, separation, unresolved
    linear predictors, iteration limit) and return its ``converged_``. Warned
    before any fitted attribute is set."""
    if _no_estimate(beta):
        columns = ", ".join(map(str, np.flatnonzero(~np.isfinite(beta))))
        warnings.warn(
            f"{type(estimator).__name__}: the coefficient of column {columns} is beyond "
            f"float64's range in the unit of X, so {_no_estimate_text(estimator, 'that column')}",
            ConvergenceWarning,
            stacklevel=3,
        )
        return False
    _warn_if_separated(estimator, X_fit, beta, ctx.along)
    if singular:
        warnings.warn(
            f"{type(estimator).__name__}: the information matrix is singular where the "
            "iterations stopped: the design is full rank, but the curvature of the "
            "partial likelihood along some combination of the columns is at most "
            f"{_SINGULAR_TOL:.1e} (columns scaled to unit curvature), too little to "
            "give a standard error, as when coefficients drift towards infinity under "
            "separation or columns are nearly dependent among the subjects that carry "
            "the information. The standard errors are NaN. converged_ is False.",
            ConvergenceWarning,
            stacklevel=3,
        )
        return False
    if _warn_if_unresolved(estimator, X_fit, beta, ctx, -float(nll)):
        return False
    if short is not None:
        warnings.warn(
            f"{type(estimator).__name__}: the recomputed Newton decrement is {short:.2g}, "
            f"which does not meet gtol={estimator.gtol:g}. The information is close to "
            "singular where the iterations stopped, so the score and information there "
            "were recomputed with centred moments; the stopping test on the assembled "
            "ones was decided by their rounding. The coefficients and standard errors "
            "are where the iterations stopped. converged_ is False.",
            ConvergenceWarning,
            stacklevel=3,
        )
        return False
    if not converged:
        _warn_not_converged(estimator)
    return converged


def _warn_if_unresolved(estimator, X: np.ndarray, beta: np.ndarray, ctx, loglik: float) -> bool:
    """Warn, and return True, when the linear predictors at ``beta`` are too
    large to resolve the differences that decide the risk sets
    (:func:`~comprisk._risk_sets._unresolved`); the fit is then not converged."""
    bound = _unresolved(X, beta, ctx, loglik)
    if not bound:
        return False
    size = float(np.max(np.abs(X @ beta), initial=0.0))
    warnings.warn(
        f"{type(estimator).__name__}: the linear predictors (up to {size:.3g}) are too "
        "large for float64 to resolve the differences between the subjects that "
        f"dominate some risk sets, so the log likelihood is uncertain by up to {bound:.2g} "
        "and the estimates may be inaccurate; more iterations will not help. Rescale or "
        "centre the covariates. converged_ is False.",
        ConvergenceWarning,
        stacklevel=4,
    )
    return True


def _restore_prediction_mode(obj, state: dict) -> None:
    """Unpickle a model state, inferring ``prediction`` when the state predates
    it: a state with a log baseline was fitted by this version ("log"), one
    without by 0.11.0 ("0.11.0")."""
    state = dict(state)
    if "prediction" not in state:
        has_log = state.get("baseline_log_cum_hazard") is not None
        state["prediction"] = "log" if has_log else "0.11.0"
    obj.__dict__.update(state)


@dataclass
class _FGState:
    """Container for non-public fit artifacts (used by predict)."""

    cengroups: np.ndarray
    cengroup_event_times: np.ndarray
    G_at_event_times: np.ndarray  # (n_e, ncg)
    baseline_times: np.ndarray
    baseline_hazard_increments: np.ndarray  # (n_e,) hazard increments
    # log cumulative baseline hazard, kept when the increments underflow
    baseline_log_cum_hazard: np.ndarray | None = None
    # How predict_cumulative_incidence computes: "log" for models fitted now,
    # "0.11.0" for models fitted or saved by 0.11.0, which predict exactly as
    # they did then. Set by the fit and the archive loader; for a pickled state
    # without it, by __setstate__ from whether a log baseline is present.
    prediction: str = "log"
    # The covariate values the baseline is at (None: zero). The fit centres
    # columns far from zero (_shift_centre) and predictions use X - x_centre,
    # since moving the baseline to X = 0 would cost the precision of a
    # linear predictor of the size of x_centre @ coef_.
    x_centre: np.ndarray | None = None
    # log Λ_0 = rel - offset, kept (None otherwise) where the linear
    # predictors that dominate the risk sets are too large for
    # baseline_log_cum_hazard to hold its O(1) part (_baseline_subdist_hazard).
    baseline_log_cum_hazard_offset: np.ndarray | None = None
    baseline_log_cum_hazard_rel: np.ndarray | None = None
    # The covariates (centred as for prediction) of the training subjects
    # whose linear predictors are the offsets, and per baseline time the row
    # of its subject (_offset_subjects); kept with the offset.
    baseline_offset_x: np.ndarray | None = None
    baseline_offset_at: np.ndarray | None = None
    # For contrast_var, in the solver's working unit (columns scaled by
    # 2**var_shift): the information, and R of a QR of the score residual
    # matrix U (robust_se only), so the sandwich is inv(I) R'R inv(I). None
    # for a model fitted or saved by an earlier version, or without a variance.
    var_information: np.ndarray | None = None
    var_score_factor: np.ndarray | None = None
    var_shift: np.ndarray | None = None
    # Where the information was recomputed on rotated columns
    # (_rechecked_information), the rotation: var_information and
    # var_score_factor are on the working columns times var_basis. None: no
    # rotation.
    var_basis: np.ndarray | None = None

    def __setstate__(self, state: dict) -> None:
        _restore_prediction_mode(self, state)


class FineGrayRegression(ConcordanceScoreMixin, BaseEstimator):
    """Fine-Gray subdistribution-hazard regression for competing risks.

    Fits the proportional subdistribution-hazards model of Fine & Gray
    (1999) via Newton-Raphson on the IPCW-weighted Breslow partial
    likelihood. Targets parity with R ``cmprsk::crr()`` defaults.

    Parameters
    ----------
    cause : int, default 1
        Cause-of-interest event code (cmprsk's ``failcode``).
    cencode : int, default 0
        Censoring event code (cmprsk's ``cencode``). Event codes must be
        non-negative integers, except this one.
    max_iter : int, default 10
        Maximum Newton iterations (cmprsk default).
    gtol : float, default 1e-6
        Convergence tolerance on the Newton step still to take, in standard
        errors (``sqrt(score' info^-1 score)``); it does not depend on the
        units of the covariates. The fit continues if the proposed step
        would lose more than half the curvature in its direction.
    robust_se : bool, default False
        If ``True``, ``var_`` and ``se_`` are the robust sandwich variance of
        Fine & Gray (1999), the variance ``cmprsk::crr`` reports. Each
        subject's score residual includes a term for estimating the censoring
        distribution in the weights, so this is not the robust variance of
        ``coxph`` on ``survival::finegray`` data (Geskus 2011), which treats
        the weights as known (comprisk 0.11.0 and earlier computed that one).
        The two agree without censoring and come closer as the sample grows. At
        the same coefficients it matches ``crr`` to machine precision with one
        censoring stratum when no observed time is 0 and tied times are exactly
        equal; with near-ties (times that differ by about 1e-9) our
        pre-release check found the two differing in the third digit. ``crr`` evaluates its
        censoring Kaplan-Meier curve at ``ftime * (1 - 100 * eps)``, so at time
        0 it counts a censoring at 0, and comprisk (the exact left limit) does
        not; with observed times at 0 the two fits can differ. With several
        censoring strata (``cengroup``), ``crr`` sums the censoring term over
        the events of the same stratum only; comprisk sums over all events, a
        first-order approximation that keeps each stratum's effect on the other
        strata's risk sets. The standard errors differ from ``crr``'s by under
        0.1% on the bundled test data; in 6,000 simulated data sets with very
        different censoring in two strata the median difference was 0.04% to
        0.22% and the largest 3% (``validation/review340/crr_cengroup_sim``).
        As in ``crr``, a censoring tied with a
        target event time enters the censoring term, although the weight at
        that time (``G`` just before it) does not see it. Moving it to just
        after that time can still change the size of the Kaplan-Meier step, and
        so later weights, the coefficients and both standard errors, slightly.
        This tie convention is ``crr``'s. It is not the exact derivative of the
        left-limit weights with respect to the subjects (on heavily tied data
        the two standard errors differ slightly, in the third significant digit
        in one example), but keeping it gives exact agreement with ``crr`` on
        tied data. comprisk does not follow ``crr``'s stratum sum, because that
        leaves out a term the weights depend on. When ``False``, ``se_`` is the
        model-based ``sqrt(diag(inv(info)))``. With separation along a
        combination of the columns (such as a factor whose reference level has
        no target events), a fit can report ``converged_`` True without a
        warning at the default ``separation_check``; the model-based standard
        errors are then huge, but the robust ones can look ordinary (0.4 to 1.0
        with coefficients near 30, against 1e6, on a 29-subject example), so
        they do not reveal it (``crr`` behaves the same).
        ``separation_check="thorough"`` warns on such a fit.
    separation_check : {"basic", "thorough"}, default "basic"
        How ``fit`` looks for separation: a combination of covariates along
        which the partial likelihood keeps increasing, so that some
        coefficients are infinite. ``"basic"`` checks each covariate and the
        fitted linear predictor ``X @ coef_``. ``"thorough"`` also searches for a
        separating combination of the columns, with a linear program over the
        risk sets. It finds
        cases ``"basic"`` misses, for example a categorical covariate whose
        reference level has no target events, but it makes ``fit`` slower
        (a Fine-Gray fit
        with 100,000 subjects and 30 columns took 5.3 s against 0.6 s in one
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
        columns (close to the rank check's cutoff), ``c @ var_ @ c`` for a
        contrast ``c`` along the near-dependence can lose all its digits,
        even its sign, because the stored matrix rounds that direction away.
        Use :meth:`contrast_var`, which does not go through the stored matrix.
    n_iter_ : int
    converged_ : bool
        When the partial likelihood keeps increasing along a single covariate
        or along the fitted linear predictor ``X @ coef_`` (separation), or,
        with ``separation_check="thorough"``, along another combination of
        covariates,
        ``fit`` warns (``ConvergenceWarning``). The warning can accompany
        ``converged_`` True, with ``coef_`` and ``se_`` where the iterations
        stopped. A standard error the information cannot resolve (flat
        along a combination of covariates) warns, gives NaN and
        ``converged_`` False.
        A coefficient beyond float64 in the unit of ``X`` leaves no estimate. ``fit`` warns,
        ``converged_`` is False, ``se_``, ``var_``, ``predict`` and ``score`` are NaN, and the
        cumulative incidence is 0 before the first target event and NaN from it on.
    log_likelihood_ : float
        Maximised partial log-likelihood at ``coef_``.
    log_likelihood_null_ : float
        Partial log-likelihood at ``beta = 0``.

    Examples
    --------
    >>> import numpy as np
    >>> from comprisk import FineGrayRegression, Surv
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> X = rng.normal(size=(n, 3))
    >>> time = rng.exponential(1.0, size=n) + 0.1
    >>> event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
    >>> y = Surv.from_arrays(event=event, time=time)
    >>> fg = FineGrayRegression().fit(X, y)
    >>> fg.coef_.shape
    (3,)
    """

    def __init__(
        self,
        *,
        cause: int = 1,
        cencode: int = 0,
        max_iter: int = 10,
        gtol: float = 1e-6,
        robust_se: bool = False,
        separation_check: Literal["basic", "thorough"] = "basic",
    ) -> None:
        self.cause = cause
        self.cencode = cencode
        self.max_iter = max_iter
        self.gtol = gtol
        self.robust_se = robust_se
        self.separation_check = separation_check

    def __setstate__(self, state: dict) -> None:
        """A model pickled before separation_check existed checks as it did then."""
        state.setdefault("separation_check", "basic")
        super().__setstate__(state)

    def fit(
        self,
        X,
        time=None,
        event=None,
        *,
        y=None,
        cengroup=None,
    ) -> FineGrayRegression:
        """Fit the Fine-Gray model.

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
            Censoring stratum for each subject (``cmprsk`` ``cengroup``).
            ``None`` (default) places all subjects in a single stratum.
            As in ``crr``, a stratum's censoring survival is 0 at times
            strictly later than the stratum's last observed time. Its
            subjects with a competing event then leave the later risk sets.

        Returns
        -------
        self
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
            raise ValueError(f"time/event length must match X.shape[0]={n}")
        if cengroup is None:
            cengroup_arr = np.zeros(n, dtype=np.int64)
        else:
            cengroup_arr = np.asarray(cengroup)  # any labels; strata by np.unique
            if cengroup_arr.shape[0] != n:
                raise ValueError("cengroup length must match X")

        event_internal, cause = recode_censoring(event_arr, self.cause, self.cencode)

        # Index cengroups 0..ncg-1
        cgs = np.unique(cengroup_arr)
        cg_index = np.searchsorted(cgs, cengroup_arr)

        if not np.any(event_internal == cause):
            raise ValueError(
                f"no subjects have event == cause ({self.cause}); "
                f"unique events seen: {sorted(np.unique(event_arr).tolist())}"
            )

        event_times = _build_event_time_grid(time_arr, event_internal, cause)
        if event_times.size == 0:
            raise ValueError("no positive-time cause-of-interest events; cannot fit")

        G_at_event_times = _km_censoring_left_limit(
            time_arr, event_internal, cengroup_arr, event_times
        )
        G_at_subject_times = np.empty(n, dtype=np.float64)
        for ki, cg in enumerate(cgs):
            mask = cengroup_arr == cg
            if not np.any(mask):
                continue
            G_subj_col = _km_censoring_left_limit(
                time_arr,
                event_internal,
                cengroup_arr,
                time_arr[mask].astype(np.float64),
            )[:, ki]
            G_at_subject_times[mask] = G_subj_col

        # The risk sets of the data (membership and centre), computed once.
        # Fit on columns centred where they are far from zero (ctx.centre);
        # coefficients, likelihood, score and information do not change. The
        # baseline stays at X = centre, and predictions use X - centre.
        ctx = RiskSetContext.build(
            time_arr, event_internal, cg_index, cause, event_times,
            G_at_event_times, G_at_subject_times, X=X,
        )  # fmt: skip
        centre = ctx.centre
        X_fit = _fit_design(X, centre, ctx.members)
        _check_rank(self, X_fit, ctx.members)
        beta, score, info, nll, n_iter, converged, shift = _newton_raphson_fg(
            X_fit, ctx, max_iter=self.max_iter, gtol=self.gtol
        )
        # A coefficient beyond float64 in the unit of X leaves no estimate to
        # take a variance, baseline or diagnostic at.
        beyond = _no_estimate(beta)

        # Variance: naive plug-in (default) or cluster-robust sandwich, taken
        # in the solver's working unit and brought back to the unit of X.
        if beyond:
            var_info, basis, eta_w, score_w = info, None, None, None
        else:
            var_info, basis, eta_w, score_w = _rechecked_information(beta, X_fit, ctx, info, shift)
        inv_info = _inverse_information(var_info)
        singular = not beyond and _unresolved_curvature(var_info, inv_info, basis is not None)
        short = None if singular else _stop_short(converged, score_w, inv_info, self.gtol)

        score_factor = None
        if beyond or singular:
            # no estimate, or no variance at it: every variance undefined
            var = np.full_like(inv_info, np.nan)
        elif self.robust_se:
            # the solver's working matrix: rows outside every risk set set to
            # 0 (no subject's score residual depends on them) and scaled
            X_w = X_fit if np.all(ctx.members) else np.where(ctx.members[:, None], X_fit, 0.0)
            beta_w, X_w = np.ldexp(beta, -shift), np.ldexp(X_w, shift)
            if basis is not None:
                # residuals on the rotated columns of the recomputed
                # information, at the fit's own linear predictors
                X_w = _rotate(X_w, basis)
            var, score_factor = self._cluster_robust_sandwich(beta_w, X_w, ctx, inv_info, eta=eta_w)
        else:
            var = inv_info
        if basis is not None and not singular:
            var = basis @ var @ basis.T
            var = (var + var.T) / 2
        # what contrast_var needs, in the working unit (None where var_ is NaN)
        keep = not (beyond or singular)
        var_parts = dict(
            var_information=var_info.copy() if keep else None,
            var_score_factor=score_factor if keep else None,
            var_shift=shift.astype(np.int64) if keep else None,
            var_basis=basis if keep else None,
        )
        se, var = _in_unit_of_x(var, shift)
        with np.errstate(over="ignore", invalid="ignore"):
            score = np.ldexp(score, -shift)
            info = np.ldexp(info, -(shift[:, None] + shift[None, :]))

        # Null log-likelihood at beta = 0 for likelihood-ratio tests.
        # The null likelihood does not depend on X; zeros keep its unused
        # score and information finite in any unit of X.
        nll0, _, _ = _negative_log_pl(np.zeros_like(beta), np.zeros_like(X_fit), ctx)

        # Breslow-type baseline subdistribution hazard, used by
        # predict_cumulative_incidence below.
        if beyond:
            bt, bdL, log_cum, parts = _undefined_baseline(ctx)
        else:
            bt, bdL, log_cum, parts = _baseline_subdist_hazard(beta, X_fit, ctx)
        converged = _diagnose_fit(
            self, X_fit, beta, ctx, nll, converged, singular=singular, short=short
        )
        self.coef_ = beta
        self.var_ = var
        self.se_ = se
        self.n_iter_ = int(n_iter)
        self.converged_ = bool(converged)
        self.log_likelihood_ = -float(nll)
        self.log_likelihood_null_ = -float(nll0)
        self.score_ = score
        self.information_ = info
        self.n_features_in_ = X.shape[1]

        self._state = _FGState(
            cengroups=cgs,
            cengroup_event_times=event_times,
            G_at_event_times=G_at_event_times,
            baseline_times=bt,
            baseline_hazard_increments=bdL,
            baseline_log_cum_hazard=log_cum,
            prediction="log",
            x_centre=centre if centre.any() else None,
            **_log_cum_parts_fields(parts),
            **var_parts,
        )
        record_feature_names(self, names_from)
        return self

    def _cluster_robust_sandwich(
        self,
        beta: np.ndarray,
        X: np.ndarray,
        ctx: RiskSetContext,
        inv_info: np.ndarray,
        eta: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fine & Gray (1999) sandwich ``I^-1 (sum_i u_i u_i') I^-1``, as ``cmprsk::crr``.

        ``u_i`` are the score residuals of :func:`_score_residuals`, including
        the term for the estimated censoring weights. Falls back to ``I^-1``
        if a weighted risk set is empty. Formed as ``B' B`` with
        ``B = U I^-1``, so it is exactly symmetric. Also returns ``R`` of a QR
        of ``U`` (``None`` in the fallback), from which :meth:`contrast_var`
        takes a contrast's variance without the stored matrix.
        """
        U = _score_residuals(beta, X, ctx, eta=eta)
        if U is None:
            return inv_info, None
        B = U @ inv_info
        return B.T @ B, np.linalg.qr(U, mode="r")

    def contrast_var(self, contrast) -> np.ndarray | float:
        """Variance of linear combinations of ``coef_``: ``C @ var_ @ C.T``.

        Computed from the information and the score residuals of the fit,
        not from the stored ``var_``, so it stays accurate (and
        non-negative) for a contrast along nearly dependent columns, where
        ``c @ var_ @ c`` can lose all its digits. With ``robust_se=True`` it is
        ``|R inv(I) c|^2``, with ``R`` from a QR of the score residual matrix;
        otherwise ``c' inv(I) c``, both by solving with ``I`` rather than
        inverting it.

        Parameters
        ----------
        contrast : array-like, shape (n_features,) or (k, n_features)

        Returns
        -------
        float for one contrast, ndarray of shape (k, k) for ``k``.

        A model fitted or saved by an earlier version has no factors, and
        this returns ``C @ var_ @ C.T``. NaN where ``var_`` is NaN.
        """
        check_is_fitted(self, "coef_")
        C = np.asarray(contrast, dtype=np.float64)
        one = C.ndim == 1
        C = np.atleast_2d(C)
        if C.ndim != 2 or C.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                f"contrast must have {self.coef_.shape[0]} columns, got shape {np.shape(contrast)}"
            )
        if not np.all(np.isfinite(C)):
            raise ValueError("contrast must be finite")
        state = self._state
        info = getattr(state, "var_information", None)
        if info is None:
            out = C @ self.var_ @ C.T
        else:
            Cw = np.ldexp(C, state.var_shift)  # the contrast in the working unit
            basis = getattr(state, "var_basis", None)
            if basis is not None:
                Cw = _rotate(Cw, basis)  # on the rotated columns of the information
            Y = np.linalg.solve(info, Cw.T)
            R = state.var_score_factor
            if R is None:
                out = Cw @ Y
                out = (out + out.T) / 2
            else:
                Z = R @ Y
                out = Z.T @ Z
        return float(out[0, 0]) if one else out

    def save(self, path, *, compress: bool = True) -> None:
        """Write the fitted model to ``path`` in comprisk's pickle-free format;
        see :meth:`CompetingRiskForest.save`. Load with :func:`comprisk.load`."""
        from comprisk._serialize import save_estimator

        save_estimator(self, path, compress=compress)

    def predict(self, X) -> np.ndarray:
        """Linear predictor ``X @ coef_``, a relative risk score.

        Not an absolute risk: use :meth:`predict_cumulative_incidence` for the
        cause-specific cumulative incidence. ``CompetingRiskForest.predict``
        is also a risk score (higher means higher risk), on a different scale.

        The score is ``X @ coef_`` as given, not centred: for a column far
        from zero relative to its spread (say values near 1e14), it keeps
        only about ``eps * |x| * |coef|`` of absolute resolution, so nearby
        rows can come out tied. :meth:`score` ranks rows by their exact
        linear predictors, and :meth:`predict_cumulative_incidence` works
        relative to the training centre; neither is affected.
        """
        X = validate_predict_X(self, X)
        return _linear_risk_score(X, self.coef_)

    def predict_cumulative_incidence(self, X, times=None) -> np.ndarray:
        """Predicted cumulative incidence ``F(t | x)``.

        Uses the cmprsk formula
        ``F(t|x) = 1 - exp(-Λ̂_0(t) * exp(x' β))`` where ``Λ̂_0`` is the
        cumulative baseline subdistribution hazard.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        times : array-like, optional
            Times at which to evaluate ``F``. Defaults to the cause-1
            event-time grid from training.

        Returns
        -------
        F : ndarray, shape (n_samples, n_times)

        Notes
        -----
        The linear predictor of a row (after subtracting the centre kept by
        the fit) is a float64 dot product when a bound on its rounding error
        is at most ``1e-9``. Otherwise, for example covariates of order
        ``1e17`` whose terms cancel to a linear predictor of order 1, it is
        computed exactly from the stored coefficients and rounded once. The
        arithmetic of the prediction then changes the cumulative incidence by
        at most about ``4e-10``; the baseline is the fit's, with the fit's
        own rounding.
        """
        X = validate_predict_X(self, X)
        state = self._state
        centre = state.x_centre
        cum_haz = _cumsum_ignoring_overflow(state.baseline_hazard_increments)
        if state.prediction == "0.11.0":
            return _predict_cif_v0_11_0(X @ self.coef_, times, state.baseline_times, cum_haz)
        eta = _relative_linear(X, [] if centre is None else [centre], self.coef_)
        return _predict_cif(
            eta, times, state.baseline_times, cum_haz, state.baseline_log_cum_hazard,
            _log_cum_parts(state), X, self.coef_, centre,
        )  # fmt: skip
