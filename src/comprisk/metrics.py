"""Concordance-style metrics for competing-risks survival models.

This module provides three public functions:

* :func:`concordance_index_cr` - cause-specific concordance for competing
  risks (Wolbers et al. 2014), unweighted.
* :func:`concordance_index_uno_cr` - the same concordance weighted by the
  inverse probability of censoring (Wolbers et al. 2014, eq. 3.4).
* :func:`compute_uno_weights` - deprecated per-subject IPCW weights for the
  deprecated ``weights=`` argument; removed in 0.12.0.

References
----------
Wolbers, M., Blanche, P., Koller, M.T., Witteman, J.C.M., Gerds, T.A. (2014).
"Concordance for prognostic models with competing risks."
*Biostatistics* 15(3): 526-539.

Uno, H., Cai, T., Pencina, M.J., D'Agostino, R.B., Wei, L.J. (2011).
"On the C-statistics for evaluating overall adequacy of risk prediction
procedures with censored survival data."
*Statistics in Medicine* 30(10): 1105-1117.

Cole, S.R., Hernan, M.A. (2008). "Constructing inverse probability
weights for marginal structural models."
*American Journal of Epidemiology* 168(6): 656-664.
"""

from __future__ import annotations

import math
import warnings
from typing import NamedTuple

import numpy as np
from numba import njit

__all__ = [
    "compute_uno_weights",
    "concordance_index_cr",
    "concordance_index_uno_cr",
]


# Tolerance used for time-tie and estimate-tie detection in the Uno IPCW
# concordance. Implementation choice: any value in the range 1e-12..1e-6
# would be defensible for IEEE-754 double comparisons; 1e-9 was chosen
# empirically. Not from any specific publication.
_EPS_T = 1e-9


def concordance_index_cr(event, time, estimate, cause: int = 1) -> float:
    """Cause-specific concordance index for competing risks, unweighted.

    The Harrell-type estimator of Wolbers et al. (2009; 2014, Section 3.2). A
    pair ``(i, j)`` with ``event[i] == cause`` is usable when
    ``time[j] > time[i]`` (or ``j`` is censored at ``time[i]``), or when ``j``
    had a competing event at or before ``time[i]``: a subject with a competing
    event never experiences the event of interest, so it stays a comparator.
    A higher estimate at ``i`` is concordant, a lower one discordant, equal
    estimates count 1/2. It ignores censoring, so it is biased when censoring
    depends on time; :func:`concordance_index_uno_cr` is the IPCW version.

    Parameters
    ----------
    event : array-like of int
        Event/cause code per subject. ``0`` denotes censoring; ``cause``
        is the cause of interest; any other positive integer is a
        competing event.
    time : array-like of float
        Observed time (event or censoring) per subject.
    estimate : array-like of float
        Predicted risk score for the cause of interest. Higher values
        should indicate higher risk.
    cause : int, default 1
        The cause of interest.

    Returns
    -------
    float
        The cause-specific concordance index. Rows with a NaN estimate are
        dropped. Returns ``0.5`` when there are no usable pairs, and also
        warns when there are no events of ``cause`` (however the causes are
        numbered).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 3))
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import concordance_index_cr
    >>> score = X[:, 0]  # any risk score, higher meaning earlier cause-1 event
    >>> c = concordance_index_cr(event, time, score, cause=1)
    >>> 0.0 <= c <= 1.0
    True
    """
    event = np.asarray(event)
    time = np.asarray(time, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    n = len(event)
    if n == 0:
        return 0.5

    c = _wolbers_cindex(time, event, estimate, cause, ipcw=False)
    return 0.5 if np.isnan(c) else c


# ---------------------------------------------------------------------------
# Kaplan-Meier of the censoring distribution
# ---------------------------------------------------------------------------


def _km_censoring_cr(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """KM survivor of the censoring distribution under competing risks.

    Treats every observation with ``event != 0`` as a non-censoring
    "event" (i.e. cause-of-interest *and* competing events both shrink
    the at-risk set without contributing to the censoring decrement).
    At a tied time ``t`` the events-first convention places non-
    censoring events just before ``t``, so the censoring decrement uses
    ``n_risk - d_event`` in the denominator.
    """
    n = len(time)
    if n == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    t_unique, inverse = np.unique(time, return_inverse=True)
    counts = np.bincount(inverse)
    n_risk = n - np.concatenate(([0], np.cumsum(counts)[:-1]))
    cens = np.bincount(inverse, weights=(event == 0))
    denom = n_risk - (counts - cens)  # events first: other outcomes leave before censoring
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(cens > 0, np.where(denom > 0, 1.0 - cens / denom, 0.0), 1.0)
    G = np.cumprod(factor)
    return t_unique, G


def _ghat_at(t_unique: np.ndarray, G: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Right-continuous KM survivor at each ``query`` time: ``1`` below the
    first knot, else ``G`` at the largest knot ``<= q``."""
    idx = np.searchsorted(t_unique, query, side="right") - 1
    out = np.ones(query.shape, dtype=float)
    has = idx >= 0
    out[has] = G[idx[has]]
    return out


def _ghat_minus(t_unique: np.ndarray, G: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Left-limit of the KM survivor at each ``query`` time.

    For a query time ``q``: if ``q`` is at or below ``t_unique[0]`` the
    left-limit is ``1.0``; otherwise it equals ``G`` at the largest knot
    strictly less than ``q``.
    """
    if t_unique.size == 0:
        return np.ones(query.shape, dtype=float)
    idx = np.searchsorted(t_unique, query, side="left")
    out = np.ones(query.shape, dtype=float)
    has_predecessor = idx > 0
    out[has_predecessor] = G[idx[has_predecessor] - 1]
    return out


def _choose_gmin_auto(g_event: np.ndarray, ess_frac: float, ess_min: int, eps: float) -> float:
    """ESS-truncation lower clip for the IPCW G distribution.

    Operates on the event-only G values: chooses the smallest sorted
    ``g_sorted[k]`` at which the upper-tail effective sample size
    ``(Σ w)^2 / Σ w^2`` (with ``w = 1 / max(g, eps)^2``) reaches the
    target ``max(ess_min, ceil(ess_frac * d))``.
    """
    g = g_event[np.isfinite(g_event)]
    d = g.size
    if d <= 1:
        return 0.0
    if g.min() >= 1.0 - 1e-12:
        return 0.0

    g_sorted = np.sort(g)
    w_desc = 1.0 / np.maximum(g_sorted, eps) ** 2

    ess_target = max(ess_min, math.ceil(ess_frac * d))
    ess_target = min(ess_target, d)

    cum_w = np.concatenate(([0.0], np.cumsum(w_desc)))
    cum_w2 = np.concatenate(([0.0], np.cumsum(w_desc * w_desc)))

    # Search k = 0 ... d - ess_target inclusive: the upper-tail set
    # g_sorted[k:] has size d - k >= ess_target.
    for k in range(0, d - ess_target + 1):
        sum_w = cum_w[d] - cum_w[k]
        sum_w2 = cum_w2[d] - cum_w2[k]
        if sum_w2 > 0:
            ess_k = (sum_w * sum_w) / sum_w2
            if math.isfinite(ess_k) and ess_k >= ess_target:
                return float(g_sorted[k])
    # Fall-through: pick the boundary k.
    return float(g_sorted[d - ess_target])


def compute_uno_weights(
    time,
    event,
    *,
    gmin: float | str = "auto",
    ess_frac: float = 0.20,
    ess_min: int = 20,
    eps: float = 1e-12,
    eps_keep: float | None = None,
) -> np.ndarray:
    """Per-observation IPCW weights using the KM censoring estimator (deprecated).

    Deprecated with ``concordance_index_uno_cr(weights=)``, the only place
    these weights were used; both will be removed in 0.12.0.

    For each subject ``i`` the weight is ``1 / G(time[i]^-)^2`` (Uno,
    2011) where ``G`` is the Kaplan-Meier estimate of the censoring
    distribution: only ``event == 0`` is censoring, and events of any cause
    are observed outcomes (events-first tie convention). The weights do not
    depend on how the causes are numbered. Subjects whose left-limit ``G`` falls
    below the chosen lower clip ``gmin`` keep the data row alive with a
    tiny ``eps_keep`` weight rather than being silently dropped.

    Parameters
    ----------
    time : array-like of float
        Observed time per subject.
    event : array-like of int
        Event/cause code per subject. ``0`` denotes censoring.
    gmin : float | {"auto", "none"}, default "auto"
        Lower clip for the censoring survivor. ``"none"`` disables
        gating; ``"auto"`` chooses an ESS-stable clip from the event-only
        ``G`` distribution (Cole & Hernán, 2008). A non-finite or
        negative numeric value is treated as ``0.0``.
    ess_frac : float, default 0.20
        Effective-sample-size fraction target for ``gmin="auto"``.
    ess_min : int, default 20
        Effective-sample-size minimum target for ``gmin="auto"``.
    eps : float, default 1e-12
        Floor used when squaring ``G`` to avoid division by zero.
    eps_keep : float, optional
        Weight assigned to gated-out rows. Defaults to
        ``np.finfo(np.float64).eps``.

    Returns
    -------
    np.ndarray
        ``float64`` array of length ``n``.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import compute_uno_weights
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     w = compute_uno_weights(time, event)
    >>> caught[0].category.__name__, w.shape
    ('FutureWarning', (200,))
    """
    warnings.warn(
        "compute_uno_weights is deprecated and will be removed in 0.12.0: "
        "concordance_index_uno_cr computes its own censoring weights.",
        FutureWarning,
        stacklevel=2,
    )
    time = np.asarray(time, dtype=float)
    event = np.asarray(event)
    n = time.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    eps_keep = float(np.finfo(np.float64).eps) if eps_keep is None else float(eps_keep)

    event_f = np.asarray(event, dtype=float)
    miss = np.isnan(time) | np.isnan(event_f)

    # KM survivor of censoring + left-limit at each subject's time.
    t_unique, G_at = _km_censoring_cr(time, event)
    G_left = _ghat_minus(t_unique, G_at, time)
    G_gate = np.where(miss, np.nan, G_left)

    # Decide gmin.
    if isinstance(gmin, str):
        if gmin == "none":
            gmin_used = 0.0
        elif gmin == "auto":
            mask_ev = (event != 0) & ~miss
            G_event = G_gate[mask_ev]
            gmin_used = _choose_gmin_auto(G_event, ess_frac, ess_min, eps)
        else:
            raise ValueError(f"unknown gmin={gmin!r}; expected float, 'auto', or 'none'")
    else:
        gmin_used = float(gmin)
        if not math.isfinite(gmin_used) or gmin_used < 0:
            gmin_used = 0.0

    w = np.zeros(n, dtype=np.float64)
    valid = ~np.isnan(G_gate)
    keep = valid & (G_gate >= gmin_used)
    drop = valid & ~keep

    if keep.any():
        Gsafe = np.maximum(G_gate[keep], eps)
        w[keep] = 1.0 / (Gsafe * Gsafe)
    if drop.any():
        w[drop] = eps_keep
    return w


# ---------------------------------------------------------------------------
# Uno IPCW cause-specific concordance
# ---------------------------------------------------------------------------


def concordance_index_uno_cr(
    event,
    time,
    estimate,
    *,
    cause: int,
    weights: np.ndarray | None = None,
    tau: float | None = None,
) -> float:
    """Cause-specific IPCW concordance index for competing risks.

    With ``weights=None`` (the default) this is the estimator of Wolbers et
    al. (2014), eq. 3.4: the pairs of :func:`concordance_index_cr` weighted by
    the inverse Kaplan-Meier probability of remaining uncensored, where only
    ``event == 0`` is censoring and competing events are observed events. It
    matches ``pec::cindex(..., cause=, cens.model="marginal")``. ``tau``
    restricts the cases to ``time <= tau``; comparators are not restricted.
    Cases whose censoring survival is 0 have no finite weight and are left
    out with a warning. Rows with a NaN estimate, time or event are dropped.

    Passing ``weights`` (per-subject IPCW weights such as
    :func:`compute_uno_weights` returns) is deprecated. The given weights are
    still used, with the earlier per-subject weighting: each case gets weight
    ``w_i`` and each competing comparator ``sqrt(w_i w_j)``, and two cases at
    the same time count as half a pair. It differs from the default only in
    those details and emits a ``FutureWarning``; it will be removed in 0.12.0.

    Parameters
    ----------
    event, time, estimate : array-like
        Per-subject event code, observed time, and predicted risk score
        for the cause of interest.
    cause : int
        Cause of interest (keyword-only).
    weights : np.ndarray, optional
        Per-subject IPCW weights for the earlier weighting. ``None`` (default)
        computes the Wolbers weights from ``time`` and ``event``.
    tau : float, optional
        Truncation time for the cases (``weights=None`` only).

    Returns
    -------
    float
        Concordance value, or ``NaN`` if there are fewer than two
        retained observations or the denominator is zero.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> time = rng.exponential(1.0, 200)
    >>> event = rng.integers(0, 3, 200)  # 0 = censored, 1 and 2 = competing causes
    >>> from comprisk import concordance_index_uno_cr
    >>> score = rng.normal(size=200)  # predicted cause-1 risk
    >>> c = concordance_index_uno_cr(event, time, score, cause=1)
    >>> 0.0 <= c <= 1.0
    True
    """
    if weights is None:
        return _wolbers_cindex(time, event, estimate, cause, tau=tau, ipcw=True)
    if tau is not None:
        raise ValueError("tau applies only with weights=None")
    warnings.warn(
        "concordance_index_uno_cr(weights=...) is deprecated and will be removed in 0.12.0; "
        "the given weights are used with the earlier per-subject weighting. Omit "
        "weights for the Wolbers et al. (2014) estimator, which computes its own "
        "censoring weights.",
        FutureWarning,
        stacklevel=2,
    )
    event = np.asarray(event)
    time = np.asarray(time, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    weights = np.asarray(weights, dtype=float)

    keep_mask = (
        (weights != 0)
        & ~np.isnan(time)
        & ~np.isnan(estimate)
        & ~np.isnan(np.asarray(event, dtype=float))
    )
    t = time[keep_mask]
    e = event[keep_mask]
    p = estimate[keep_mask]
    w = weights[keep_mask]
    n = t.size
    if n < 2:
        return float("nan")

    w1 = np.sqrt(w)
    is_case = e == cause
    is_cens = e == 0
    is_comp = (e > 0) & (e != cause)

    case_indices = np.flatnonzero(is_case)
    comp_indices = np.flatnonzero(is_comp)

    numer = 0.0
    denom = 0.0

    # ---- Branch A: case (i) vs comparator (j: t[j] > t[i] OR (t[j] == t[i]
    # AND j is censored)). Self is excluded automatically (case has e!=0,
    # so it is not in is_cens; the strict t[j] > t[i] handles the rest).
    for i in case_indices:
        ti = t[i]
        pi = p[i]
        wi = w[i]
        mask_j = (t > ti) | ((t == ti) & is_cens)
        if not mask_j.any():
            continue
        n_pairs = int(mask_j.sum())
        denom += 2.0 * wi * n_pairs
        p_j = p[mask_j]
        less = int((p_j < pi).sum())
        eq = int((p_j == pi).sum())
        numer += 2.0 * wi * less + wi * eq

    # ---- Branch B: tied case-times.
    if case_indices.size >= 2:
        order = np.argsort(t[case_indices], kind="stable")
        sorted_case = case_indices[order]
        sorted_t = t[sorted_case]
        d_total = sorted_case.size
        i_grp = 0
        while i_grp < d_total:
            j_grp = i_grp
            while j_grp + 1 < d_total and abs(sorted_t[j_grp + 1] - sorted_t[i_grp]) <= _EPS_T:
                j_grp += 1
            d = j_grp - i_grp + 1
            if d >= 2:
                grp = sorted_case[i_grp : j_grp + 1]
                w_grp = w[grp]
                p_grp = p[grp]
                sumW = float(w_grp.sum())

                # Tie mass: sum over rank-tied subgroups (within this
                # equal-time group) of (c - 1) * Σw over the subgroup.
                p_order = np.argsort(p_grp, kind="stable")
                sorted_p = p_grp[p_order]
                tieMass = 0.0
                k = 0
                while k < d:
                    L = k
                    while d > L + 1 and abs(sorted_p[L + 1] - sorted_p[L]) <= _EPS_T:
                        L += 1
                    c = L - k + 1
                    if c >= 2:
                        rank_w_sum = float(w_grp[p_order[k : L + 1]].sum())
                        tieMass += (c - 1) * rank_w_sum
                    k = L + 1

                denomTie = (d - 1) * sumW
                denom += denomTie
                numer += 0.5 * denomTie + 0.5 * tieMass
            i_grp = j_grp + 1

    # ---- Branch C: case (i) vs competing (j: time[j] <= time[i]).
    # Pair contribution multiplies BOTH endpoints by sqrt(w) — i.e. the
    # pair weight is sqrt(w_i) * sqrt(w_j), giving a symmetric form in i
    # and j. This differs from Branch A (asymmetric, weighted by w_i
    # alone) and is the convention used by the reference implementation
    # we benchmark against. The form is a natural extension of Uno
    # (2011) IPCW to the Wolbers (2009) competing-pair structure but
    # the specific sqrt-sqrt symmetrisation is an implementation choice
    # rather than a directly-cited published formula.
    if comp_indices.size > 0:
        t_comp = t[comp_indices]
        p_comp = p[comp_indices]
        w1_comp = w1[comp_indices]
        for i in case_indices:
            mask = t_comp <= t[i]
            if not mask.any():
                continue
            wj1 = w1_comp[mask]
            p_j = p_comp[mask]
            wi1 = w1[i]
            denom += 2.0 * wi1 * float(wj1.sum())
            less_term = float((wj1 * (p_j < p[i])).sum())
            eq_term = float((wj1 * (p_j == p[i])).sum())
            numer += 2.0 * wi1 * less_term + wi1 * eq_term

    if denom <= 0:
        return float("nan")
    return float(numer / denom)


# ---------------------------------------------------------------------------
# Wolbers et al. (2014) cause-specific concordance
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _fenwick_add(tree, r, v):
    n = tree.shape[0] - 1
    while r <= n:
        tree[r] += v
        r += r & (-r)


@njit(cache=True, nogil=True)
def _fenwick_prefix(tree, r):
    out = 0.0
    while r > 0:
        out += tree[r]
        r -= r & (-r)
    return out


@njit(cache=True, nogil=True)
def _wolbers_case_sums(order_asc, t, e, rank, n_rank, cause, is_case, w_c):
    """Per-case pair sums. For each case i: the A-pair concordance sum and
    count (comparators later, or censored at the same time), and the B-pair
    concordance and weight sums (competing events at or before T_i, each
    weighted by ``w_c[j]``). Concordance counts 1, ties in the score 1/2.
    """
    n = t.shape[0]
    sa = np.zeros(n)
    na = np.zeros(n)
    sb = np.zeros(n)
    wb = np.zeros(n)
    order_desc = order_asc[::-1]
    # A pairs: sweep times descending; at each time insert censored, query cases, insert the rest.
    cnt = np.zeros(n_rank + 1)
    pt = np.zeros(n_rank + 1)  # point mass per rank, for score ties
    total = 0.0
    k = 0
    while k < n:
        k2 = k
        while k2 + 1 < n and t[order_desc[k2 + 1]] == t[order_desc[k]]:
            k2 += 1
        for m in range(k, k2 + 1):
            j = order_desc[m]
            if e[j] == 0:
                _fenwick_add(cnt, rank[j], 1.0)
                pt[rank[j]] += 1.0
                total += 1.0
        for m in range(k, k2 + 1):
            i = order_desc[m]
            if is_case[i]:
                sa[i] = _fenwick_prefix(cnt, rank[i] - 1) + 0.5 * pt[rank[i]]
                na[i] = total
        for m in range(k, k2 + 1):
            j = order_desc[m]
            if e[j] != 0:
                _fenwick_add(cnt, rank[j], 1.0)
                pt[rank[j]] += 1.0
                total += 1.0
        k = k2 + 1
    # B pairs: sweep times ascending; insert competing events at a time, then query cases.
    cnt = np.zeros(n_rank + 1)
    pt = np.zeros(n_rank + 1)
    total = 0.0
    k = 0
    while k < n:
        k2 = k
        while k2 + 1 < n and t[order_asc[k2 + 1]] == t[order_asc[k]]:
            k2 += 1
        for m in range(k, k2 + 1):
            j = order_asc[m]
            if e[j] != 0 and e[j] != cause and w_c[j] > 0:
                _fenwick_add(cnt, rank[j], w_c[j])
                pt[rank[j]] += w_c[j]
                total += w_c[j]
        for m in range(k, k2 + 1):
            i = order_asc[m]
            if is_case[i]:
                sb[i] = _fenwick_prefix(cnt, rank[i] - 1) + 0.5 * pt[rank[i]]
                wb[i] = total
        k = k2 + 1
    return sa, na, sb, wb


@njit(cache=True, nogil=True)
def _wolbers_comparator_sums(order_asc, t, e, rank, n_rank, cause, is_case, w_a, w_c):
    """Per-comparator pair sums, the other half of the influence function: for
    each subject as an A-comparator the sums of ``w_a[i] * Q`` and ``w_a[i]``
    over its cases, and for each competing subject as a B-comparator the sums
    of ``w_c[i] * Q`` and ``w_c[i]``. Q = 1{r_i > r_j} + 1/2 1{r_i == r_j}.
    """
    n = t.shape[0]
    ja_q = np.zeros(n)
    ja_w = np.zeros(n)
    jb_q = np.zeros(n)
    jb_w = np.zeros(n)
    order_desc = order_asc[::-1]
    # A pairs: cases strictly earlier, or at the same time when the comparator is censored.
    cnt = np.zeros(n_rank + 1)
    pt = np.zeros(n_rank + 1)
    total = 0.0
    k = 0
    while k < n:
        k2 = k
        while k2 + 1 < n and t[order_asc[k2 + 1]] == t[order_asc[k]]:
            k2 += 1
        for m in range(k, k2 + 1):
            j = order_asc[m]
            if e[j] != 0:
                ja_q[j] = (total - _fenwick_prefix(cnt, rank[j])) + 0.5 * pt[rank[j]]
                ja_w[j] = total
        for m in range(k, k2 + 1):
            i = order_asc[m]
            if is_case[i]:
                _fenwick_add(cnt, rank[i], w_a[i])
                pt[rank[i]] += w_a[i]
                total += w_a[i]
        for m in range(k, k2 + 1):
            j = order_asc[m]
            if e[j] == 0:
                ja_q[j] = (total - _fenwick_prefix(cnt, rank[j])) + 0.5 * pt[rank[j]]
                ja_w[j] = total
        k = k2 + 1
    # B pairs: cases at or after the competing event.
    cnt = np.zeros(n_rank + 1)
    pt = np.zeros(n_rank + 1)
    total = 0.0
    k = 0
    while k < n:
        k2 = k
        while k2 + 1 < n and t[order_desc[k2 + 1]] == t[order_desc[k]]:
            k2 += 1
        for m in range(k, k2 + 1):
            i = order_desc[m]
            if is_case[i]:
                _fenwick_add(cnt, rank[i], w_c[i])
                pt[rank[i]] += w_c[i]
                total += w_c[i]
        for m in range(k, k2 + 1):
            j = order_desc[m]
            if e[j] != 0 and e[j] != cause and w_c[j] > 0:
                jb_q[j] = (total - _fenwick_prefix(cnt, rank[j])) + 0.5 * pt[rank[j]]
                jb_w[j] = total
        k = k2 + 1
    return ja_q, ja_w, jb_q, jb_w


class _WolbersSetup(NamedTuple):
    t: np.ndarray
    e: np.ndarray
    rank: np.ndarray
    order_asc: np.ndarray
    is_case: np.ndarray
    w_a: np.ndarray  # 1 / (G(T_i-) G(T_i)): A pairs, on the case
    w_c: np.ndarray  # 1 / G(T-): B pairs, on the case and on the competing comparator


def _wolbers_setup(time, event, estimate, cause, tau, ipcw) -> _WolbersSetup:
    """Drop rows with a NaN estimate, time or event, then build the censoring weights,
    score ranks and time order. No case is usable when fewer than two rows remain."""
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event)
    est = np.asarray(estimate, dtype=np.float64)
    keep = ~np.isnan(est) & ~np.isnan(time)
    if event.dtype.kind == "f":  # only float codes can be missing
        keep &= ~np.isnan(event)
    # Integer codes stay integers: a round trip through float64 would merge
    # codes above 2**53.
    t, e, est = time[keep], event[keep].astype(np.int64), est[keep]
    if ipcw:
        tu, G = _km_censoring_cr(t, e)
        gm = _ghat_minus(tu, G, t)
        gp = _ghat_at(tu, G, t)
    else:
        gm = gp = np.ones(t.size)
    with np.errstate(divide="ignore"):
        w_a = np.where(gm * gp > 0, 1.0 / (gm * gp), 0.0)
        w_c = np.where(gm > 0, 1.0 / gm, 0.0)
    if not np.any(e == cause):
        warnings.warn(
            f"no events of cause {cause} among the usable rows; the concordance index is undefined",
            RuntimeWarning,
            stacklevel=4,
        )
    is_case = (e == cause) & (t.size >= 2)
    if tau is not None:
        is_case &= t <= tau
    n_zero = int((is_case & (w_a <= 0)).sum())
    if n_zero:
        warnings.warn(
            f"{n_zero} case(s) of cause {cause} have zero estimated censoring "
            "survival (every remaining subject is censored at their time), so "
            "their weight is infinite and they are left out. Truncating with tau "
            "before that time avoids it.",
            RuntimeWarning,
            stacklevel=4,
        )
        is_case &= w_a > 0
    rank = (np.unique(est, return_inverse=True)[1] + 1).astype(np.int64)
    order_asc = np.argsort(t, kind="stable")
    return _WolbersSetup(t, e, rank, order_asc, is_case, w_a, w_c)


def _wolbers_cindex(
    time, event, estimate, cause: int, tau: float | None = None, ipcw: bool = True
) -> float:
    """Cause-specific concordance of Wolbers et al. (2014), eq. 3.4 (``ipcw=True``)
    or the unweighted Harrell-type version of Section 3.2 (``ipcw=False``).

    A pair (i, j) is usable when i has the event of interest at ``T_i <= tau``
    and either ``T_j > T_i`` (or j is censored at ``T_i``), or j had a
    competing event at or before ``T_i``. Competing-event subjects are kept as
    comparators: they never experience the event of interest. Concordant means
    ``estimate[i] > estimate[j]``; equal scores count 1/2. Weights use the
    Kaplan-Meier estimate ``G`` of the censoring distribution, where only
    ``event == 0`` is censoring: ``1 / (G(T_i-) G(T_i))`` for the first kind of
    pair and ``1 / (G(T_i-) G(T_j-))`` for the second. Matches
    ``pec::cindex(..., cause=, cens.model="marginal")``. Rows with a NaN
    estimate are dropped. Returns NaN when no pair is usable.
    """
    s = _wolbers_setup(time, event, estimate, cause, tau, ipcw)
    if not s.is_case.any():
        return float("nan")
    sa, na, sb, wb = _wolbers_case_sums(
        s.order_asc, s.t, s.e, s.rank, int(s.rank.max()), int(cause), s.is_case, s.w_c
    )
    c = s.is_case
    den = (s.w_a[c] * na[c] + s.w_c[c] * wb[c]).sum()
    if den <= 0:
        return float("nan")
    return float((s.w_a[c] * sa[c] + s.w_c[c] * sb[c]).sum() / den)


def _wolbers_influence(time, event, estimate, cause: int, tau: float | None = None):
    """Point estimate and per-subject influence of :func:`_wolbers_cindex`.

    Returns ``(C, phi)``: ``phi`` has one entry per row with a finite estimate
    and is scaled so that ``Var(C) = sum(phi**2) / n**2``. It has a pair term
    (the U-statistic part, censoring weights held fixed) and a censoring term
    that propagates the Kaplan-Meier estimate of ``G`` through every weight.
    Together they are the exact derivative of the estimator with respect to
    each subject's weight, tied censoring times included.
    """
    s = _wolbers_setup(time, event, estimate, cause, tau, ipcw=True)
    if not s.is_case.any():
        return float("nan"), np.zeros(s.t.size)
    t, e, is_case, w_a, w_c = s.t, s.e, s.is_case, s.w_a, s.w_c
    n = t.size
    n_rank = int(s.rank.max())
    sa, na, sb, wbs = _wolbers_case_sums(
        s.order_asc, t, e, s.rank, n_rank, int(cause), is_case, w_c
    )
    ja_q, ja_w, jb_q, jb_w = _wolbers_comparator_sums(
        s.order_asc, t, e, s.rank, n_rank, int(cause), is_case, w_a, w_c
    )
    case_n = np.where(is_case, w_a * sa + w_c * sb, 0.0)
    case_d = np.where(is_case, w_a * na + w_c * wbs, 0.0)
    comp_n = ja_q + w_c * jb_q
    comp_d = ja_w + w_c * jb_w
    D = case_d.sum()
    if D <= 0:
        return float("nan"), np.zeros(n)
    C = case_n.sum() / D
    phi_u = n * ((case_n + comp_n) - C * (case_d + comp_d)) / D

    # Censoring term. Pair (i, j) has weight 1/(G(T_i-) G(T_i)) (A) or
    # 1/(G(T_i-) G(T_j-)) (B); each endpoint carries mass (Q - C) w / D.
    knots, inv = np.unique(t, return_inverse=True)
    K = knots.size
    m_left = np.bincount(inv, weights=(case_n - C * case_d), minlength=K)
    m_left += np.bincount(inv, weights=w_c * (jb_q - C * jb_w), minlength=K)
    m_at = np.bincount(inv, weights=np.where(is_case, w_a * (sa - C * na), 0.0), minlength=K)
    m_left /= D
    m_at /= D
    # Mcum[u] = sum_{t >= u} m_at[t] + sum_{t > u} m_left[t]
    suffix_at = np.cumsum(m_at[::-1])[::-1]
    suffix_left = np.concatenate((np.cumsum(m_left[::-1])[::-1][1:], [0.0]))
    mcum = suffix_at + suffix_left
    counts = np.bincount(inv, minlength=K).astype(float)
    nrisk = n - np.concatenate(([0.0], np.cumsum(counts)[:-1]))
    d_event = np.bincount(inv, weights=(e != 0).astype(float), minlength=K)
    d_cens = np.bincount(inv, weights=(e == 0).astype(float), minlength=K)
    r_c = nrisk - d_event  # censoring risk set (events first)
    # Exact derivative of log(1 - h) with h = d_cens / r_c: each censoring
    # time carries 1 / (r_c - d_cens) = 1 / (r_c (1 - h)), which reduces to
    # the continuous-time 1 / r_c when censoring times are untied. Where
    # every remaining subject is censored, G drops to 0 and no later pair has
    # a finite weight, so the term is 0.
    left = r_c - d_cens
    ok = left > 0
    scale = np.zeros(K)  # n / (r_c - d_cens)
    scale[ok] = n / left[ok]
    dlam = np.zeros(K)
    dlam[ok] = d_cens[ok] / r_c[ok]
    gcum = np.cumsum(dlam * mcum * scale)
    gcum_prev = np.concatenate(([0.0], gcum[:-1]))
    cens = e == 0
    jump = mcum[inv] * scale[inv]
    phi_g = np.where(cens, jump - gcum[inv], -gcum_prev[inv])
    return C, phi_u + phi_g
