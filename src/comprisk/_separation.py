"""Separation along a combination of columns: the sparse linear program
max sum_pairs (x_i - x_j).d s.t. x_j.d <= x_i.d (event i, j in its risk set),
|d| <= 1, with chained risk-set maxima in place of the pairs, then a float check."""

from __future__ import annotations

import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components

# Gaps within this many units in the last place of |x_i| . |d| + |x_j| . |d|
# count as ties in floating point; a strict gap must be _STRICT times larger.
_ULP = 64 * np.finfo(float).eps
_STRICT = 1e3
# Relative gaps snapped to exact ties before the check, largest first, and the
# rounds of re-snapping after a projection opens a new violation.
_SNAP = (1e-7, 1e-9, 1e-11, 0.0)
_SNAP_ROUNDS = 6
_REFINE = 2.0**-20
# Options of each solve with highs-ds, in the order tried. Not highs-ipm: it
# can run far past its time limit (seen: 11 minutes).
_SOLVERS = (
    {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    {},
)
# Tried next once a solver stops at a limit: without presolve there is no postsolve,
# after which the solvers with presolve crawled (20,000 to 100,000 people). The
# refinement after the tight solver's limit starts at the default tolerance.
_AFTER_LIMIT = {"presolve": False}
_REFINE_AFTER_LIMIT = _SOLVERS[1:]
# Per solve, _ITER[0] + _ITER[1] iterations per column (measured: at most 3.1).
# Near an optimum of 0 the tight solver can crawl (an infeasibility proof per
# iteration), so each check also has one deadline: _BUDGET[0] s + _BUDGET[1]
# units of _unit(A) for all its solves; the tight one and each refinement solve
# at most _TIGHT of it. Calibrated on one machine (an Apple M4).
_ITER = (1000, 10)
_BUDGET = (0.1, 6.0)
_TIGHT = (0.05, 3.0)


def _unit(A) -> float:
    """About the time in s of an ordinary first solve of the program with matrix
    ``A`` on an Apple M4 (measured: 0.8 to 1.7 times it, 2,000 to 100,000 people)."""
    rows, cols = A.shape
    return 4.2e-7 * A.nnz + 2.3e-7 * rows * cols**0.25


class _RiskSets:
    """The risk sets of :meth:`_PLAlong._extreme`: the suffix of ``order`` from
    ``idx_e[e]`` and, per competing stratum, the prefix of ``idx`` (finite
    inverse weight, ``ok``) up to ``last`` at the event times ``ev`` it reaches."""

    def __init__(self, index) -> None:
        self.n = index.n
        self.order = index.order
        self.idx_e = index.idx_e
        self.cause = index.cause_idx
        self.eidx = index.eidx
        self.d_e = index.d_e
        self.n_le = index.n_le
        self.strata = []
        for _, idx, ie, valid, ge, inv_g, _ in index.competing:
            keep = ge > 0.0
            if not keep.any():
                continue
            ok = np.isfinite(inv_g)
            self.strata.append((idx, ok, np.flatnonzero(valid)[keep], ie[keep]))

    def size(self) -> np.ndarray:
        """The number of subjects in each event time's risk set."""
        out = (self.n - self.idx_e).astype(np.float64)
        for _, ok, ev, last in self.strata:
            out[ev] += np.cumsum(ok)[last]
        return out

    def sums(self, Z: np.ndarray) -> np.ndarray:
        """The column sums of ``Z`` over each event time's risk set."""
        c = np.cumsum(Z[self.order][::-1], axis=0)[::-1]
        out = np.concatenate([c, np.zeros((1, Z.shape[1]))])[self.idx_e]
        for idx, ok, ev, last in self.strata:
            out[ev] += np.cumsum(Z[idx] * ok[:, None], axis=0)[last]
        return out

    def top(self, v: np.ndarray):
        """The largest ``v`` in each event time's risk set, and per source (the
        at-risk suffix, then each stratum) a subject holding its largest value
        and that value (-inf where empty)."""
        n = self.n
        w = v[self.order][::-1]
        acc = np.maximum.accumulate(w)
        new = np.r_[True, w[1:] > acc[:-1]]
        at = np.maximum.accumulate(np.where(new, np.arange(n), 0))
        val = np.append(acc[::-1], -np.inf)[self.idx_e]
        arg = np.append(self.order[::-1][at][::-1], -1)[self.idx_e]
        best = val.copy()
        sources = [(arg, val)]
        for idx, ok, ev, last in self.strata:
            u = np.where(ok, v[idx], -np.inf)
            acc = np.maximum.accumulate(u)
            new = np.r_[True, u[1:] > acc[:-1]]
            at = np.maximum.accumulate(np.where(new, np.arange(u.shape[0]), 0))
            s_arg = np.full(best.shape, -1)
            s_val = np.full(best.shape, -np.inf)
            s_arg[ev], s_val[ev] = idx[at[last]], acc[last]
            best = np.maximum(best, s_val)
            sources.append((s_arg, s_val))
        return best, sources

    def low_events(self, m: np.ndarray) -> np.ndarray:
        """Per subject, the smallest ``m`` (one per event time) over the event
        times whose risk set holds it (+inf if none)."""
        pre = np.append(np.inf, np.minimum.accumulate(m))
        out = pre[self.n_le]  # at risk at the event times up to its own time
        for idx, ok, ev, last in self.strata:
            at = np.full(idx.shape[0], np.inf)
            np.minimum.at(at, last, m[ev])
            suf = np.minimum.accumulate(at[::-1])[::-1]
            out[idx[ok]] = np.minimum(out[idx[ok]], suf[ok])
        return out


def _program(Z: np.ndarray, rs: _RiskSets):
    """``(c, A, npairs)``: ``min c.x`` s.t. ``A x <= 0`` over ``(d, u, v)``, with
    one largest value ``u`` per distinct suffix start and ``v`` per distinct
    prefix end of each stratum; ``npairs`` counts (event, other member) pairs."""
    p = Z.shape[1]
    size = rs.size()
    npairs = float(np.sum(size[rs.eidx] - 1.0))
    # sum over pairs (i, j) of (Z_i - Z_j) = sum_i |R_i| Z_i - sum_e d_e S_e
    obj = size[rs.eidx] @ Z[rs.cause] - rs.d_e @ rs.sums(Z)
    rows, cols, vals = [], [], []
    nrow = 0
    nvar = p

    def dense(r0, subj, sign):
        k = subj.shape[0]
        rows.append(np.repeat(np.arange(r0, r0 + k), p))
        cols.append(np.tile(np.arange(p), k))
        vals.append((sign * Z[subj]).ravel())

    def single(r, c, v):
        rows.append(np.asarray(r))
        cols.append(np.asarray(c))
        vals.append(np.broadcast_to(np.asarray(v, dtype=np.float64), np.shape(r)).copy())

    # at-risk suffixes: block b covers positions [start_b, start_{b+1})
    starts, block_of_e = np.unique(rs.idx_e, return_inverse=True)
    nb = starts.shape[0]
    u0 = nvar
    nvar += nb
    pos = np.arange(starts[0], rs.n)
    blk = np.searchsorted(starts, pos, side="right") - 1
    subj = rs.order[pos]
    k = subj.shape[0]
    dense(nrow, subj, 1.0)  # Z_j . d - u_b <= 0
    single(np.arange(nrow, nrow + k), u0 + blk, -1.0)
    nrow += k
    if nb > 1:  # u_{b+1} - u_b <= 0
        r = np.arange(nrow, nrow + nb - 1)
        single(r, u0 + np.arange(1, nb), 1.0)
        single(r, u0 + np.arange(nb - 1), -1.0)
        nrow += nb - 1
    ev_sub = rs.cause
    ev_e = rs.eidx
    k = ev_sub.shape[0]
    dense(nrow, ev_sub, -1.0)  # u_b(e) - Z_i . d <= 0
    single(np.arange(nrow, nrow + k), u0 + block_of_e[ev_e], 1.0)
    nrow += k
    # competing prefixes: block b covers positions (end_{b-1}, end_b]
    for idx, ok, ev, last in rs.strata:
        ends, block_of = np.unique(last, return_inverse=True)
        nb = ends.shape[0]
        v0 = nvar
        nvar += nb
        posn = np.flatnonzero(ok[: ends[-1] + 1])
        if posn.size:
            blk = np.searchsorted(ends, posn, side="left")
            k = posn.shape[0]
            dense(nrow, idx[posn], 1.0)  # Z_j . d - v_b <= 0
            single(np.arange(nrow, nrow + k), v0 + blk, -1.0)
            nrow += k
        if nb > 1:  # v_{b-1} - v_b <= 0
            r = np.arange(nrow, nrow + nb - 1)
            single(r, v0 + np.arange(nb - 1), 1.0)
            single(r, v0 + np.arange(1, nb), -1.0)
            nrow += nb - 1
        # the target events at the event times this stratum reaches
        b_of_e = np.full(rs.idx_e.shape[0], -1)
        b_of_e[ev] = block_of
        has = b_of_e[ev_e] >= 0
        k = int(has.sum())
        if k:
            dense(nrow, ev_sub[has], -1.0)  # v_b(e) - Z_i . d <= 0
            single(np.arange(nrow, nrow + k), v0 + b_of_e[ev_e[has]], 1.0)
            nrow += k
    A = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrow, nvar)
    )
    c = np.zeros(nvar)
    c[:p] = -obj / max(npairs, 1.0)
    return c, A, npairs


def _linprog(c, A, b, bounds, end, unit, solvers=None, refine=False):
    """``(x, tight_at_limit)``: ``x`` from the first of ``solvers`` (``_SOLVERS``) that solves
    ``min c.x`` s.t. ``A x <= b`` within ``_ITER`` iterations and before
    ``time.perf_counter()`` reaches ``end``, the tight solver (and, for a
    ``refine`` solve, every solver) also within ``_TIGHT`` (``unit`` from
    :func:`_unit`). ``_AFTER_LIMIT`` is tried next after the first limit; a
    ``refine`` solve stops at it. None if no solver succeeds."""
    tight_at_limit = after_limit = False
    queue = list(_SOLVERS if solvers is None else solvers)
    while queue:
        options = queue.pop(0)
        left = end - time.perf_counter()
        if left <= 0.0:
            break
        tight = "primal_feasibility_tolerance" in options
        if tight or refine:
            left = min(left, _TIGHT[0] + _TIGHT[1] * unit)
        limits = {"maxiter": _ITER[0] + _ITER[1] * A.shape[1], "time_limit": left}
        res = linprog(
            c, A_ub=A, b_ub=b, bounds=bounds, method="highs-ds", options={**options, **limits}
        )
        if res.status == 0:
            return res.x, tight_at_limit
        if res.status == 1:
            tight_at_limit = tight_at_limit or tight
            if refine:
                break
            if not after_limit:
                after_limit = True
                queue.insert(0, _AFTER_LIMIT)
    return None, tight_at_limit


def _strict(q: np.ndarray, k: np.ndarray, rs: _RiskSets) -> bool:
    """Whether some target event's subject ``i`` has a member ``j`` of its risk
    set with ``q_j + k_j < q_i - k_i``."""
    best, _ = rs.top(-(q + k))
    i = rs.cause
    return bool(np.any(-best[rs.eidx] < q[i] - k[i]))


def _solve(Z: np.ndarray, rs: _RiskSets):
    """The program's direction, refined once in units of ``_REFINE``; None if
    no solver succeeds before the check's deadline, False if there are no pairs
    or no target event's subject is above a member of its risk set beyond
    rounding in ``Z @ d``."""
    start = time.perf_counter()
    c, A, npairs = _program(Z, rs)
    if npairs <= 0 or not np.isfinite(c).all():
        return False
    p = Z.shape[1]
    free = [(None, None)] * (A.shape[1] - p)
    # One deadline for every solve of this check, the build of the program included.
    unit = _unit(A)
    end = start + _BUDGET[0] + _BUDGET[1] * unit
    x, tight_at_limit = _linprog(c, A, np.zeros(A.shape[0]), [(-1.0, 1.0)] * p + free, end, unit)
    if x is None:
        return None
    # One strict comparison separates, so screen d's largest gap against rounding,
    # not the optimum (a mean over pairs); _verified decides. An optimum of 0 can
    # still give d != 0, feasible only within the tolerances (a finite fit).
    d = x[:p]
    if not _strict(Z @ d, _ULP * (np.abs(Z) @ np.abs(d)), rs):
        return False
    # Solve again for the correction, scaled by 1 / _REFINE, from the residuals
    # left by the tolerances; a limit ends this and d goes to _verified as it is.
    # After the tight solver's limit, the others refine (it would crawl again).
    bounds = [((-1.0 - v) / _REFINE, (1.0 - v) / _REFINE) for v in d] + free
    solvers = _REFINE_AFTER_LIMIT if tight_at_limit else _SOLVERS
    y, _ = _linprog(c, A, -(A @ x) / _REFINE, bounds, end, unit, solvers, refine=True)
    if y is not None:
        x = x + _REFINE * y
    return x[:p]


def _violations(q: np.ndarray, tol: np.ndarray, rs: _RiskSets):
    """``(i, j)`` pairs, one per target event and source, where the largest
    ``q - tol`` in the risk set exceeds ``q_i + tol_i``."""
    _, sources = rs.top(q - tol)
    i = rs.cause
    lim = q[i] + tol[i]
    out = []
    for arg, val in sources:
        bad = val[rs.eidx] > lim
        out.append(np.c_[i[bad], arg[rs.eidx[bad]]])
    return np.concatenate(out) if out else np.zeros((0, 2), dtype=int)


def _union(edges: np.ndarray, new: np.ndarray, n: int) -> np.ndarray:
    """The distinct ``(i, j)`` rows of ``edges`` and ``new`` (subjects below
    ``n``) in lexicographic order, as ``np.unique(..., axis=0)`` gives them but
    sorted as one integer per pair (row-wise unique sorted 2 s of a check)."""
    key = np.unique(np.r_[edges, new].astype(np.int64) @ np.array([n, 1], dtype=np.int64))
    return np.c_[key // n, key % n]


def _tie_rows(Z, q, a, tau, edges, rs, members):
    """Rows ``Z_j - Z_r`` tying each subject to a representative of its class:
    subjects within ``tau`` (relative to ``|Z|.|d|``) in ``q`` among those that
    can reach the top of a risk set with a target event, joined by ``edges``."""
    lo = np.full(rs.idx_e.shape[0], np.inf)
    np.minimum.at(lo, rs.eidx, q[rs.cause] - tau * a[rs.cause])
    reach = (q + tau * a >= rs.low_events(lo)) & members
    reach[rs.cause] = True
    cand = np.flatnonzero(reach)
    cand = cand[np.argsort(q[cand], kind="stable")]
    link = np.diff(q[cand]) <= tau * (a[cand[1:]] + a[cand[:-1]])
    src = np.r_[cand[:-1][link], edges[:, 0]]
    dst = np.r_[cand[1:][link], edges[:, 1]]
    if src.size == 0:
        return np.zeros((0, Z.shape[1]))
    g = sparse.coo_matrix((np.ones(src.shape[0]), (src, dst)), shape=(rs.n, rs.n))
    _, label = connected_components(g, directed=False)
    used = np.zeros(rs.n, dtype=bool)
    used[src] = used[dst] = True
    sub = np.flatnonzero(used)
    _, first, inverse = np.unique(label[sub], return_index=True, return_inverse=True)
    T = Z[sub] - Z[sub[first[inverse]]]
    T = T[np.any(T != 0.0, axis=1)]
    return np.unique(T, axis=0) if T.shape[0] else T


def _verified(Z: np.ndarray, d0: np.ndarray, rs: _RiskSets, members: np.ndarray) -> bool:
    """Whether ``d0``, its near-ties snapped to exact ones by projection, has
    every target event's subject at the top of its risk set within ``_ULP`` and
    some member below by more than ``_STRICT`` times that, in floating point."""
    q0 = Z @ d0
    a0 = np.abs(Z) @ np.abs(d0)
    for tau in _SNAP:
        edges = _violations(q0, tau * a0, rs)
        d = d0
        for _ in range(_SNAP_ROUNDS):
            T = _tie_rows(Z, q0, a0, tau, edges, rs, members)
            d = d0 - np.linalg.pinv(T) @ (T @ d0) if T.shape[0] else d0
            q = Z @ d
            ulp = _ULP * (np.abs(Z) @ np.abs(d))
            new = _violations(q, ulp, rs)
            if new.shape[0] == 0:
                break
            edges = _union(edges, new, rs.n)
        else:
            continue
        if not np.max(np.abs(d), initial=0.0) > 0.0:
            continue
        if _strict(q, _STRICT * ulp, rs):
            return True
    return False


def jointly_separated(X: np.ndarray, index) -> bool | None:
    """Whether the partial likelihood indexed by ``index`` (a
    :class:`~comprisk._risk_sets._PLAlong`) keeps increasing along some combination
    of the columns of ``X``; None when the check did not finish (no solver
    solved the program within its limits), False when there is nothing to check
    or the columns scaled by powers of two are not finite."""
    members = index.enters
    if not members.any() or index.cause_idx.size == 0:
        return False
    with np.errstate(all="ignore"):
        Xm = X[members]
        # each column's standard deviation, as a power of two, without overflow
        top = np.frexp(np.max(np.abs(Xm), axis=0))[1]
        sd = np.ldexp(np.ldexp(Xm, -top).std(axis=0), top)
        keep = (sd > 0.0) & np.isfinite(sd)
        if not keep.any():
            return False
        # Scaled by powers of two, not centred, so that differences stay exact
        # for the check; the program, which only proposes a direction, is centred.
        Z = np.ldexp(X[:, keep], -np.frexp(sd[keep])[1])
        Z[~members] = 0.0
        Zc = Z - np.median(Z[members], axis=0)
        Zc[~members] = 0.0
        if not (np.isfinite(Z).all() and np.isfinite(Zc).all()):
            return False
        rs = _RiskSets(index)
        d0 = _solve(Zc, rs)
        if d0 is None or d0 is False:
            return d0
        return _verified(Z, d0, rs, members)
