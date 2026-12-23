"""Survival estimators and shared floating-point helpers."""

from __future__ import annotations

import functools
from fractions import Fraction

import numpy as np


def scale_by_power_of_two(weights) -> np.ndarray:
    """Scale weights so the largest magnitude lies in [0.5, 1).

    Multiplying by a power of two is exact in binary floating point (until
    a value underflows), so every product, sum and ratio formed from the
    scaled weights rounds exactly as it would from the original ones, and
    sums of the scaled weights cannot overflow.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return w
    largest = float(np.max(np.abs(w)))
    if largest == 0.0 or not np.isfinite(largest):
        return w
    # A weight far below the largest can underflow; callers send weights below
    # 2^-400 to exact arithmetic, so the rounded value is never relied on.
    with np.errstate(under="ignore"):
        return np.ldexp(w, -np.frexp(largest)[1])


def two_sum(a, b):
    """``(s, e)`` with ``s = fl(a + b)`` and ``a + b = s + e`` exactly (Knuth)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def two_product(a, b):
    """``(p, e)`` with ``p = fl(a * b)`` and ``a * b = p + e`` exactly (Dekker's
    product with Veltkamp splitting), for operands far from overflow."""

    def split(x):
        t = 134217729.0 * x  # 2**27 + 1
        hi = t - (t - x)
        return hi, x - hi

    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _finish_cif(cif, n_times: int, n_trees: int = 0):
    """Check a newly computed NumPy or CuPy CIF and correct upper rounding error.

    The survival product and the cumulative sum can each accumulate rounding
    error at every grid point. Allow for the hazard, survival update and CIF
    increment at each step, plus additions in the forest mean. Use the fitted
    grid length even when a caller asks for just the last point.
    """
    if not cif.size:
        return cif
    allowance = (4 * n_times + n_trees) * np.finfo(np.float64).eps
    high = float(cif.max())
    # Nonnegative increments cannot round below zero. These comparisons also
    # reject nonfinite values. Never apply this check to hazards or scores.
    if not (high <= 1.0 + allowance and float(cif.min()) >= 0.0):
        raise FloatingPointError("Computed cumulative incidence outside [0, 1]")
    if high > 1.0:
        cif.clip(0.0, 1.0, out=cif)
    return cif


def _exhausted_by_one_cause(cif, event_counts, at_risk, xp=np):
    """Set a CIF to exactly 1 where the counts prove it.

    Once every subject still at risk has an event (survival reaches 0) and
    all events so far are one cause, that cause's CIF is 1 - S = 1 exactly.
    The products and sums only reach 1 up to rounding (0.9999999999999999
    or 1.0000000000000002), which can reverse rankings between leaves.
    Decided from the integer counts, so probabilities that are close to 1
    but below it are left alone. Works on any leading batch axes.
    """
    d_any = event_counts.sum(axis=-2)
    exhausted = (at_risk > 0) & (d_any == at_risk)
    seen = xp.cumsum(event_counts, axis=-1) > 0
    one_cause = seen.sum(axis=-2) == 1
    done = xp.cumsum(exhausted & one_cause, axis=-1) > 0
    return xp.where(done[..., None, :] & seen, 1.0, cif)


def reverse_cumsum(arr: np.ndarray) -> np.ndarray:
    """Right-to-left cumulative sum: ``arr[i] = sum(arr[i:])``.

    Used to compute at-risk counts from per-time-bucket sample counts.
    """
    return np.cumsum(arr[::-1])[::-1].copy()


def _hazard(counts: np.ndarray, at_risk: np.ndarray) -> np.ndarray:
    """Discrete hazard ``counts / at_risk``, zero where ``at_risk == 0``."""
    return np.where(at_risk > 0, counts / np.where(at_risk > 0, at_risk, 1.0), 0.0)


def kaplan_meier_survival(at_risk: np.ndarray, d_any: np.ndarray) -> np.ndarray:
    """Kaplan-Meier survival curve evaluated just before each time bucket.

    Uses the left-continuous convention: ``surv[i]`` is the survival
    probability just before the i-th unique time, so ``surv[0] = 1``.
    """
    n_times = len(at_risk)
    surv = np.ones(n_times)
    if n_times > 1:
        surv[1:] = np.cumprod((1.0 - _hazard(d_any, at_risk))[:-1])
    return surv


def _time_bin_counts(
    time: np.ndarray, event: np.ndarray, unique_times: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (at_risk, d_any, t_indices) on the ``unique_times`` grid."""
    t_indices = np.searchsorted(unique_times, time)
    n_times = len(unique_times)
    n_at = np.bincount(t_indices, minlength=n_times).astype(np.float64)
    d_any = np.bincount(
        t_indices,
        weights=(event > 0).astype(np.float64),
        minlength=n_times,
    )
    return reverse_cumsum(n_at), d_any, t_indices


def nelson_aalen(time: np.ndarray, event: np.ndarray, unique_times: np.ndarray) -> np.ndarray:
    """Nelson-Aalen cumulative hazard function on ``unique_times``.

    Pre-condition: every value in ``time`` must appear in ``unique_times``.
    The ``np.searchsorted(..., side="left")`` call assumes exact membership;
    calling with a disjoint grid produces silent index errors.
    """
    at_risk, d_any, _ = _time_bin_counts(time, event, unique_times)
    return np.cumsum(_hazard(d_any, at_risk))


def aalen_johansen_from_counts(
    event_counts: np.ndarray,
    at_risk: np.ndarray,
    n_causes: int,
) -> np.ndarray:
    """Aalen-Johansen CIF from pre-aggregated counts on a shared time grid.

    Parameters
    ----------
    event_counts : ndarray, shape (n_causes, n_times)
        ``event_counts[k, t]`` = count of samples with ``event == k+1`` at
        time index ``t``. Any numeric dtype; cast to float64 internally.
    at_risk : ndarray, shape (n_times,)
        Number of samples at risk at each time index. Expected to be the
        reverse-cumulative-sum of per-bucket sample counts.
    n_causes : int

    Returns
    -------
    cif : ndarray, shape (n_causes, n_times), float64
    """
    ar = np.asarray(at_risk, dtype=np.float64)
    ec = np.asarray(event_counts, dtype=np.float64)
    d_any = ec.sum(axis=0)
    surv = kaplan_meier_survival(ar, d_any)
    n_times = ar.shape[0]
    cif = np.zeros((n_causes, n_times), dtype=np.float64)
    for k in range(n_causes):
        cif[k] = np.cumsum(surv * _hazard(ec[k], ar))
    return _finish_cif(_exhausted_by_one_cause(cif, ec, ar), n_times)


def aalen_johansen_from_counts_batched(
    event_counts: np.ndarray,
    at_risk: np.ndarray,
    n_causes: int,
) -> np.ndarray:
    """Vectorized Aalen-Johansen CIF over a leaf-axis batch.

    ``aalen_johansen_from_counts`` for every leaf at once: hazard = d/ar
    (zero where ar==0); KM survival is left-continuous (surv[..., 0]=1);
    per-cause CIF is cumsum_t(surv * d_k / ar).

    Parameters
    ----------
    event_counts : ndarray, shape (n_leaves, n_causes, n_times)
    at_risk      : ndarray, shape (n_leaves, n_times)
    n_causes     : int (kept for signature parity; inferred from shape)

    Returns
    -------
    cif : ndarray, shape (n_leaves, n_causes, n_times), float64
    """
    ar = np.asarray(at_risk, dtype=np.float64)  # (L, T)
    ec = np.asarray(event_counts, dtype=np.float64)  # (L, K, T)
    d_any = ec.sum(axis=1)  # (L, T)
    safe_ar = np.where(ar > 0, ar, 1.0)  # (L, T)
    h_any = np.where(ar > 0, d_any / safe_ar, 0.0)  # (L, T)

    n_times = ar.shape[1]
    surv = np.ones_like(ar)
    if n_times > 1:
        surv[:, 1:] = np.cumprod(1.0 - h_any[:, :-1], axis=1)

    h_k = np.where(ar[:, None, :] > 0, ec / safe_ar[:, None, :], 0.0)  # (L, K, T)
    cif = np.cumsum(surv[:, None, :] * h_k, axis=2)  # (L, K, T)
    return _finish_cif(_exhausted_by_one_cause(cif, ec, ar), n_times)


def nelson_aalen_from_counts(
    event_counts: np.ndarray,
    at_risk: np.ndarray,
    n_causes: int,
) -> np.ndarray:
    """Nelson-Aalen cause-specific CHF from pre-aggregated counts.

    Parameters
    ----------
    event_counts : ndarray, shape (n_causes, n_times)
        ``event_counts[k, t]`` = count of cause-``k+1`` events at time
        index ``t``. Any numeric dtype; cast to float64 internally.
    at_risk : ndarray, shape (n_times,)
        Number of samples at risk at each time index (reverse cumulative
        sum of per-bucket sample counts).
    n_causes : int

    Returns
    -------
    chf : ndarray, shape (n_causes, n_times), float64
        Cause-specific cumulative hazard. Right-continuous step function:
        ``chf[k, t]`` includes the hazard contribution from events at
        time index ``t``.
    """
    ar = np.asarray(at_risk, dtype=np.float64)
    ec = np.asarray(event_counts, dtype=np.float64)
    chf = np.zeros((n_causes, ar.shape[0]), dtype=np.float64)
    for k in range(n_causes):
        chf[k] = np.cumsum(_hazard(ec[k], ar))
    return chf


def leaf_counts_from_time_event(
    time: np.ndarray,
    event: np.ndarray,
    unique_times: np.ndarray,
    n_causes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cause event counts and at-risk counts on ``unique_times``.

    Pre-condition: every value in ``time`` must appear in ``unique_times``.

    Returns
    -------
    event_counts : ndarray, shape (n_causes, n_times), float64
    at_risk      : ndarray, shape (n_times,), float64
    """
    at_risk, _, t_indices = _time_bin_counts(time, event, unique_times)
    n_times = len(unique_times)
    event_counts = np.zeros((n_causes, n_times), dtype=np.float64)
    for k in range(n_causes):
        event_counts[k] = np.bincount(
            t_indices,
            weights=(event == (k + 1)).astype(np.float64),
            minlength=n_times,
        )
    return event_counts, at_risk


def nelson_aalen_cs(
    time: np.ndarray,
    event: np.ndarray,
    unique_times: np.ndarray,
    n_causes: int,
) -> np.ndarray:
    """Cause-specific Nelson-Aalen CHF for ``n_causes`` competing risks.

    Mirrors ``aalen_johansen`` in signature and pre-conditions — every
    value in ``time`` must appear in ``unique_times``.

    Returns
    -------
    chf : ndarray, shape (n_causes, len(unique_times)), float64
    """
    event_counts, at_risk = leaf_counts_from_time_event(time, event, unique_times, n_causes)
    return nelson_aalen_from_counts(event_counts, at_risk, n_causes)


def aalen_johansen(
    time: np.ndarray,
    event: np.ndarray,
    unique_times: np.ndarray,
    n_causes: int,
) -> np.ndarray:
    """Aalen-Johansen cumulative incidence function for ``n_causes`` risks.

    Pre-condition: every value in ``time`` must appear in ``unique_times``.

    Returns
    -------
    cif : ndarray, shape (n_causes, len(unique_times))
    """
    event_counts, at_risk = leaf_counts_from_time_event(time, event, unique_times, n_causes)
    return aalen_johansen_from_counts(event_counts, at_risk, n_causes)


@functools.lru_cache(maxsize=8)
def _integer_spans(time_grid: bytes) -> tuple[tuple[int, ...], int]:
    """``(spans, scale)`` with ``spans[j] / scale`` exactly the time from grid
    time j to the last one. With one grid time the span is 1. Takes the float64
    grid as bytes, to cache the result over a forest's trees."""
    grid = [Fraction(t) for t in np.frombuffer(time_grid).tolist()]
    if len(grid) == 1:
        return (1,), 1
    widths = [grid[-1] - t for t in grid]
    scale = max(w.denominator for w in widths)
    return tuple(int(w * scale) for w in widths), scale


def _integrate_steps(events, at_risk, deaths, spans, n_causes) -> list[int]:
    """Numerators of the integrated CIFs over den = scale times the product of
    the at-risk counts so far; no gcd per step. Returns ``acc + [den]``."""
    acc = [0] * n_causes
    surv, den = 1, 1
    for ev, n, d, span in zip(events, at_risk, deaths, spans, strict=True):
        w = surv * span
        for k in range(n_causes):
            acc[k] = acc[k] * n + w * ev[k]
        surv *= n - d
        den *= n
        if surv == 0:
            break
    return [*acc, den]


def _leaf_numerators(event_counts, at_risk, time_grid):
    """Yield ``(leaf, numerators, den)`` for each leaf with an event: the
    integrated CIF of cause k is exactly ``numerators[k] / den``."""
    ec = np.asarray(event_counts, dtype=np.int64)
    ar = np.asarray(at_risk, dtype=np.int64)
    n_causes = ec.shape[1]
    spans, scale = _integer_spans(np.asarray(time_grid, dtype=np.float64).tobytes())
    d_any = ec.sum(axis=1)
    # A jump at grid index j counts for the time from t_j to the last grid time.
    leaf_of, col = np.nonzero((ar > 0) & (d_any > 0))
    if leaf_of.size == 0:
        return
    events = ec[leaf_of, :, col].tolist()
    risk = ar[leaf_of, col].tolist()
    deaths = d_any[leaf_of, col].tolist()
    span = [spans[j] for j in col.tolist()]
    leaves, starts = np.unique(leaf_of, return_index=True)
    bounds = [*starts.tolist(), leaf_of.size]
    for leaf, a, b in zip(leaves.tolist(), bounds[:-1], bounds[1:], strict=True):
        *acc, den = _integrate_steps(events[a:b], risk[a:b], deaths[a:b], span[a:b], n_causes)
        yield leaf, acc, den * scale


def integrated_cif_exact_leaves(event_counts, at_risk, time_grid, *, parts=False) -> np.ndarray:
    """Integrated Aalen-Johansen CIF of each cause and leaf, rounded once:
    counts of shape ``(n_leaves, n_causes, n_times)`` and
    ``(n_leaves, n_times)``, result ``(n_leaves, n_causes)``.

    With ``parts=True`` the result is ``(n_leaves, n_causes, 2)``: the
    rounded value and the rounded remainder, whose sum is within a relative
    2**-106 of the exact value. Forest means are rounded from these.
    """
    n_leaves, n_causes = np.shape(event_counts)[:2]
    out = np.zeros((n_leaves, n_causes, 2) if parts else (n_leaves, n_causes))
    for leaf, acc, den in _leaf_numerators(event_counts, at_risk, time_grid):
        values = [x / den for x in acc]  # int division rounds correctly
        if not parts:
            out[leaf] = values
            continue
        for k, (x, hi) in enumerate(zip(acc, values, strict=True)):
            p, q = hi.as_integer_ratio()
            out[leaf, k] = hi, (x * q - p * den) / (den * q)
    return out


def integrated_cif_exact_fractions(event_counts, at_risk, time_grid) -> list[Fraction]:
    """The exact integrated CIF of each cause for one leaf, as fractions."""
    ec = np.asarray(event_counts)[None]
    out = [Fraction(0)] * ec.shape[1]
    for _, acc, den in _leaf_numerators(ec, np.asarray(at_risk)[None], time_grid):
        out = [Fraction(x, den) for x in acc]
    return out
