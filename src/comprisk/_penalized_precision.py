"""Slow fallback for lost digits in penalized Fine-Gray checks."""

from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)

import numpy as np

from comprisk._risk_sets import _is_competing

# Use a fresh copy for each check. A caller's narrow exponent range can
# otherwise round both a nonzero score and its error allowance to zero.
_ARITHMETIC = Context(
    prec=80,
    rounding=ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow],
)


def _guard_digits(members, units, beta):
    """Keep small column differences and unit differences in log risk."""
    spread = members.max(axis=0) - members.min(axis=0)
    largest = Decimal(1)
    for col, width, unit, b in zip(members.T, spread, units, beta, strict=True):
        if width:
            # A shift by any reference row can put adjacent values a full
            # column width away from zero. The dot product can also cancel
            # large terms before we even choose the maximum-risk row.
            gaps = np.diff(np.unique(col))
            largest = max(largest, width / gaps.min(), width * abs(b) / unit)
    return spread, largest.adjusted() + 1


def _moments(raw, scale, beta, ctx, dc, *, information, log_mass=None):
    """Rebuild centered moments from input floats, before rounding the design.

    Use explicit risk sets only in the fallback. Center each set at its
    largest predictor, so a remote early censor adds no numerical offset.
    """
    x = np.array([[Decimal(float(v)) for v in row] for row in raw])
    units = np.array([Decimal(float(v)) for v in scale])
    b = np.array([v if isinstance(v, Decimal) else Decimal(float(v)) for v in beta])
    spread, guard = _guard_digits(x[ctx.members], units, b)
    dc.prec += guard
    p = len(b)
    score = np.full(p, Decimal(0))
    info = np.full((p, p), Decimal(0)) if information else None
    comp = _is_competing(ctx.event, ctx.cause) & (ctx.g_s > 0)
    for j, t in enumerate(ctx.event_times):
        cases = ctx.is_cause & (ctx.time == t)
        past = comp & (ctx.time < t) & (ctx.g_e[j, ctx.cg_index] > 0)
        idx = np.flatnonzero((ctx.time >= t) | past)
        weights = np.full(len(idx), Decimal(1))
        for k in np.flatnonzero(past[idx]):
            i = idx[k]
            weights[k] = Decimal(float(ctx.g_e[j, ctx.cg_index[i]])) / Decimal(float(ctx.g_s[i]))
        z = (x[idx] - x[idx[0]]) / units
        top = idx[np.argmax(z @ b)]
        z = (x[idx] - x[top]) / units
        eta = z @ b
        weights *= np.exp(eta)
        total = weights.sum()
        if log_mass is not None:
            # Failures have unit risk weight. Take the log before exp can underflow.
            log_mass.extend(eta[cases[idx]] + (Decimal(int(cases.sum())) / total).ln())
        weights /= total
        diff = z - weights @ z
        score += diff[cases[idx]].sum(axis=0)
        if information:
            info += int(cases.sum()) * ((diff.T * weights) @ diff)
    if information and np.any((spread > 0) & (info.diagonal() == 0)):
        # A varying column with only zero computed mass away from its
        # center cannot certify a zero standard error.
        raise np.linalg.LinAlgError
    return score, info, spread


def gradient(raw, scale, beta, ctx, ridge, *, failure_masses=False):
    """Smooth gradient, componentwise uncertainty and optional log masses.

    Even a zero after centering and summing in Decimal can hide a contrast.
    Allow for cancellation on the scale of within-column differences. Form the
    ridge residual and the allowance before converting to float, so changing
    the units of the input cannot underflow an intermediate product.
    """
    with localcontext(_ARITHMETIC) as dc:
        logs = [] if failure_masses else None
        score, _, spread = _moments(raw, scale, beta, ctx, dc, information=False, log_mass=logs)
        # Reserve twenty digits for sums and rounding.
        rounding = Decimal("1e-60")
        events = int(ctx.is_cause.sum())
        r = Decimal(float(ridge))
        values = np.empty(len(beta))
        error = np.empty_like(values)
        for j, s in enumerate(score):
            penalty = r * Decimal(float(beta[j]))
            size = events * spread[j] / Decimal(float(scale[j]))
            values[j] = penalty - s
            error[j] = rounding * (size + abs(penalty))
        error += np.finfo(float).eps * np.abs(values)
        return (
            values,
            np.nextafter(error, np.inf),
            None if logs is None else np.array(logs, dtype=float),
        )


def _inverse(a):
    """Invert a positive definite system after scaling its diagonal to one."""
    d = np.sqrt(a.diagonal())
    h = a / d[:, None] / d
    inverse = np.eye(len(a), dtype=object)
    for j in range(len(a)):
        pivot = h[j, j]
        if pivot <= 0:
            raise np.linalg.LinAlgError
        h[j] /= pivot
        inverse[j] /= pivot
        column = h[:, j].copy()
        column[j] = Decimal(0)
        h -= column[:, None] * h[j]
        inverse -= column[:, None] * inverse[j]
    return inverse / d[:, None] / d


def sandwich_sd(raw, scale, beta, ctx, correction):
    """Compute the sandwich on the original columns in higher precision.

    Solve the positive definite augmented system against the identity.
    The caller has already checked rank on a unit diagonal. Normalize
    *before* elimination to judge the residual in the same units.
    """
    with localcontext(_ARITHMETIC) as dc:
        _, info, _ = _moments(raw, scale, beta, ctx, dc, information=True)
        a = info + np.diag([Decimal(float(c)) for c in correction])
        m = _inverse(a)
        var = ((m @ info) * m).sum(axis=1)
        # Even the extra digits can run out in a small diagonal of a sandwich.
        # Reserve twenty digits for the solve and the final cancellation.
        magnitude = ((abs(m) @ abs(info)) * abs(m)).sum(axis=1)
        if np.any(var < magnitude * Decimal("1e-60")):
            raise np.linalg.LinAlgError
        sd = np.array(np.sqrt(var), dtype=float)
        if np.any((sd == 0) & (var > 0)):
            raise np.linalg.LinAlgError
        return sd
