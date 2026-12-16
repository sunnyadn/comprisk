"""Joint Newton path for strictly positive Fine-Gray ridge penalties.

Use the existing risk-set factor in ordinary precision. For hard directions,
form the score again from the original observations and rational KM weights.
A score interval for model selection is independent of the sandwich SE.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from functools import cached_property
from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from comprisk._penalized_precision import _inverse
from comprisk._risk_sets import _centered_score, _stable_risk_sets

EPS = np.finfo(float).eps
ZERO = Decimal(0)


def dec(q):
    """Convert an input float or rational weight in the current context."""
    if isinstance(q, Fraction):
        return Decimal(q.numerator) / Decimal(q.denominator)
    if isinstance(q, Decimal):
        return q
    return Decimal.from_float(float(q))


class IterationLimitError(ArithmeticError):
    """The Newton budget for a single penalty was exhausted."""


def _cache_small(factory, cells):
    """Cache small repeated event scans only. Stream larger folds."""
    if cells > 65536:
        return factory
    rows = tuple(factory())
    return lambda: iter(rows)


def _residual_bound(gradient, noise, units, ridge):
    """Strong convexity bounds error by the standardized score norm over ridge."""
    return sum((abs(a) + noise) / u for a, u in zip(gradient, units, strict=True)) / ridge


def _risk_weights(ctx):
    """Reconstruct exact censoring weights only when more digits are needed."""
    t, group = ctx.time, ctx.cg_index
    remaining = np.bincount(group)
    g = [Fraction(1)] * len(remaining)
    gs = [None] * len(t)
    order = np.argsort(t, kind="stable")
    for here in np.split(order, np.flatnonzero(np.diff(t[order])) + 1):
        for i in here:
            gs[i] = g[group[i]]
        cases = here[ctx.is_cause[here]]
        if len(cases):
            w = np.array(t >= t[here[0]], dtype=int).astype(object)
            past = (t < t[here[0]]) & (ctx.event != ctx.cause) & (ctx.event != 0)
            for i in np.flatnonzero(past):
                j = group[i]
                if remaining[j] and gs[i]:
                    w[i] = g[j] / gs[i]
            yield cases, w
        for j, count in Counter(group[here[ctx.event[here] == 0]]).items():
            risk = int(remaining[j])
            g[j] *= Fraction(risk - count, risk)
        np.subtract.at(remaining, group[here], 1)


def _active_weights(ctx):
    """Iterate over cases and the subjects with positive censoring weights."""
    for cases, weights in _risk_weights(ctx):
        active = np.flatnonzero(weights)
        yield cases, active, weights[active]


def _grouped_score(ctx, risk):
    """Negative score in eta, using the same event boundaries as the fit.

    Sum contiguous blocks between event times before the cumulative sums.
    Rebuild censoring jumps from integer counts in the residual's precision.
    This avoids both a subject-by-event scan and rounding 1 - d/n near zero.
    """
    index = ctx.along
    dtype = risk.dtype

    def prefix(values, ends):
        # Each end is exclusive. A repeated boundary contributes no new mass.
        if not len(ends):
            return np.empty(0, dtype=dtype)
        bounds, inverse = np.unique(ends, return_inverse=True)
        starts = np.r_[0, bounds[:-1]]
        sums = np.fromiter((values[i:j].sum() for i, j in zip(starts, bounds, strict=True)), dtype)
        return np.cumsum(sums)[inverse]

    total = prefix(risk[index.order[::-1]], ctx.n - index.idx_e[::-1])[::-1]
    pieces = []
    depth = len(total) + len(index.competing)
    for k, idx, ie, valid, _, _, _ in index.competing:
        group = ctx.cg_index == k
        times, bins, counts = np.unique(ctx.time[group], return_inverse=True, return_counts=True)
        bins = bins.ravel()
        cens = np.bincount(bins[ctx.event[group] == 0], minlength=len(times))
        remain = np.cumsum(counts[::-1])[::-1]
        survival = np.empty(len(times) + 1, dtype=dtype)
        survival[0] = 1
        survival[1:] = np.cumprod((remain - cens).astype(dtype) / remain)
        survival[-1] = 0  # No follow-up beyond the stratum's last time.
        ge = survival[np.searchsorted(times, ctx.event_times)]
        past = risk[idx] / survival[np.searchsorted(times, ctx.time[idx])]
        total[valid] += ge[valid] * prefix(past, ie + 1)
        pieces.append((idx, past, ge))
        depth = max(depth, len(times) + len(total) + len(index.competing))

    step = index.d_e / total
    g = risk * np.r_[0, np.cumsum(step)][index.n_le] - ctx.is_cause
    for idx, past, ge in pieces:
        tail = np.r_[np.cumsum((ge * step)[::-1])[::-1], 0]
        g[idx] += past * tail[index.n_le[idx]]
    return g, depth


@dataclass
class Fit:
    """One path point and its pre-rounding score uncertainty."""

    coef: np.ndarray
    se: np.ndarray | None
    bic: tuple  # endpoints, including any unresolved support
    ambiguous: tuple
    precision: int  # Decimal digits, zero for binary64
    beta: np.ndarray  # unrounded raw coefficients for scoring
    error: np.ndarray  # raw coefficient-wise uncertainty before final cast
    dev: float | Decimal
    dev_error: float | Decimal


def _gram(root):
    """Bound the reduction depth on tall factors without storing every block."""
    if len(root) <= 1024:
        return root.T @ root
    mid = len(root) // 2
    return _gram(root[:mid]) + _gram(root[mid:])


def _newton_step(root, ridge, gradient):
    """Solve the regularized system. Keep the Cholesky factor for inference."""
    p = root.shape[1]
    # The condition number is at most 1 + ||root||_F**2 / ridge.
    # Avoid forming the normal equations when this bound is large.
    if (
        16 <= p <= 1024
        and 0 < ridge < np.inf
        and np.linalg.norm(root) <= np.sqrt(5000) * np.sqrt(ridge)
    ):
        h = _gram(root)
        h.flat[:: p + 1] += ridge
        if np.isfinite(h).all():
            chol = cho_factor(h, check_finite=False)
            return cho_solve(chol, gradient, check_finite=False), chol
    R = np.linalg.qr(np.vstack([root, np.sqrt(ridge) * np.eye(p)]), mode="r")
    return np.linalg.solve(R, np.linalg.solve(R.T, gradient)), None


class Ridge:
    """Risk sets, scaling and Newton steps for one data set."""

    def __init__(self, x, ctx, std, scale, tol, max_iter, power, *, compute_se=True):
        self.compute_se = compute_se
        self.ctx, self.x, self.std = ctx, x, std
        self.n, self.p = x.shape
        self.tol, self.max_iter = tol, max_iter
        self.anchor = np.flatnonzero(ctx.is_cause)[0]
        self.eidx = np.searchsorted(ctx.event_times, ctx.time[ctx.is_cause])
        self.count = len(self.eidx)
        # Every subject who enters any risk set is present at the first event.
        # A competing subject cannot return after the stratum leaves follow-up.
        # Use the same exact power-of-two units as the outer path. A range
        # and its event-count multiple can overflow before either is paired
        # with the small coefficient or error in the reciprocal unit.
        self.power = power
        members = np.ldexp(x[ctx.members], -power)
        self.spread = np.ptp(members, axis=0)
        self.keep = self.spread > 0
        self.scale = np.where(self.keep, scale, 1.0)
        self.lip = 2 * self.count * self.spread

    @cached_property
    def z(self):
        """The full-data CV scorer only needs ranges, never raw differences."""
        z = np.zeros((self.n, int(self.keep.sum())))
        k, power = self.keep, self.power[self.keep]
        rows = np.ldexp(self.x[self.ctx.members][:, k], -power)
        anchor = np.ldexp(self.x[self.anchor, k], -power)
        z[self.ctx.members] = (rows - anchor) / np.ldexp(self.scale[k], -power)
        return z

    def original_units(self, values):
        """Restore raw column ranges for Decimal arithmetic only."""
        return [dec(a) * (1 << int(k)) for a, k in zip(values, self.power, strict=True)]

    def dev_bound(self, coef, error):
        """Pair each covariate range with errors in the matching unit."""
        return self.lip @ np.ldexp(error, self.power) + self.eval_error(coef)

    def _budget(self):
        if self.steps >= self.max_iter:
            raise IterationLimitError
        self.steps += 1

    @cached_property
    def rational(self):
        """Unrounded design, penalty multipliers and score at the origin."""
        x = np.array([[Fraction(float(v)) for v in row] for row in self.x], dtype=object)
        x = x - x[self.anchor]
        m = x.sum(axis=0) / self.n
        var = ((x - m) ** 2).sum(axis=0) / self.n if self.std else np.array([Fraction(1)] * self.p)
        var[~self.keep] = Fraction(1)
        score = x[self.ctx.is_cause].sum(axis=0)
        for cases, weights in _risk_weights(self.ctx):
            score -= len(cases) * (np.array(weights, dtype=object) @ x) / sum(weights)
        return x, var, score

    def symmetry(self, j):
        """Prove beta_j=0 by invariance under a signed coordinate permutation."""
        x, var, _ = self.rational
        # Only claim a symmetry when it preserves every weighted denominator,
        # the summed case vector, and the penalty, all as rational numbers.
        x = x - x.sum(axis=0) / self.n
        unit = np.array([max(map(abs, col)) or Fraction(1) for col in x.T], dtype=object)
        z = x / unit
        penalty = var / unit**2
        total = z[self.ctx.is_cause].sum(axis=0)
        if total[j]:
            return False

        def masses(rows, w):
            out = Counter()
            for row, a in zip(rows, w, strict=True):
                if a:
                    out[tuple(row)] += a
            return out

        others = [i for i in range(self.p) if i != j]
        for a, b in [(j, j), *combinations(others, 2)]:
            if penalty[a] != penalty[b] or total[a] != total[b]:
                continue
            test = z.copy()
            test[:, [a, b]] = z[:, [b, a]]
            test[:, j] = -test[:, j]
            if all(masses(z, w) == masses(test, w) for _, w in _risk_weights(self.ctx)):
                return True
        return False

    def moments(self, b):
        """Return loss, gradient and a square root of the observed information."""
        eta = self.z @ b
        ctx = self.ctx
        stats = _stable_risk_sets(eta, self.z, ctx, drags=False, factor=True)
        loss = -stats.loglik(eta, ctx.is_cause, self.eidx)
        gradient = -_centered_score(self.z, ctx.time, ctx.is_cause, ctx.event_times, stats)
        return loss, gradient, stats.information

    def _loss(self, b):
        eta = self.z @ b
        return -_stable_risk_sets(eta, self.z[:, :0], self.ctx, drags=False).loglik(
            eta, self.ctx.is_cause, self.eidx
        )

    @cached_property
    def _extended_design(self):
        """All penalties in a path use the same centring and scales."""
        f = np.longdouble
        if self.p > 512:
            return None
        raw = self.x[:, self.keep].astype(f, order="F")
        with np.errstate(over="ignore", invalid="ignore"):
            raw -= raw[self.anchor].copy()
            scale = np.std(raw, axis=0) if self.std else np.ones(raw.shape[1], dtype=f)
        if not np.all((scale > 1e-8) & (scale < 1e8)):
            return None
        # Standardization uses the cohort. Only risk-set members enter
        # scores and error bounds, just as in the double-precision design.
        raw[~self.ctx.members] = 0
        raw /= scale
        return raw, scale

    def _extended_residual(self, b, lam):
        """Recheck the rounded coefficients by grouped sums on moderate scales."""
        if self._extended_design is None:
            return np.inf
        f = np.longdouble
        eps = np.finfo(f).eps
        z, scale = self._extended_design
        t = (b / self.scale[self.keep]).astype(f) * scale
        eta = z @ t
        if not np.isfinite(eta).all() or np.max(abs(eta)) > 40 or np.max(abs(z)) > 100:
            return np.inf
        risk = np.exp(eta)
        g, depth = _grouped_score(self.ctx, risk)
        # Contiguous column sums and within-time totals use NumPy's partial
        # pairwise reduction. The remaining scans run over distinct times.
        depth += 8 * self.n.bit_length() + 32
        r = self.n * f(lam)
        grad = (z * g[:, None]).sum(axis=0) + r * t
        bound = (
            eps
            * 16
            * (depth + self.p + 10)
            * (1 + np.max(abs(z) @ abs(t)))
            * (self.count * np.ptp(z, axis=0) + r * abs(t))
        )
        return float(
            np.sqrt(np.sum((abs(grad) + bound) ** 2)) / r * np.max(self.scale[self.keep] / scale)
        )

    def _factor_sd(self, root, lam, b, chol=None):
        """Return sandwich errors, independent of the coefficient stopping test."""
        scale = self.scale[self.keep]
        r = self.n * lam
        se = np.zeros(self.p)
        if not root.size:
            return se
        limit = 64 * EPS * max(root.shape) * 1e5 / r
        if chol is not None:
            sd = np.linalg.norm(cho_solve(chol, root.T, check_finite=False), axis=1)
            if np.all(sd > limit * np.linalg.norm(root)):
                se[self.keep] = sd / scale
                return se
        _, s, V = np.linalg.svd(root, full_matrices=False)
        sd = np.linalg.norm((s / (s * s + r))[:, None] * V, axis=0)
        reliable = sd > limit * s[0]
        if self.p <= 12 and not reliable.all():
            with localcontext(Context(prec=96)):
                v, sets = self.decimal_design()
                original = np.array([dec(x) for x in self.expand(b)])
                H = self.decimal_eval(sets, original, True)[2]
                return self._decimal_sd(sets, original, H, dec(lam) * self.n * v)
        se[self.keep] = np.where(reliable, sd / scale, np.nan)
        return se

    def fast(self, lam, init):
        """Try the factored double-precision Newton step."""
        r = self.n * lam
        scale = self.scale[self.keep]
        b = init[self.keep] * scale
        p = len(b)
        if p == 0:
            return None
        prev = np.inf
        for _ in range(min(self.max_iter, 40)):
            self._budget()
            loss, g, root = self.moments(b)
            g += r * b
            move, chol = _newton_step(root, r, g)
            change = np.max(abs(move)) / (1 + np.max(abs(b)))
            if change <= 2e-13 or (change < 1e-7 and change >= prev):
                # Floating point allowance for design, dot products, weights and sums.
                # This engineering estimate is not interval arithmetic.
                norm = np.linalg.norm
                eta_mag = np.max(abs(self.z) @ abs(b))
                allowance = (
                    EPS
                    * 8
                    * (self.n + p + len(self.ctx.event_times) + 10)
                    * (1 + eta_mag)
                    * (self.count * np.ptp(self.z, axis=0) + r * abs(b))
                )
                distance = (norm(g) + norm(allowance)) / r
                if (
                    chol is None
                    and np.isfinite(distance)
                    and distance > 1e-10
                    and root.shape[0] >= p
                ):
                    # Along a segment of length d, each normalized risk weight
                    # is bounded below by exp(-diameter*d) times its initial value.
                    # Weighted variance is a minimum over centers, so the same
                    # lower bound applies to information, before adding ridge.
                    diameter = norm(np.ptp(self.z, axis=0))
                    s = np.linalg.svd(root, compute_uv=False)
                    floor = max(0.0, s[-1] - 64 * EPS * max(root.shape) * s[0]) ** 2
                    for _ in range(3):
                        local = (
                            r + floor * np.exp(-min(700.0, diameter * distance))
                            if diameter * distance < 700
                            else r
                        )
                        distance = min(distance, (norm(g) + norm(allowance)) / local)
                # Recheck the returned point before paying for a new solve.
                limit = min(1e-8 * (1 + norm(b)), np.min(abs(b)) * min(1e-5, self.tol))
                recheck = change <= 2e-13
                if recheck and distance >= limit:
                    distance = min(distance, self._extended_residual(b, lam))
                if not (distance < limit and change <= 2e-13):
                    if self.p > 12:
                        return self.mixed(lam, self.expand(b), 72, check_initial=recheck)
                    return self.precise(lam, self.expand(b), 64)
                uncertain = tuple(np.flatnonzero(self.keep)[abs(b) <= distance].tolist())
                se = self._factor_sd(root, lam, b, chol) if self.compute_se else None
                coef = self.expand(b)
                err = np.zeros(self.p)
                err[self.keep] = distance / scale + 4 * EPS * abs(coef[self.keep])
                dev = 2 * loss
                de = self.dev_bound(coef, err)
                k = p - len(uncertain)
                bic = (dev + k * np.log(self.n) - de, dev + p * np.log(self.n) + de)
                return Fit(coef, se, bic, uncertain, 0, coef, err, dev, de)
            prev = change
            obj = loss + r * (b @ b) / 2
            step = 1.0
            for _ in range(40):
                trial = b - step * move
                f = self._loss(trial) + r * (trial @ trial) / 2
                if f <= obj - 1e-4 * step * (g @ move) + 64 * EPS * (1 + abs(obj)):
                    break
                step *= 0.5
            else:
                return None
            b = trial
            self.last = self.expand(b)
        return None

    def eval_error(self, coef):
        """Estimate forward error of the computed deviance."""
        return (
            32
            * EPS
            * (self.n + self.p + 2)
            * self.count
            * (1 + np.log(self.n) + self.spread @ np.ldexp(abs(coef), self.power))
        )

    def solve(self, lam, init=None, prec=None):
        """Solve one positive penalty with optional precision escalation."""
        self.steps = 0
        self.last = np.zeros(self.p) if init is None else init.copy()
        lam = float(lam)
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError("positive ridge only")
        if init is None:
            init = np.zeros(self.p)
        if not self.keep.any():
            z = np.zeros(self.p)
            dev = 2 * self._loss(np.empty(0))
            margin = self.eval_error(z)
            return Fit(
                z,
                z.copy() if self.compute_se else None,
                (dev - margin, dev + margin),
                (),
                0,
                z,
                z,
                dev,
                margin,
            )
        if prec is None:
            try:
                outcome = self.fast(lam, init)
            except np.linalg.LinAlgError:
                outcome = None
            if outcome is not None:
                return outcome
        if self.p > 12:
            return self.mixed(lam, init, prec or 72)
        return self.precise(lam, init, prec or 64)

    def expand(self, b):
        """Convert a working vector to original units."""
        v = np.zeros(self.p)
        v[self.keep] = b / self.scale[self.keep]
        return v

    def mixed(self, lam, init, prec, *, check_initial=False):
        """Refine wide fits via high precision gradients and a binary64 QR preconditioner."""
        with localcontext(Context(prec=prec)):
            raw = np.array([[dec(v) for v in row] for row in self.x], object)
            raw = raw - raw[self.anchor]
            units = np.full(self.p, Decimal(1))
            if self.std:
                centered = raw - raw.sum(axis=0) / self.n
                units[self.keep] = np.sqrt((centered[:, self.keep] ** 2).sum(axis=0) / self.n)
            r = dec(lam) * self.n
            z = raw / units
            z[:, ~self.keep] = ZERO
            z[~self.ctx.members] = ZERO
            cases = np.array([Decimal(int(c)) for c in self.ctx.is_cause])

            def risk_rows():
                for cases, active, weights in _active_weights(self.ctx):
                    yield Decimal(len(cases)), active, np.array([dec(w) for w in weights])

            scan = _cache_small(risk_rows, self.n * len(self.ctx.event_times))
            # Normalized exponentials can be shared across event times
            # when the dynamic range permits it.

            def value(t):
                eta = z @ t
                g = -cases
                loss = -(cases @ eta)
                shared_top = max(eta)
                shared = np.exp(eta - shared_top)
                for d, index, weight in scan():
                    top = shared_top
                    w = weight * shared[index]
                    if not w.any():
                        top = max(eta[index])
                        w = weight * np.exp(eta[index] - top)
                    if not w.any():
                        raise ArithmeticError("dynamic range lost in gradient")
                    total = w.sum()
                    g[index] += w * (d / total)
                    loss += d * (top + total.ln())
                return loss, g @ z + r * t

            origin = False
            t = np.array(
                [
                    ZERO if not k else dec(v) * u
                    for k, v, u in zip(self.keep, init, units, strict=True)
                ]
            )
            goal = Decimal(10) ** (-prec // 2)
            for _ in range(self.max_iter):
                self._budget()
                loss, g = value(t)
                noise = (
                    Decimal(10) ** (16 - prec) * (1 + max(abs(z).flat) * self.n) * (1 + max(abs(t)))
                )
                radius = (sum(abs(g)) + self.p * noise) / r
                if check_initial:
                    # Platforms with binary64 longdouble can use the same
                    # residual test here. A requested refinement always runs.
                    limit = min(
                        Decimal("1e-8") * (1 + max(abs(t))),
                        min(abs(t[self.keep])) * dec(min(1e-5, self.tol)),
                    )
                    if radius < limit:
                        break
                    check_initial = False
                if radius <= goal * (1 + max(abs(t))):
                    break
                if max(abs(g)) <= noise:
                    raise ArithmeticError("cannot resolve the mixed-precision gradient")
                root = self.moments(np.array(t[self.keep], float))[2]
                R = np.linalg.qr(np.vstack([root, float(r.sqrt()) * np.eye(len(root.T))]), mode="r")
                step = np.linalg.solve(R, np.linalg.solve(R.T, np.array(g[self.keep], float)))
                if not np.isfinite(step).all():
                    raise ArithmeticError("nonfinite correction")
                move = np.full(self.p, ZERO)
                move[self.keep] = [dec(a) for a in step]
                amount = Decimal(1)
                obj = loss + r * (t @ t) / 2
                for _ in range(60):
                    trial = t - amount * move
                    if (
                        value(trial)[0] + r * (trial @ trial) / 2
                        <= obj - amount * (move @ g) / 10000 + noise
                    ):
                        break
                    amount /= 2
                else:
                    raise ArithmeticError("unresolved correction")
                t = trial
            else:
                raise IterationLimitError
            if all(abs(x) <= radius for x in t):
                origin = not any(self.rational[2])
                if origin:
                    t[:] = ZERO
                    loss, g = value(t)
            b = t / units
            err = np.array(
                [
                    radius / u if k and not origin else ZERO
                    for u, k in zip(units, self.keep, strict=True)
                ]
            )
            unclear = tuple(j for j in range(self.p) if err[j] and abs(b[j]) <= err[j])
            coef = np.array(b, float)
            if not np.isfinite(coef).all() or any(
                y == 0 and abs(v) > a for y, v, a in zip(coef, b, err, strict=True)
            ):
                raise ArithmeticError("unrepresentable coefficient")
            se = None
            if self.compute_se:
                point = np.array(t[self.keep], float)
                se = self._factor_sd(self.moments(point)[2], lam, point)
            dev = 2 * loss
            de = sum(
                a * v for a, v in zip(self.original_units(self.lip), err, strict=True)
            ) + noise * (1 + abs(dev))
            k = sum(a != 0 for j, a in enumerate(b) if j not in unclear)
            logn = Decimal(self.n).ln()
            bic = dev + k * logn - de, dev + (k + len(unclear)) * logn + de
            return Fit(coef, se, bic, unclear, prec, b, err, dev, de)

    def validation_deviance(self, beta):
        """Only the loss is needed. Form one predictor per subject, not per risk set."""
        b = np.array([dec(v) for v in beta])
        anchor = np.array([dec(v) for v in self.x[self.anchor]])
        eta = np.array([(np.array([dec(v) for v in row]) - anchor) @ b for row in self.x])
        loss = ZERO
        for cases, idx, weights in _active_weights(self.ctx):
            shift = max(eta[idx])
            mass = sum(dec(w) * (v - shift).exp() for w, v in zip(weights, eta[idx], strict=True))
            loss += Decimal(len(cases)) * mass.ln() - (eta[cases] - shift).sum()
        return 2 * loss

    def decimal_design(self):
        """Return exact scales squared and a repeatable event iterator."""
        x, var, _ = self.rational
        raw = np.array([[dec(v) for v in row] for row in x], object)

        def sets():
            for cases, ix, weights in _active_weights(self.ctx):
                yield Decimal(len(cases)), raw[ix], raw[cases], np.array([dec(w) for w in weights])

        return np.array([dec(v) for v in var], object), _cache_small(
            sets, self.n * len(self.ctx.event_times) * self.p
        )

    @staticmethod
    def decimal_eval(sets, b, deriv):
        """Evaluate risk-centered loss and optional derivatives."""
        loss = ZERO
        grad = np.full(len(b), ZERO)
        H = np.full((len(b), len(b)), ZERO) if deriv else None
        for d, x, c, w in sets():
            u = x @ b
            a = x[np.argmax(u)]
            z = x - a
            ww = w * np.exp(z @ b)
            mass = ww.sum()
            loss += d * mass.ln() - ((c - a) @ b).sum()
            if deriv:
                prob = ww / mass
                center = prob @ z
                diff = z - center
                grad += d * center - (c - a).sum(axis=0)
                H += d * ((diff.T * prob) @ diff)
        return loss, grad, H

    def _decimal_sd(self, sets, b, information, penalty):
        # Sum squared influences. Forming inv @ information @ inv.T can
        # cancel twice along directions with almost no data curvature.
        try:
            inv = _inverse(information + np.diag(penalty))
            variance = np.full(self.p, ZERO)
            for count, x, _, w in sets():
                z = x - x[np.argmax(x @ b)]
                prob = w * np.exp(z @ b)
                prob /= prob.sum()
                influence = (z - prob @ z) @ inv.T
                variance += count * (prob @ (influence**2))
            sd = np.array([float(v.sqrt()) for v in variance])
            sd[self.keep & ((sd == 0) | ~np.isfinite(sd))] = np.nan
            return sd
        except (ArithmeticError, np.linalg.LinAlgError):
            return np.full(self.p, np.nan)

    def precise(self, lam, init, prec):
        """Solve small systems with precision set by input contrasts."""
        # Size precision to preserve both data contrasts and ridge curvature.
        _x, var, score = self.rational
        with localcontext(Context(prec=64)):
            nz = [abs(dec(s)) for s in score if s]
            mag = max([*self.original_units(self.spread), Decimal(1)])
            digits = max(0, (mag**2 / min(map(dec, var)) / dec(lam)).adjusted() + 1)
            tiny = max(0, (mag / min(nz)).adjusted() + 1) if nz else 0
        prec = max(prec, 56 + digits + tiny)
        with localcontext(Context(prec=prec)):
            v, sets = self.decimal_design()
            units = np.sqrt(v)
            r = Decimal(self.n) * dec(lam)
            penalty = r * v
            # The exact zero score solves the full strictly convex problem at zero.
            origin = not any(score)
            b = np.array(
                [
                    ZERO if origin or not keep else dec(t)
                    for t, keep in zip(init, self.keep, strict=True)
                ]
            )
            size = Decimal(self.n) * (1 + mag)
            for _ in range(self.max_iter):
                self._budget()
                loss, g, H = self.decimal_eval(sets, b, True)
                g += penalty * b
                M = H + np.diag(penalty)
                inv = _inverse(M)
                noise = (
                    Decimal(10) ** (18 - prec)
                    * (size + max(abs(penalty * b)))
                    * (1 + mag * sum(abs(b)))
                )
                bound = _residual_bound(g, noise, units, r)
                if (
                    origin
                    or max(abs(g)) <= noise
                    or bound <= Decimal(10) ** (-prec + 26 + digits) * (size + 1)
                ):
                    break
                delta = inv @ g
                step = Decimal(1)
                obj = loss + (penalty * b) @ b / 2
                for _ in range(80):
                    trial = b - step * delta
                    f = self.decimal_eval(sets, trial, False)[0] + (penalty * trial) @ trial / 2
                    if f <= obj - step * (g @ delta) / 10000 + noise:
                        break
                    step /= 2
                else:
                    raise ArithmeticError("line search")
                b = trial
            else:
                raise IterationLimitError
            if bound > Decimal("1e-14") * (1 + max(abs(b * units))):
                raise ArithmeticError("inadequate precision")
            error = np.array(
                [bound / u if k else ZERO for k, u in zip(self.keep, units, strict=True)]
            )
            unknown = []
            for j in range(self.p):
                if origin or not self.keep[j] or (abs(b[j]) <= error[j] and self.symmetry(j)):
                    b[j] = ZERO
                    error[j] = ZERO
                elif abs(b[j]) <= error[j]:
                    unknown.append(j)
            loss, _, H = self.decimal_eval(sets, b, self.compute_se)
            se = self._decimal_sd(sets, b, H, penalty) if self.compute_se else None
            coef = np.asarray(b, float)
            if not np.isfinite(coef).all() or any(
                f == 0 and z and j not in unknown
                for j, (f, z) in enumerate(zip(coef, b, strict=True))
            ):
                raise ArithmeticError("unrepresentable slope")
            dev = 2 * loss
            de = sum(
                w * a for w, a in zip(self.original_units(self.lip), error, strict=True)
            ) + noise * (1 + abs(dev))
            ndf = sum(z != 0 for j, z in enumerate(b) if j not in unknown)
            q = Decimal(self.n).ln()
            bic = (dev + ndf * q - de, dev + (ndf + len(unknown)) * q + de)
            return Fit(coef, se, bic, tuple(unknown), prec, b, error, dev, de)


def cv_interval(full, fit, full_dev, beta, *, refine=False):
    """Score the solution, including rounding into the full design's units."""
    if not refine:
        # The full design scores a rescaled binary64 vector. Bound both
        # the conversion from the unrounded fit and the final rescaling.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            scaled = np.ldexp(fit.coef, full.power)
            rounding = abs(beta - scaled) + EPS * abs(scaled)
            # Include underflow when the raw coefficient or error is subnormal.
            error = np.ldexp(
                np.asarray(fit.error, float) + 2 * np.finfo(float).smallest_subnormal, full.power
            )
            conversion = full.lip @ rounding
            margin = full.lip @ error + conversion + full.eval_error(fit.coef)
            train_dev = float(fit.dev)
            value = full_dev - train_dev
            margin += float(fit.dev_error) + 4 * EPS * (abs(full_dev) + abs(train_dev))
        # A loose fit bound may require a new solve, not another evaluation
        # of the same vector. The selector requests that only for contenders.
        if np.isfinite(margin) and conversion <= 1e-8 * (1 + abs(value)):
            return dec(value - margin), dec(value + margin)
    with localcontext(Context(prec=max(120, fit.precision))) as dc:
        lip = full.original_units(full.lip)
        margin = dec(fit.dev_error) + sum(w * dec(e) for w, e in zip(lip, fit.error, strict=True))
        val = full.validation_deviance(fit.beta) - dec(fit.dev)
        margin += Decimal(10) ** (18 - dc.prec) * (
            1 + abs(val) + sum(abs(dec(v)) * z for v, z in zip(fit.beta, lip, strict=True))
        )
        return val - margin, val + margin


def contenders(scores):
    """Return all indices whose score might reach the best upper endpoint."""
    with localcontext(Context(prec=180)):
        ceiling = min((dec(hi) for _, hi in scores.values()), default=None)
        return [j for j, (lo, _) in scores.items() if dec(lo) <= ceiling]
