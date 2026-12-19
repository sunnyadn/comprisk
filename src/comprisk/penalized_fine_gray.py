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
For MCP and SCAD the thresholding rule is used only where it is valid
(Breheny & Huang 2011): at lower curvature, on a convex piece of the penalty;
elsewhere the update descends the penalized objective itself along the
coordinate to the local minimum reached by descent, and once a ``lambda`` has
converged each coordinate is searched along its whole length.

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

Verweij, P.J.M., van Houwelingen, H.C. (1993). "Cross-validation in
survival analysis." *Statistics in Medicine* 12(24):2305-2314.
"""

from __future__ import annotations

import numbers
import warnings
from dataclasses import dataclass
from decimal import Context, localcontext
from functools import partial
from typing import NamedTuple

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import lsq_linear
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_is_fitted

from comprisk import _joint_ridge as jr
from comprisk import _penalized_precision
from comprisk._risk_sets import (
    RiskSetContext,
    _event_residuals,
    _fit_design,
    _is_competing,
    _median_ref,
    _PLAlong,
    _psh_working,
    _robust_spread,
    _rounding,
    _stable_risk_sets,
    _unresolved,
)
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
    reject_masked,
    validate_predict_X,
)
from comprisk.fine_gray import (
    _baseline_subdist_hazard,
    _build_event_time_grid,
    _cumsum_ignoring_overflow,
    _km_censoring_left_limit,
    _log_cum_parts,
    _log_cum_parts_fields,
    _negative_log_pl,
    _no_estimate_text,
    _predict_cif,
    _predict_cif_v0_11_0,
    _relative_linear,
    _restore_prediction_mode,
    _undefined_baseline,
    _working_units,
)

__all__ = ["PenalizedFineGrayRegression"]

_VALID_PENALTIES = ("lasso", "ridge", "elasticnet", "mcp", "scad")
# With standardization, a column whose standard deviation is at most this
# fraction of its largest deviation from its median is constant up to rounding and is
# dropped. Relative, so a covariate in small units (sd 1e-9) is kept: the
# absolute floor of 1e-6 (ncvreg's) dropped it, silently, with coefficient 0.
_SCALE_FLOOR = 1e3 * np.finfo(float).eps
# Coordinate updates that move no linear predictor by more than this (and
# land within it of zero) are snapped to exactly zero -- a soft-threshold
# step at |z| just above the L1 boundary returns a value of size O(machine
# eps), which would otherwise spuriously inflate the active set and blow up
# the |beta|^-1 penalty-curvature term in the sandwich SE. The bound is on
# |b| * max_i |x_ij| (see _snap_to_zero), not on |b| alone: a covariate in
# units 2^40 times larger has a coefficient 2^40 times smaller, and an
# absolute bound snapped its first step (3e-12) to zero, after which the
# sweep saw no change and reported convergence at 0.
_NUMERICAL_ZERO = 1e-10


# ---------------------------------------------------------------------------
# Proximal / threshold operators
#
# Each returns the minimizer over ``b`` of
#     (v / 2) (b - z / v)^2  +  (l2 / 2) b^2  +  p_l1(|b|)
# where ``v`` is the working curvature, ``l1 = lambda * alpha`` the L1 weight
# and ``l2 = lambda * (1 - alpha)`` the ridge weight (elastic-net admixture).
# Completing the square in the quadratic part gives effective curvature
# ``v_eff = v + l2``. The MCP and SCAD closed forms are Breheny & Huang (2011)
# Eq. (3.6) (MCP) and Eq. (3.7) (SCAD), the working-curvature generalisation of
# their Eq. (2.6) with ``v_j`` taken as ``v_eff``. Those closed forms hold only
# while the scalar objective is convex: ``v_eff > 1 / gamma`` for MCP and
# ``v_eff > 1 / (gamma - 1)`` for SCAD (their ``gamma > 1 / v_j`` and
# ``gamma > 1 + 1 / v_j``). Below that curvature the scalar objective is not
# convex: it can have a second local minimizer away from zero even when
# ``|z| <= l1``, which the closed forms never return. The surrogate is only a
# local approximation, so there the coordinate descent follows the penalized
# objective itself along the coordinate instead (:func:`_coordinate_step`), and
# the closed forms below are used only above the bound.
# With the Fine-Gray working weights ``v_eff`` is often below the bound.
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


def _penalty_value(t: float, l1: float, gamma: float, kind: str) -> float:
    """MCP (``kind="mcp"``) or SCAD (``kind="scad"``) penalty at ``t >= 0`` with weight ``l1``."""
    if kind == "mcp":
        if t <= gamma * l1:
            return l1 * t - t * t / (2.0 * gamma)
        return gamma * l1 * l1 / 2.0
    if t <= l1:
        return l1 * t
    if t <= gamma * l1:
        return (2.0 * gamma * l1 * t - t * t - l1 * l1) / (2.0 * (gamma - 1.0))
    return (gamma + 1.0) * l1 * l1 / 2.0


def _prox_mcp(z: float, l1: float, l2: float, gamma: float, v: float) -> float:
    # Breheny & Huang 2011 Eq. (3.6), with effective curvature v_eff = v + l2
    # from the elastic-net ridge admixture; valid for v_eff > 1 / gamma.
    v_eff = v + l2
    if abs(z) <= l1:
        return 0.0
    if abs(z) <= gamma * l1 * v_eff:
        return _soft_threshold(z, l1) / (v_eff - 1.0 / gamma)
    return z / v_eff


def _prox_scad(z: float, l1: float, l2: float, gamma: float, v: float) -> float:
    # Breheny & Huang 2011 Eq. (3.7); valid for v_eff > 1 / (gamma - 1).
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

    @property
    def bound(self) -> float:
        """Minus the second derivative of MCP (``1 / gamma``) or SCAD's middle
        piece (``1 / (gamma - 1)``): the working curvature the closed-form
        updates need to exceed (Breheny & Huang 2011)."""
        return 1.0 / self.gamma if self.kind == "mcp" else 1.0 / (self.gamma - 1.0)

    def derivative(self, t, l1: float):
        """``p'(t)`` of the MCP/SCAD part with weight ``l1`` at ``t = |b| >= 0``
        (the right derivative at 0); scalar or array ``t``."""
        if self.kind == "mcp":
            return np.maximum(l1 - t / self.gamma, 0.0)
        return np.where(t <= l1, l1, np.maximum(self.gamma * l1 - t, 0.0) / (self.gamma - 1.0))

    def update(self, z: float, l1: float, l2: float, v: float) -> float:
        """Minimizer of the scalar surrogate plus penalty (the prox), valid
        above the curvature bound for MCP and SCAD."""
        if self.kind == "mcp":
            return _prox_mcp(z, l1, l2, self.gamma, v)
        if self.kind == "scad":
            return _prox_scad(z, l1, l2, self.gamma, v)
        return _prox_lasso(z, l1, l2, v)

    def low_curvature(self, l2: float, v: float) -> bool:
        """MCP/SCAD with effective curvature ``v + l2`` at or below the bound of
        Breheny & Huang (2011) (``1 / gamma`` for MCP, ``1 / (gamma - 1)`` for
        SCAD), where the closed-form update does not minimize the scalar objective."""
        if self.kind == "lasso":
            return False
        return v + l2 <= self.bound

    def piece_update(self, u: float, l1: float, l2: float, v: float, bj: float) -> float | None:
        """Below the curvature bound: zero where ``|u| <= l1`` holds a zero, or
        the surrogate's minimizer on the convex piece holding ``bj`` if it stays
        inside it (flat tail, SCAD's linear piece); else None (:func:`_local_search`)."""
        if bj == 0.0:
            return 0.0 if abs(u) <= l1 else None
        piece = self.convex_piece(bj, l1)
        if piece is None:
            return None
        sign, (left, right) = (1.0 if bj > 0.0 else -1.0), piece
        # the penalty is linear in |b| here: slope p'(left), plus the ridge part
        t_new = (sign * u - float(self.derivative(left, l1))) / (v + l2)
        return sign * t_new if left < t_new < right else None

    def piece_of(self, b: float, l1: float) -> tuple[float, float, bool] | None:
        """The piece ``(left, right, convex)`` of :meth:`pieces` holding ``|b|``
        strictly inside, else None (zero, or a knot)."""
        t = abs(b)
        for left, right, convex in self.pieces(l1):
            if left < t < right:
                return left, right, convex
        return None

    def convex_piece(self, b: float, l1: float) -> tuple[float, float] | None:
        """The piece ``(left, right)`` on which MCP/SCAD is convex holding ``b``
        strictly inside, else None."""
        piece = self.piece_of(b, l1)
        return piece[:2] if piece is not None and piece[2] else None

    def value(self, b: float, l1: float, l2: float) -> float:
        """Penalty at coefficient ``b``: the L1-type part plus the ridge part."""
        t = abs(b)
        sparse = l1 * t if self.kind == "lasso" else _penalty_value(t, l1, self.gamma, self.kind)
        return sparse + 0.5 * l2 * t * t

    def pieces(self, l1: float) -> list[tuple[float, float, bool]]:
        """MCP/SCAD pieces ``(left, right, convex)`` of ``|b|`` on which the penalty is quadratic.

        ``convex`` marks pieces where the penalty is convex (linear or flat),
        so the penalized objective, a convex loss plus it, is convex there.
        """
        tail = (self.gamma * l1, np.inf, True)
        if self.kind == "mcp":
            return [(0.0, self.gamma * l1, False), tail]
        return [(0.0, l1, True), (l1, self.gamma * l1, False), tail]

    def curvature_at(self, t: float, l1: float) -> float:
        """Minus the second derivative of the MCP/SCAD part at ``|b| = t``."""
        # MCP is curved on [0, gamma l1), SCAD on (l1, gamma l1)
        inside = (self.kind == "mcp" or l1 < t) and t < self.gamma * l1
        return self.bound if inside else 0.0

    def slope(self, t: float, l1: float, l2: float) -> float:
        """Right derivative of the MCP/SCAD penalty plus ridge part at ``|b| = t >= 0``."""
        return float(self.derivative(t, l1)) + l2 * t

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
        d = np.full(b.shape, l1) if self.kind == "lasso" else self.derivative(b, l1)
        out[nz] += d / b
        return out


# ---------------------------------------------------------------------------
# IPCW-weighted partial-likelihood working quantities
# ---------------------------------------------------------------------------


# How far a one-dimensional search towards infinity goes, as a change of the
# linear predictor of the subject with the largest |x_j| (|b| * max |x_j|), so
# it does not depend on the units of x. It is only a safety bound: separation,
# where the partial likelihood decreases for ever, is recognized exactly
# (:meth:`_PLAlong.tail_limit`). Without separation the minimizer is finite
# but can lie far out for that subject when the covariate's other values are
# close together (two subjects at 2^40, the rest at 0 and 1): there the bound
# is _TAIL_CAP changes of the linear predictor between the two closest values.
_TAIL_CAP = 1e8


class _Line:
    """The unpenalized objective along one coordinate, ``b -> (loss, loss', loss'')``.

    ``loss`` is ``-pl / n`` with the coefficient set to ``b``, convex in ``b``.
    Evaluations are cached, and so is the minimizer of ``loss`` alone on each
    side of zero (reused when only the penalty changes, as in
    :func:`_zero_lambda`). ``separated(sign)`` and ``limit(sign)`` are
    :meth:`_PLAlong.separated` and :meth:`_PLAlong.tail_limit` in that
    direction.
    """

    def __init__(
        self, evaluate, unit: float = 1.0, limit=None, separated=None, fine_unit: float = 0.0
    ) -> None:
        self._evaluate = evaluate
        self.unit = unit  # 1 / max |x_j|: a unit change of the linear predictor
        # 1 / the smallest gap between two values of x_j (0: not known)
        self.fine_unit = fine_unit
        self._limit_fn = limit
        self._separated_fn = separated
        self._limit: dict[float, float | None] = {}
        self._cache: dict[float, tuple[float, float, float]] = {}
        self._argmin: dict[float, float] = {}

    def __call__(self, b: float) -> tuple[float, float, float]:
        b = float(b)
        if b not in self._cache:
            self._cache[b] = self._evaluate(b)
        return self._cache[b]

    def separated(self, sign: float) -> bool:
        """Whether the loss decreases for ever as the coefficient goes to ``sign * inf``."""
        return self._separated_fn is not None and self._separated_fn(sign)

    def cap(self, sign: float) -> float:
        """Where a search towards ``sign * inf`` stops (``_TAIL_CAP``): in units
        of the largest subject's linear predictor under separation, else of the
        closest two subjects' (or the former, if further)."""
        if self.separated(sign):
            return _TAIL_CAP * self.unit
        return _TAIL_CAP * max(self.unit, self.fine_unit)

    def limit(self, sign: float) -> float | None:
        """Limit of the loss as the coefficient goes to ``sign * inf`` when it
        decreases there for ever (separation), else None."""
        if self._limit_fn is None:
            return None
        if sign not in self._limit:
            self._limit[sign] = self._limit_fn(sign)
        return self._limit[sign]

    def argmin(self, sign: float, start: float) -> float:
        """Minimizer ``t >= 0`` of ``loss(sign * t)`` (where the search stopped
        if there is none, see :meth:`limit`)."""
        if sign not in self._argmin:

            def deriv(t):
                g, h = self(sign * t)[1:]
                return sign * g, h

            self._argmin[sign] = _convex_min(deriv, 0.0, np.inf, start, self.unit, self.cap(sign))
        return self._argmin[sign]


def _convex_min(
    deriv, left: float, right: float, start: float, unit: float = 1.0, cap: float | None = None
) -> float:
    """Minimizer on ``[left, right]`` (``right`` may be inf) of a convex function.

    ``deriv(t)`` returns its first and second derivatives. Newton steps from
    ``start``, kept inside a bracket ``g(lo) < 0 < g(hi)`` that bisection (or
    doubling, towards an infinite ``right``) shrinks whenever a step would
    leave it. Without convexity it returns a point where the derivative
    changes sign from negative to positive, a local minimizer. ``unit`` is the
    coefficient change that moves the linear predictor by at most 1: the
    bracket grows in those units and stops at ``cap`` (default ``_TAIL_CAP``
    of them; see :meth:`_Line.cap`).
    """
    if cap is None:
        cap = _TAIL_CAP * unit
    if not deriv(left)[0] < 0.0:
        return left
    if np.isfinite(right) and not deriv(right)[0] > 0.0:
        return right
    lo, hi = left, right
    t = start if left < start < right else (left if np.isfinite(right) else max(start, left))
    for _ in range(200):
        g, h = deriv(t)
        if not np.isfinite(g) or g > 0.0:
            hi = t
        elif g < 0.0:
            lo = t
        else:
            return t
        if not np.isfinite(hi) and lo >= cap:
            return lo
        step = t - g / h if np.isfinite(g) and h > 0.0 else np.nan
        if lo < step < hi:
            t_new = step
        elif np.isfinite(hi):
            t_new = 0.5 * (lo + hi)
        else:
            t_new = max(2.0 * lo, lo + unit)
        if abs(t_new - t) <= 1e-12 * max(unit, abs(t)):
            return t_new
        t = t_new
    return t


def _concave_piece_min(fd, left: float, right: float, c: float, best_f: float) -> list[float]:
    """Candidate minimizers of ``F`` on ``[left, right]`` given ``F'' >= -c``.

    ``fd(t)`` returns ``(F(t), F'(t))``. On the middle piece of MCP or SCAD the
    penalized objective is a convex loss plus a concave quadratic, so its
    second derivative is at least ``-c`` (the penalty's curvature less the
    ridge part). Branch and bound: on an interval ``[a, b]``, ``F`` lies above
    ``F(a) + F'(a)(t - a) - c(t - a)^2 / 2`` and the same from ``b``, so an
    interval whose bound is not below the best value so far cannot contain a
    better point and is dropped. Otherwise it is split, and an interval where
    ``F'`` changes sign from negative to positive is searched by
    :func:`_convex_min`. Intervals are not split below ``1e-4`` of the piece;
    within that width the best point may be missed by a negligible amount.
    """
    pts = {left: fd(left), right: fd(right)}
    best_f = min(best_f, pts[left][0], pts[right][0])
    width = 1e-4 * (right - left)
    stack = [(left, right)]
    while stack:
        a, b = stack.pop()
        (fa, ga), (fb, gb) = pts[a], pts[b]
        d = b - a
        bound = max(min(fa, fa + ga * d - 0.5 * c * d * d), min(fb, fb - gb * d - 0.5 * c * d * d))
        if bound >= best_f - _rounding(best_f):
            continue
        if ga < 0.0 < gb:
            t = _convex_min(lambda t: (fd(t)[1], np.nan), a, b, 0.5 * (a + b), b - a)
            if t not in pts:
                pts[t] = fd(t)
                best_f = min(best_f, pts[t][0])
        if d <= width:
            continue
        mid = 0.5 * (a + b)
        if mid not in pts:
            pts[mid] = fd(mid)
            best_f = min(best_f, pts[mid][0])
        stack += [(a, mid), (mid, b)]
    return list(pts)


def _coordinate_step(
    penalty: _Penalty,
    u: float,
    l1: float,
    l2: float,
    v: float,
    bj: float,
    make_line,
    v_exact: float | None = None,
    exact: bool = False,
    search: bool = False,
    settle: float = 0.0,
) -> tuple[float, float | None]:
    """New value of one coefficient in the coordinate descent, and where a
    search towards infinity stopped if the flat tail beats every finite point
    along the coordinate (else None; see :func:`_line_search`).

    ``u`` and ``v`` define the quadratic surrogate of the partial likelihood
    in this coordinate (``(v / 2) b^2 - u b``), with ``v`` the diagonal working
    curvature (Simon et al. 2011). ``make_line()`` builds the partial
    likelihood itself along the coordinate (a :class:`_Line`) when a step
    needs it. ``v_exact`` is the exact second derivative when it was checked.

    The update is the closed-form minimizer of the surrogate plus penalty,
    except:

    * where ``v`` is more than 4 times ``v_exact`` or less than a quarter of it
      (the working curvature drops the risk sets' mean-square term, so with a
      covariate far from the risk-set means the steps crawl or overshoot), or
      with ``exact`` (after a sweep that raised the penalized objective, and
      for one sweep before convergence is accepted, see :func:`_fit_path`):
      the exact minimizer along the coordinate (for MCP and SCAD the local
      one, :func:`_local_search`, or, where it moves the coefficient by at
      most ``settle`` of itself, one exact Newton step, :func:`_settled_step`);
    * for MCP and SCAD below the curvature bound of Breheny & Huang (2011),
      where the quadratic surrogate plus penalty is not convex: zero where
      ``|u| <= l1`` holds it, the closed form on the convex piece of the
      penalty holding the coefficient if it stays there
      (:meth:`_Penalty.piece_update`), else the local minimum of the penalized
      objective itself that descent from the current value reaches
      (:func:`_local_search`);
    * with ``search``, and for a coordinate separated in either direction
      without a ridge part (the flat tail may beat any finite point, and the
      working curvature does not see the likelihood flatten): the minimum
      along the whole coordinate, :func:`_line_search`.

    The steps of a sweep are local on purpose. With correlated covariates the
    global minimum along the first coordinate visited, the others still at
    their warm start, can take up the signal the others share, and the descent
    then settles at a coordinate-wise minimum that is higher than the one
    local steps reach and that depends on the column order. The global
    search runs only once the local steps have converged (``search``, from
    :func:`_escape_step`), where the move it finds lowers the objective from
    that point.
    """
    unreliable = exact or (v_exact is not None and v_exact > 0.0 and not 0.25 <= v / v_exact <= 4.0)
    if penalty.kind == "lasso":
        if unreliable:
            return _convex_coordinate_min(make_line(), l1, l2, bj), None
        return penalty.update(u, l1, l2, v), None
    line = make_line()
    if search or (l2 == 0.0 and (line.separated(1.0) or line.separated(-1.0))):
        return _line_search(penalty, u, l1, l2, v, bj, line)
    if not unreliable:
        if not penalty.low_curvature(l2, v):
            return penalty.update(u, l1, l2, v), None
        b = penalty.piece_update(u, l1, l2, v, bj)
        if b is not None:
            return b, None
    elif exact and settle > 0.0:
        b = _settled_step(penalty, l1, l2, bj, line, settle)
        if b is not None:
            return b, None
    return _local_search(penalty, l1, l2, bj, line), None


def _settled_step(penalty: _Penalty, l1: float, l2: float, bj: float, line: _Line, settle: float):
    """The exact local step where little is left of it: zero held by the score
    within ``l1``, or one exact Newton step inside ``bj``'s piece (curved upwards)
    moving it by at most ``settle`` of itself; else None (:func:`_local_search`)."""
    _, g, h = line(bj)
    if not (np.isfinite(g) and np.isfinite(h)):
        return None
    if bj == 0.0:
        return 0.0 if abs(g) <= l1 else None
    sign, t = (1.0 if bj > 0.0 else -1.0), abs(bj)
    for left, right, _ in penalty.pieces(l1):
        if left < t < right:
            c = h + l2 - penalty.curvature_at(t, l1)
            if not c > 0.0:
                return None
            t_new = t - (sign * g + penalty.slope(t, l1, l2)) / c
            ok = left < t_new < right and abs(t_new - t) <= settle * t
            return sign * t_new if ok else None
    return None


def _local_search(penalty: _Penalty, l1: float, l2: float, bj: float, line: _Line) -> float:
    """The local minimizer of the MCP/SCAD penalized objective along one
    coordinate that descent from the current value ``bj`` reaches.

    The objective is the convex loss plus the penalty, smooth except at zero
    (MCP and SCAD have continuous slopes at their knots). From ``bj`` the
    search moves the way the objective decreases, piece by piece of the
    penalty: it passes a knot where the slope there is still downhill, and on
    the first piece where it turns uphill it finds the point where the slope
    is zero by safeguarded Newton steps (:func:`_convex_min`; on the concave
    middle piece this is a local minimizer of the piece). Zero stops the
    descent unless the objective also decreases on its other side
    (``|loss'(0)| > l1``). The result is never above the objective at ``bj``.
    """

    def objective(b: float) -> float:
        return line(b)[0] + penalty.value(b, l1, l2)

    def side(sign: float):
        def deriv(t: float) -> tuple[float, float]:
            _, g, h = line(sign * t)
            return sign * g + penalty.slope(t, l1, l2), h - penalty.curvature_at(t, l1) + l2

        return deriv

    def outward(sign: float, t0: float) -> float:
        # downhill away from zero from t0 >= 0
        deriv = side(sign)
        for left, right, _ in penalty.pieces(l1):
            if right <= t0:
                continue
            lo = max(left, t0)
            if np.isfinite(right) and deriv(right)[0] < 0.0:
                continue  # still downhill at the knot
            return _convex_min(deriv, lo, right, lo, line.unit, line.cap(sign))
        return t0  # not reached: the last piece is unbounded

    def inward(sign: float, t0: float) -> float:
        # downhill towards zero from t0 > 0; 0 if it gets there
        deriv = side(sign)
        for left, right, _ in reversed(penalty.pieces(l1)):
            if left >= t0:
                continue
            if deriv(left)[0] > 0.0:
                continue  # still downhill at the knot (or at zero)
            return _convex_min(deriv, left, min(right, t0), min(right, t0), line.unit)
        return 0.0

    def from_zero() -> float:
        _, g0, _ = line(0.0)
        if not np.isfinite(g0) or abs(g0) <= l1:
            return 0.0
        sign = -1.0 if g0 > 0.0 else 1.0
        return sign * outward(sign, 0.0)

    try:
        if bj == 0.0:
            b = from_zero()
        else:
            sign = 1.0 if bj > 0.0 else -1.0
            d0 = side(sign)(abs(bj))[0]
            if not np.isfinite(d0) or d0 == 0.0:
                return bj
            if d0 < 0.0:
                b = sign * outward(sign, abs(bj))
            else:
                t = inward(sign, abs(bj))
                b = sign * t if t > 0.0 else from_zero()
        if b != bj and not objective(b) <= objective(bj):
            return bj
    except (ValueError, FloatingPointError):
        return bj  # a degenerate risk set along the way: stay
    return b


def _line_search(
    penalty: _Penalty, u: float, l1: float, l2: float, v: float, bj: float, line: _Line
) -> tuple[float, float | None]:
    """Minimizer of the MCP/SCAD penalized objective itself along one coordinate.

    The surrogate is a local approximation: below the curvature bound it
    cannot say whether a distant point beats zero or where it is. So:

    * the loss is convex, so a better point than zero lies only on the side
      where the loss decreases from zero;
    * on that side, on each piece of the penalty where it is convex (the
      flat tail, SCAD's linear piece) the minimum is found exactly by
      safeguarded Newton steps;
    * on the concave middle piece, where the objective is still at least as
      curved as the penalty allows, a branch and bound search
      (:func:`_concave_piece_min`) finds the minimum to within ``1e-4`` of the
      piece's width.

    These minimizers, zero and the current value ``bj`` are compared on the
    penalized objective and the lowest wins (``bj`` on a tie), so the update
    never raises it. One case has no finite minimizer along the coordinate: on
    the flat tail without a ridge part the objective is the loss plus a
    constant, and under separation (:meth:`_PLAlong.tail_limit`) the loss
    decreases for ever. If its limit plus that constant is below every finite
    candidate, the update is still the best finite candidate (other
    coordinates may yet move so that a finite point wins), and the second
    value returned is where the search towards infinity stopped, else None.
    Under separation zero can still be the minimizer (for a large enough
    ``lambda``), and a ridge part always gives the tail a finite minimizer.
    """

    def objective(b: float) -> float:
        return line(b)[0] + penalty.value(b, l1, l2)

    best, best_f = bj, objective(bj)
    seen = [(bj, best_f)]
    tail_inf = tail_point = None  # the tail's limit under separation, and where the search stopped

    def consider(b: float) -> None:
        nonlocal best, best_f
        f = objective(b)
        seen.append((b, f))
        if f < best_f:
            best, best_f = b, f

    consider(0.0)
    _, g0, _ = line(0.0)
    if not np.isfinite(g0) or g0 == 0.0:
        return best, None
    sign = -1.0 if g0 > 0.0 else 1.0  # the loss decreases from zero this way

    def deriv(t: float) -> tuple[float, float]:
        _, g, h = line(sign * t)
        return sign * g + penalty.slope(t, l1, l2), h - penalty.curvature_at(t, l1) + l2

    # Newton starts from the current value on this side, else the surrogate's.
    start = abs(bj) if np.sign(bj) == sign else abs(u) / (v + l2)
    try:
        for left, right, convex in penalty.pieces(l1):
            consider(sign * left)
            if not convex:
                c = penalty.curvature_at(0.5 * (left + right), l1) - l2
                if c > 0.0:

                    def fd(t):
                        return objective(sign * t), deriv(t)[0]

                    for t in _concave_piece_min(fd, left, right, c, best_f):
                        consider(sign * t)
                    continue
            if convex and not np.isfinite(right) and l2 == 0.0:
                # the loss plus a constant: its own minimizer, unless it
                # already rises at the knot
                rising = not deriv(left)[0] < 0.0
                t = left if rising else max(left, line.argmin(sign, max(start, left)))
                limit = None if rising else line.limit(sign)
                if limit is not None:
                    tail_inf = limit + penalty.value(sign * left, l1, l2)
                    tail_point = sign * t
            else:
                # exact: convex here
                t = _convex_min(deriv, left, right, start, line.unit, line.cap(sign))
            consider(sign * t)
    except (ValueError, FloatingPointError):
        pass  # a degenerate risk set along the way: keep the best point so far
    if tail_inf is not None:
        # Under separation the loss decreases for ever on this tail, so every
        # finite point there lies above the limit, even where the loss has
        # flattened to machine precision. The limit is compared with the
        # candidates off the tail; the best of those is the finite optimum.
        off_b, off_f = bj, np.inf
        for b, f in seen:
            if sign * b < penalty.gamma * l1 and f < off_f:
                off_b, off_f = b, f
        if not tail_inf < off_f:
            return off_b, None
        # The tail wins with the other coefficients as they are now: stay at
        # the best finite candidate, so the objective does not rise.
        best, best_f = bj, np.inf
        for b, f in seen:
            if b != tail_point and f < best_f:
                best, best_f = b, f
        return best, tail_point
    return best, None


def _convex_coordinate_min(line: _Line, l1: float, l2: float, bj: float) -> float:
    """Exact minimizer of ``loss(b) + l1 |b| + l2 b^2 / 2`` along one coordinate.

    The objective is convex: zero when ``|loss'(0)| <= l1``, otherwise on the
    side where the loss decreases from zero, by the safeguarded Newton steps
    of :func:`_convex_min` on the exact derivatives. Used for LASSO, ridge and
    elastic net when the diagonal working curvature is unreliable.
    """
    _, g0, _ = line(0.0)
    if not np.isfinite(g0) or abs(g0) <= l1:
        return 0.0
    sign = -1.0 if g0 > 0.0 else 1.0

    def deriv(t: float) -> tuple[float, float]:
        _, g, h = line(sign * t)
        return sign * g + l1 + l2 * t, h + l2

    start = abs(bj) if np.sign(bj) == sign else 0.0
    return sign * _convex_min(deriv, 0.0, np.inf, start, line.unit, line.cap(sign))


def _unbounded_along_fit(penalty, beta, eta, l1, l2, loss, pl_along) -> bool:
    """Whether the penalized objective keeps decreasing along the fitted direction.

    The coordinate-wise checks see separation along a single covariate. Along a
    combination of covariates the partial likelihood can keep improving as all
    the fitted coefficients grow together while each coordinate step looks
    finite. Scaling ``beta`` up moves every nonzero coefficient onto the flat
    tail of the penalty, so if the loss decreases for ever along the fitted
    linear predictor ``eta`` (:meth:`_PLAlong.separated`), the objective tends
    to the loss's limit plus the flat penalties. When that is not above the
    objective at ``beta``, the fit has no finite minimizer in this direction.
    Convex penalties and a ridge part keep it finite while ``lambda > 0``;
    at ``lambda = 0`` there is no penalty, and the objective is the loss
    alone, whose infimum is reached at no finite coefficient exactly when it
    keeps decreasing along ``eta``.
    """
    if not np.any(beta):
        return False
    if l1 == 0.0 and l2 == 0.0:
        return pl_along.separated(eta, 1.0)
    if penalty.kind == "lasso" or l2 != 0.0:
        return False
    nonzero = beta[beta != 0.0]
    flat = penalty.value(penalty.gamma * l1, l1, 0.0)
    at_fit = loss + _penalty_total(penalty, nonzero, l1, 0.0)
    if flat * nonzero.size > at_fit:
        return False  # the loss is >= 0, so its limit plus the flat penalties is higher
    limit = pl_along.tail_limit(eta, eta, 1.0)
    return limit is not None and limit + flat * nonzero.size <= at_fit


def _tail_points(penalty, beta, eta, res, x_std, l1, l2, pl_along, units) -> dict:
    """Coefficients whose flat tail beats the fitted point, with where the search
    towards infinity stopped: ``{j: b}``.

    Each separated MCP/SCAD coordinate gets the step of :func:`_line_search`
    from the fitted point ``beta`` (``eta``, working quantities ``res``), the
    other coefficients at their fitted values. A tail that beat a coordinate
    in a sweep did so against the others' values then, which may still move,
    so only this check at the final point says the fit has no finite
    minimizer: it depends on that point alone, not on the order in which the
    coordinates reached it.
    """
    if penalty.kind == "lasso" or l2 != 0.0:
        return {}
    n = x_std.shape[0]
    st, w = res[0], res[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(w > 0.0, st / w, 0.0)
    out = {}
    for j in range(beta.shape[0]):
        xj = x_std[:, j]
        if not (pl_along.separated(xj, 1.0, key=j) or pl_along.separated(xj, -1.0, key=j)):
            continue
        wx = w * xj
        v = float(np.dot(wx, xj)) / n
        if v <= 0.0:
            continue
        u = float(np.dot(wx, resid)) / n + v * beta[j]
        line = _line_along(pl_along, eta, x_std, j, beta[j], units[j])
        tail = _line_search(penalty, u, l1, l2, v, beta[j], line)[1]
        if tail is not None:
            out[j] = tail
    return out


def _line_along(pl_along: _PLAlong, eta, x_std, j: int, bj: float, unit: float) -> _Line:
    """The partial likelihood along coordinate ``j`` from the current ``eta``
    (where coefficient ``j`` is ``bj``), for :func:`_coordinate_step`.

    Built when a step needs it and used right away, so ``eta`` is current.
    """
    xj = x_std[:, j]
    # Separated in either direction, the search towards infinity is bounded
    # by the tail limit, and the derivatives of the one-offset sums suffice.
    centred = not (pl_along.separated(xj, 1.0, key=j) or pl_along.separated(xj, -1.0, key=j))
    return _Line(
        lambda b: pl_along(eta + (b - bj) * xj, xj, centred),
        float(unit),
        limit=lambda sign: pl_along.tail_limit(eta, xj, sign, key=j),
        separated=lambda sign: pl_along.separated(xj, sign, key=j),
        fine_unit=pl_along.fine_unit(xj, key=j),
    )


def _escape_step(penalty, beta, eta, res, x_std, l1, l2, pl_along, units):
    """The move of one MCP/SCAD coefficient that lowers the penalized objective
    most, from a point where the local steps have converged: ``(j, b)``, or
    None if no coordinate has a lower point along it (beyond rounding) outside
    the basin of its current value.

    Each coordinate gets the search along the whole coordinate
    (:func:`_line_search`) from the current point (``eta``, working quantities
    ``res``), the others at their current values. Only the best move is
    taken, so the result does not depend on which column comes first. A point
    in the piece of the penalty holding the current value that is the local
    minimum descent reaches there (on a convex piece, any point) is the local
    steps' own minimum, which they reach to ``tol``; taking it only restarted
    them (85x 0.11.0's time on a simulated 400 x 60 cohort).
    """
    n = x_std.shape[0]
    st, w = res[0], res[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.where(w > 0.0, st / w, 0.0)
    best, best_gain = None, 0.0
    for j in range(beta.shape[0]):
        xj = x_std[:, j]
        wx = w * xj
        v = float(np.dot(wx, xj)) / n
        if v <= 0.0:
            continue
        u = float(np.dot(wx, resid)) / n + v * beta[j]
        line = _line_along(pl_along, eta, x_std, j, beta[j], units[j])
        b = _coordinate_step(penalty, u, l1, l2, v, beta[j], lambda line=line: line, search=True)[0]
        if _snap_to_zero(b, units[j]):
            b = 0.0
        if b == beta[j]:
            continue
        f_old = line(beta[j])[0] + penalty.value(beta[j], l1, l2)
        f_new = line(b)[0] + penalty.value(b, l1, l2)
        gain = f_old - f_new
        if not gain > max(best_gain, _rounding(f_old)):
            continue
        # A move within the piece of the penalty holding the current value, to
        # the local minimum descent reaches there (all of a convex piece), is
        # the local steps' own minimum, which they reach to ``tol``.
        piece = penalty.piece_of(beta[j], l1)
        if piece is not None and b * beta[j] > 0.0 and piece[0] < abs(b) < piece[1]:
            if piece[2]:
                continue
            b_loc = _local_search(penalty, l1, l2, beta[j], line)
            f_loc = line(b_loc)[0] + penalty.value(b_loc, l1, l2)
            inside = b_loc * b > 0.0 and piece[0] < abs(b_loc) < piece[1]
            if inside and not f_new < f_loc - _rounding(f_loc):
                continue
        best, best_gain = (j, b), gain
    return best


# A lambda that takes more sweeps than this gets the exact-curvature check
# every sweep (see _fit_path).
_CHECK_AFTER = 10
# Sweeps without any decrease of the penalized objective beyond rounding
# after which a lambda that has not converged is "stalled": its coefficients
# move only with the rounding of its working quantities (as when a subject
# with a covariate around 1e15 holds its risk set and its score residual
# 1 - p, near 1e-14, keeps only a few digits), and more sweeps do not help.
_STALL_AFTER = 100
# How far outside its spread (max |x - median| over the median absolute
# deviation) a covariate must lie for a lambda to stall (2**26: half the digits).
_STALL_SPREAD = 2.0**26


def _penalty_total(penalty: _Penalty, beta: np.ndarray, l1: float, l2: float) -> float:
    """The penalty summed over the coefficients."""
    return float(sum(penalty.value(float(b), l1, l2) for b in beta))


def _converged(beta: np.ndarray, beta_old: np.ndarray, tol: float) -> bool:
    """Relative-change convergence over the last coordinate sweep.

    Converged unless ``|beta_j - beta_old_j| / |beta_old_j| > tol`` for
    some ``j`` (a coefficient leaving or entering the active set forces
    another sweep; a ``0 -> 0`` coordinate is treated as converged). A
    relative change does not depend on the units of a covariate; nor does
    the zero snap of the updates (:func:`_snap_to_zero`), so a ``0 -> 0``
    sweep means the same at any scale.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(beta - beta_old) / np.abs(beta_old)
    rel = np.where(np.isnan(rel), 0.0, rel)
    return bool(np.all(rel <= tol))


def _snap_to_zero(b: float, unit: float) -> bool:
    """Whether a coordinate update ``b`` is numerically zero: it changes no
    linear predictor by ``_NUMERICAL_ZERO`` (``|b| < _NUMERICAL_ZERO * unit``,
    ``unit = 1 / max_i |x_ij|``, :func:`_line_units`), which does not depend on
    the units of the covariate, and, as before, ``|b| < _NUMERICAL_ZERO``."""
    return abs(b) < _NUMERICAL_ZERO * min(unit, 1.0)


def _line_units(x_std: np.ndarray) -> np.ndarray:
    """``1 / max_i |x_ij|`` per column: the coefficient change that moves the
    linear predictor by at most 1, the unit of the MCP/SCAD line search.
    ``x_std`` holds the subjects that enter a risk set (the others do not
    change the partial likelihood)."""
    return 1.0 / np.maximum(np.max(np.abs(x_std), axis=0, initial=0.0), 1e-300)


def _legacy_lambda(x_std, work, beta, eta, res, penalty, l1, l2, max_iter, tol, null_dev):
    """The coordinate descent of 0.11.0 at one ``lambda``: closed-form steps at
    every curvature until the relative change is below ``tol``, from ``beta``
    and ``eta`` (updated in place) with working quantities ``res``. ``x_std``
    is centred at the mean over all subjects, as 0.11.0's was.

    Returns the working quantities at the end, or None if a risk set degenerated.
    """
    n, p = x_std.shape
    cur_dev = -2.0 * res[2]
    for _ in range(max_iter):
        if cur_dev - null_dev > 0.99 * null_dev:
            break
        st, w = res[0], res[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = np.where(w > 0.0, st / w, 0.0)
        beta_old = beta.copy()
        for j in range(p):
            xj = x_std[:, j]
            wx = w * xj
            xwx = float(np.dot(wx, xj))
            if xwx <= 0.0:
                b = 0.0
            else:
                v = xwx / n
                b = penalty.update(float(np.dot(wx, resid)) / n + v * beta[j], l1, l2, v)
                if abs(b) < _NUMERICAL_ZERO:
                    b = 0.0
            shift = b - beta[j]
            if shift != 0.0:
                beta[j] = b
                eta += shift * xj
                resid -= shift * xj
        res = work(eta)
        if res is None:
            return None
        cur_dev = -2.0 * res[2]
        if _converged(beta, beta_old, tol):
            break
    return res


# Backtracking halvings of the joint step (:func:`_active_step`) before it is
# found not to lower the penalized objective.
_JOINT_HALVINGS = 40


def _gradient_error(x, ctx, ridge_term):
    """Allow for cancellation in the risk-set score and the ridge residual."""
    spread = np.max(np.abs(x[ctx.members]), axis=0)
    size = ctx.is_cause.sum() * spread + np.abs(ridge_term)
    return _FIRST_ORDER_ROUNDING * np.finfo(float).eps * size


def _box_check(x, ctx, beta, w, u, z_bound, slack, l2_sum, limit, raw, scale_keep):
    """Bound the objective with supporting planes when covariates are far apart.

    In coordinates b = beta + W.T @ y, the smooth Hessian at y = 0 is I.
    Replace the L1 penalty by its global lower bound u @ b. At the center
    this loses slack and the gradient is z. A cube of radius r therefore
    bounds the possible gain inside by slack + r * ||z||_1. To exclude
    points outside, use a tangent at the middle of each face. Its minimum
    on that face is the value there minus r times the absolute slopes
    along the other axes. If every face is uphill, convexity suffices.
    """
    radius = np.sqrt(limit)
    if slack + radius * z_bound.sum() > limit:
        return False
    eidx = np.searchsorted(ctx.event_times, ctx.time[ctx.is_cause])

    def smooth(b):
        eta = x @ b
        st = _stable_risk_sets(eta, x, ctx, drags=False, diag=True)
        loss = -st.loglik(eta, ctx.is_cause, eidx)
        score = _event_residuals(x, ctx.time, ctx.is_cause, ctx.event_times, st).sum(axis=0)
        return loss, l2_sum * b - score

    def uphill(j, change, grad, error):
        slopes = np.abs(w @ (grad + u)) + np.abs(w) @ error
        slopes[j] = 0.0
        return change - slack - radius * slopes.sum() > _rounding(loss)

    loss, _ = smooth(beta)
    for j, row in enumerate(w):
        for sign in (-1, 1):
            step = sign * radius * row
            value, grad = smooth(beta + step)
            change = value - loss + step @ (u + l2_sum * (beta + 0.5 * step))
            error = _gradient_error(x, ctx, l2_sum * (beta + step))
            if uphill(j, change, grad, error):
                continue
            # A distant subject may dominate the rounding allowance but
            # contribute negligible weight here. Recheck this face only.
            if not change - slack > _rounding(loss):
                return False
            grad, error, _ = _penalized_precision.gradient(
                raw, scale_keep, beta + step, ctx, l2_sum
            )
            if not uphill(j, change, grad, error):
                return False
    return True


def _lasso_gap(ctx, stats, eta, beta, score, error, lam, *, log_mass=None):
    """Dual gap independent of rank, including tied failures.

    At each event time mix the fitted risk probabilities q with the
    uniform distribution over its d failures. With fitted fraction a,
    the score becomes a * score. Choose a to make that dual feasible.
    The log-sum-exp tangent at the mixture gives a lower bound on the
    loss everywhere. Its gap here is d * KL(mixture || q). Outside the
    failures the probability ratio is just a, so no risk-set expansion
    is needed.
    """
    a = lam / np.maximum(lam, np.max(np.abs(score) + error))
    if not 0 < a <= 1:
        return np.inf
    gap = (lam - a * score * np.sign(beta) + a * error) @ np.abs(beta)
    if a == 1:
        return gap
    if log_mass is None:
        fail = ctx.is_cause
        j = np.searchsorted(ctx.event_times, ctx.time[fail])
        # log(d * q_i) for each failure, whose own risk weight is one.
        log_mass = (eta[fail] - stats.s0_ref[j]) - stats.s0_rel[j] + stats.log_d[j]
    log_a = np.log(a)
    log_ratio = np.logaddexp(log_a, np.log1p(-a) - log_mass)
    mass = np.exp(log_mass)
    kl = (a * mass + (1 - a)) @ log_ratio + a * (len(mass) - mass.sum()) * log_a
    return gap + np.maximum(0.0, kl)


def _convex_check(x, ctx, beta, l1, l2, obj, tol, work, raw, scale_keep):
    """Certify the whole convex objective or take a proximal Newton step.

    Return (update, certified) for the full set of coefficients.
    Use the sum scale. A subgradient r of the objective gives a global
    bound ||r||^2 / (2 n l2) with ridge. Pure lasso uses a feasible
    dual point. Neither requires identifiable coefficients.
    """
    n, p = x.shape
    if p <= 1:
        # With one coordinate there is no additional direction to test.
        # The original-scale score and exact line checks still apply.
        return None, True
    eta = x @ beta
    res = work(eta)
    if res is None:
        return None, False
    stats = _stable_risk_sets(eta, x, ctx, drags=False, diag=True)
    if stats.empty:
        return None, False
    score = _event_residuals(x, ctx.time, ctx.is_cause, ctx.event_times, stats).sum(axis=0)
    g = n * l2 * beta - score
    lam = n * l1
    limit = 0.5 * _first_order_limit(tol)
    ridge = n * l2
    error = _gradient_error(x, ctx, ridge * beta)
    refined = False
    if l2 > 0:
        threshold = np.sqrt(2 * ridge * limit)

        def residual(grad):
            # Minimum absolute subgradient in each coordinate.
            return np.where(
                beta != 0,
                np.abs(grad + lam * np.sign(beta)),
                np.maximum(np.abs(grad) - lam, 0.0),
            )

        size = residual(g)
        if np.isfinite(threshold) and np.hypot.reduce(size + error) <= threshold:
            return None, True
        if np.hypot.reduce(np.maximum(size - error, 0.0)) <= threshold:
            try:
                g, error, _ = _penalized_precision.gradient(raw, scale_keep, beta, ctx, ridge)
                refined = True
            except ArithmeticError:
                return None, False
            if np.isfinite(threshold) and np.hypot.reduce(residual(g) + error) <= threshold:
                return None, True
    elif l1 > 0:
        if 0 <= _lasso_gap(ctx, stats, eta, beta, score, error, lam) <= limit:
            return None, True
        # The test without the allowance only decides whether to recompute.
        if 0 <= _lasso_gap(ctx, stats, eta, beta, score, 0.0, lam) <= limit:
            try:
                g, error, mass = _penalized_precision.gradient(
                    raw, scale_keep, beta, ctx, ridge, failure_masses=True
                )
                refined = True
            except ArithmeticError:
                return None, False
            if 0 <= _lasso_gap(ctx, stats, eta, beta, -g, error, lam, log_mass=mass) <= limit:
                return None, True
        if p >= ctx.members.sum():
            # Centered information cannot have full rank. Refine by sweeps.
            return None, False

    # H is the Hessian of the smooth part. Form a factor rather than a
    # cross-product, retaining small differences between covariates.
    try:
        root = _information_root(x, beta, ctx)
        _, sv, vt, scale = _scaled_svd(root, np.full(p, n * l2))
        if sv[-1] <= np.sqrt(p * np.finfo(float).eps) * sv[0]:
            return None, False
        # W.T W = inv(H). The guard above rejects a direction below
        # the rounding error of a p-term product on a unit diagonal.
        w = (vt / sv[:, None]) / scale
        # With no ridge or L1 term there is no earlier gap test. Recompute
        # here too if the projected uncertainty alone exhausts the budget.
        if not refined and np.hypot.reduce(np.abs(w) @ error) >= np.sqrt(limit):
            g, error, _ = _penalized_precision.gradient(raw, scale_keep, beta, ctx, ridge)
        u = np.zeros_like(g)
        if lam:
            # Dual of the Newton quadratic plus lam * ||beta + step||_1.
            # Any feasible u supports the absolute value everywhere. The
            # box solve lets zero coefficients enter and others cross zero.
            rhs = sv * (vt @ (scale * beta)) - w @ g
            fit = lsq_linear(w, rhs, bounds=(-lam, lam), method="bvls", tol=1e-13)
            u = np.clip(fit.x, -lam, lam)
        z = w @ (g + u)
        # Keep the same gradient and uncertainty for every certificate.
        # Only the proposed step may use the point estimate on its own.
        z_bound = np.abs(z) + np.abs(w) @ error
        norm = np.hypot.reduce(z_bound)
        slack = np.sum((lam - u * np.sign(beta)) * np.abs(beta))
        # On the H-ball of radius 2*norm, every risk-set log weight
        # changes by at most 2*norm*max_i ||W x_i||. If their range
        # is <= log(2), every normalized weight stays at least half as
        # large. So does each variance (minimize over its center).
        # The objective change is >= -slack - norm*r + r^2/4 there.
        # Include slack in the radius so its boundary cannot improve.
        gap = slack + norm**2
        radius = 2 * (norm + np.sqrt(gap))
        if gap <= limit:
            leverage = np.linalg.norm(x[ctx.members] @ w.T, axis=1).max(initial=0.0)
            if 2 * radius * leverage <= np.log(2.0) or _box_check(
                x, ctx, beta, w, u, z_bound, slack, ridge, limit, raw, scale_keep
            ):
                return None, True
        target = beta - w.T @ z
        if lam:
            target[fit.active_mask == 0] = 0.0
    except (np.linalg.LinAlgError, ArithmeticError):
        return None, False

    if not np.all(np.isfinite(target)):
        return None, False
    for _ in range(_JOINT_HALVINGS):
        eta = x @ target
        updated = work(eta)
        if updated is not None:
            value = -updated[2] / n + l1 * np.abs(target).sum() + 0.5 * l2 * (target @ target)
            if value < obj - _rounding(obj):
                return (target, eta, updated), False
        target = (beta + target) * 0.5
    return None, False


def _active_step(
    x_std: np.ndarray,
    ctx: RiskSetContext,
    penalty: _Penalty,
    beta: np.ndarray,
    l1: float,
    l2: float,
    obj: float,
    tol: float,
    work,
):
    """Try a Newton step within the current smooth piece of the penalty.

    Return (update, local_ok). An update holds the new coefficients,
    predictors and working quantities. Without an update, local_ok says
    whether the active coordinates passed their local check. Only MCP and
    SCAD use that check to stop. A convex fit must also check directions
    that enter the active set or cross zero.

    The step stops just short of a sign change or a penalty knot. Halve
    it until the penalized objective decreases beyond rounding. Check the
    predicted decrease on the deviance scale, so that large coefficients
    that cancel in the predictor cannot hide a remaining improvement.
    """
    n = x_std.shape[0]
    sparse = l1 > 0.0
    active = beta != 0.0 if sparse else np.ones(beta.shape, dtype=bool)
    if int(active.sum()) <= 1:
        return None, True  # the coordinate descent minimized along it
    cols = np.flatnonzero(active)
    xa = np.ascontiguousarray(x_std[:, cols])
    b = beta[cols]
    _, grad, info = _negative_log_pl(b, xa, ctx)
    if not (np.all(np.isfinite(grad)) and np.all(np.isfinite(info))):
        return None, False
    t = np.abs(b)
    sign = np.sign(b)
    if penalty.kind == "lasso":
        slope = l1 * sign
        bend = np.zeros(b.shape)
    else:
        slope = sign * penalty.derivative(t, l1)
        bend = np.array([penalty.curvature_at(float(tj), l1) for tj in t])
    g = grad / n + slope + l2 * b
    h = info / n + np.diag(l2 - bend)
    dh = np.diag(h)
    if not np.all(dh > 0.0):
        return None, False
    d = 1.0 / np.sqrt(dh)
    try:
        chol = np.linalg.cholesky(d[:, None] * h * d[None, :])
    except np.linalg.LinAlgError:
        return None, False  # not positive definite: no Newton step
    step = -d * np.linalg.solve(chol.T, np.linalg.solve(chol, d * g))
    if not np.all(np.isfinite(step)):
        return None, False
    # Newton decrement (per subject): the full step lowers the quadratic model
    # by half of it; a fraction f of the step by dec * (f - f**2 / 2).
    dec = -float(g @ step)
    if not np.isfinite(dec):
        return None, False
    # Largest fraction of the step that keeps every coefficient inside the
    # piece where the penalty is smooth (for the L1-type part, its sign).
    frac = 1.0
    at_zero = False  # whether the cut is where a coefficient reaches zero
    if sparse:
        for k in range(b.shape[0]):
            if step[k] == 0.0:
                continue
            if penalty.kind == "lasso":
                lo, hi = 0.0, np.inf
            else:
                piece = penalty.piece_of(float(b[k]), l1)
                if piece is None:
                    return None, False  # at a knot
                lo, hi = piece[0], piece[1]
            moved = t[k] + sign[k] * step[k]
            if moved < lo:
                f_k = (t[k] - lo) / (t[k] - moved)
            elif moved > hi:
                f_k = (hi - t[k]) / (moved - t[k])
            else:
                continue
            if f_k < frac:
                frac, at_zero = f_k, moved < lo and lo == 0.0
        frac *= 1.0 - 2.0**-20  # stop just inside
    limit = _first_order_limit(tol)
    # The move test of :func:`_descends_in_original`: a coefficient's move times
    # its covariate's spread in the risk sets, against the largest effect.
    spread = np.sqrt(np.maximum(np.diag(info), 0.0) / max(int(ctx.is_cause.sum()), 1))
    effect = float(np.max(np.abs(b) * spread))

    def predicted(f: float) -> float:
        """Decrease of the model at a fraction ``f`` of the step, deviance scale."""
        return 2.0 * n * dec * (f - 0.5 * f * f)

    def significant(f: float) -> bool:
        """Whether a fraction ``f`` of the step would say the fit had not converged:
        by the decrease it promises, or by how far it moves a coefficient."""
        return predicted(f) > limit or bool(np.max(np.abs(step * f) * spread) > limit * effect)

    if not significant(frac):
        # Within the limits. A step cut where a coefficient reaches zero is
        # where the L1-type part bends the objective up, so the decrease up to
        # there is what the model can promise; a cut at an MCP/SCAD knot
        # inside the path is not a minimum, and the full step decides.
        if frac == 1.0 or at_zero or not predicted(1.0) > limit:
            return None, True
        return None, False
    promised = predicted(frac) > limit
    for _ in range(_JOINT_HALVINGS):
        if not significant(frac):
            break
        trial = step * frac
        new_beta = beta.copy()
        new_beta[cols] = b + trial
        eta = x_std @ new_beta
        res = work(eta)
        if res is not None:
            obj_new = -res[2] / n + _penalty_total(penalty, new_beta, l1, l2)
            if obj_new < obj - _rounding(obj):
                return (new_beta, eta, res), False
        frac *= 0.5
    # No step lowered the objective. A large move that changes the objective
    # only within rounding is the flat bottom of the fit; a decrease the model
    # promised beyond the limit that no step delivers is not checked.
    return None, not promised


def _fit_path(
    x_std: np.ndarray,
    ctx: RiskSetContext,
    lambdas: np.ndarray,
    penalty: _Penalty,
    max_iter: int,
    tol: float,
    units: np.ndarray,
    raw: np.ndarray,
    scale_keep: np.ndarray,
    initial=None,
):
    """Warm-started cyclic coordinate descent over the ``lambda`` path.

    ``x_std`` is the standardized design; coefficients returned are on the
    standardized scale. ``ctx.along`` (the exact partial likelihood along a
    coordinate) and ``units`` (:func:`_line_units`) serve the curvature check
    and the one-dimensional searches. For MCP and SCAD, 0.11.0's descent
    (:func:`_legacy_lambda`) runs beside the path from its own warm starts,
    and a ``lambda`` whose fit is above its point is refitted from there.
    """
    pl_along = ctx.along
    n, p = x_std.shape
    n_lambda = lambdas.shape[0]
    coef_path = np.zeros((p, n_lambda))
    n_iter = np.zeros(n_lambda, dtype=int)
    deviance = np.full(n_lambda, np.nan)
    # Why each lambda's fit ended: "converged", "separated" (no finite
    # minimizer), "max_iter", "stopped early" (the deviance or a risk set
    # degenerated), "unverified" (the coordinate descent stopped but the joint
    # check could not certify the fit, _active_step and _convex_check), or
    # "not fitted" (after such a lambda, the path ends);
    # PenalizedFineGrayRegression._path marks a converged fit "unresolved" when
    # its linear predictors are too large to resolve the risk sets, and "not
    # stationary" when the penalized objective still decreases along a
    # covariate in the original risk sets.
    status = np.full(n_lambda, "not fitted", dtype=object)
    # No finite minimizer: the partial likelihood keeps improving as an MCP/SCAD
    # coefficient, or the fitted combination of them, grows along the flat
    # tail of the penalty, or as any fitted coefficient grows at lambda = 0
    # (separation).
    diverged = np.zeros(n_lambda, dtype=bool)

    def work(eta_):
        return _psh_working(eta_, ctx)

    # ``res`` always holds the working quantities at the current ``eta``:
    # carried forward across coordinate sweeps (the post-sweep state of one
    # iteration is the pre-sweep state of the next) and across lambdas
    # (``eta`` is warm-started). One ``_psh_working`` call per sweep, not two.
    res = work(np.zeros(n))
    if res is None:
        raise RuntimeError("weighted Fine-Gray risk set is degenerate at beta = 0")
    null_dev = -2.0 * res[2]

    alpha = penalty.alpha
    x2 = x_std * x_std
    is_cause = np.where(ctx.is_cause, 1.0, 0.0)

    def unreliable(res_) -> np.ndarray:
        """Whether each diagonal working curvature is outside [1/4, 4] times the exact one."""
        v_exact = pl_along.curvatures(eta, x_std, is_cause - res_[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (res_[1] @ x2) / n / v_exact
        return (v_exact > 0.0) & ~((ratio >= 0.25) & (ratio <= 4.0))

    # A stall is possible only where a covariate lies far outside its own
    # spread (half of float64's digits or more), so the working quantities of
    # the subjects it dominates keep few digits; elsewhere a flat objective is
    # a slow crawl (as towards separation) and is left to the other checks.
    # Only the subjects that enter a risk set (``ctx.members``) count: the
    # values of the others reach no working quantity.
    xs = x_std if np.all(ctx.members) else x_std[ctx.members]
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = _median_ref(xs)
        far_out = np.max(np.abs(xs - ref), axis=0, initial=0.0) / _robust_spread(xs, ref)
    can_stall = bool(np.any(far_out > _STALL_SPREAD))

    beta = np.zeros(p)  # warm-started across lambdas
    eta = np.zeros(n)
    if initial is not None:
        start = work(x_std @ initial)
        if start is not None:
            beta[:], eta[:], res = initial, x_std @ initial, start

    def joint_step(l1: float, l2: float) -> str:
        """Take a joint step or decide whether the fit can stop."""
        nonlocal res, cur_dev
        obj = -res[2] / n + _penalty_total(penalty, beta, l1, l2)
        update, local_ok = _active_step(x_std, ctx, penalty, beta, l1, l2, obj, tol, work)
        convex = penalty.kind == "lasso" or l1 == 0.0
        if update is None and convex:
            update, verified = _convex_check(
                x_std, ctx, beta, l1, l2, obj, tol, work, raw, scale_keep
            )
        else:
            verified = local_ok
        if update is None:
            return "converged" if verified else "unverified"
        beta[:], eta[:], res = update
        cur_dev = -2.0 * res[2]
        return "moved"

    def solve(li: int, l1: float, l2: float) -> str:
        """The coordinate descent at one ``lambda`` from the current ``beta``,
        ``eta`` and ``res`` (updated in place); returns why it stopped."""
        nonlocal res, cur_dev, eta
        always_check = False
        # exact coordinate minimization: for good after a sweep that went
        # uphill (``uphill``), else for one sweep that checks convergence
        exact = uphill = False
        stop = "max_iter"
        best_obj, flat = np.inf, 0
        for _ in range(max_iter):
            if cur_dev - null_dev > 0.99 * null_dev:
                stop = "stopped early"
                break
            n_iter[li] += 1
            st, w = res[0], res[1]
            # The diagonal working curvature can be far from the exact one
            # (see _coordinate_step). Too small is ruled out cheaply: the
            # exact curvature is at most sum_i drag_i x_ij^2 / n, so if w @ x^2
            # is at least a quarter of that, it cannot be below a quarter of
            # the exact one. Too large only slows the steps, so it is checked
            # once a lambda takes more than _CHECK_AFTER sweeps, and before
            # convergence is accepted.
            drag = is_cause - st
            checked = (
                always_check
                or n_iter[li] > _CHECK_AFTER
                or not np.all(w @ x2 >= 0.25 * (drag @ x2))
            )
            # exact minimization needs neither the curvature check nor the objective
            v_exact = pl_along.curvatures(eta, x_std, drag) if checked and not exact else None
            with np.errstate(divide="ignore", invalid="ignore"):
                resid = np.where(w > 0.0, st / w, 0.0)  # working residual z - eta
            beta_old, eta_old, res_old = beta.copy(), eta.copy(), res
            obj_old = None if exact else -res[2] / n + _penalty_total(penalty, beta, l1, l2)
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
                # a tail that wins here is checked again at the final point
                bj_new, _ = _coordinate_step(
                    penalty,
                    u,
                    l1,
                    l2,
                    v,
                    beta[j],
                    partial(_line_along, pl_along, eta, x_std, j, beta[j], units[j]),
                    None if v_exact is None else v_exact[j],
                    exact,
                    settle=tol,
                )
                if _snap_to_zero(bj_new, units[j]):
                    bj_new = 0.0
                shift = bj_new - beta[j]
                if shift != 0.0:
                    beta[j] = bj_new
                    eta += shift * xj
                    resid -= shift * xj
            res = work(eta)
            # The closed-form steps minimize a quadratic model of the partial
            # likelihood from the start of the sweep. If together they raised
            # the penalized objective (beyond rounding) or left a degenerate
            # risk set, the sweep is undone and the lambda continues with exact
            # minimization along each coordinate, which cannot go uphill.
            if not exact and (
                res is None
                or -res[2] / n + _penalty_total(penalty, beta, l1, l2)
                > obj_old + _rounding(obj_old)
            ):
                beta[:], eta[:], res = beta_old, eta_old, res_old
                exact = uphill = True
                continue
            if res is None:
                stop = "stopped early"
                break
            cur_dev = -2.0 * res[2]
            if not diverged[li] and n_iter[li] > _CHECK_AFTER:
                # a slow lambda may be one with no finite minimizer
                diverged[li] = _unbounded_along_fit(
                    penalty, beta, eta, l1, l2, -res[2] / n, pl_along
                )
            if diverged[li]:
                break  # not converged: there is nothing to converge to
            verified, exact = exact, uphill  # whether this sweep was exact
            if _converged(beta, beta_old, tol):
                if not checked and unreliable(res).any():
                    always_check = True  # a crawling coordinate, not convergence
                    continue
                if penalty.kind in ("mcp", "scad"):
                    # Converged only once a sweep of exact local steps moves no
                    # coefficient by more than tol and no coordinate has a lower
                    # point away from its own basin (_escape_step); otherwise the
                    # best such move is taken and the cheap local steps resume.
                    if not verified:
                        exact = True
                        continue
                    move = _escape_step(penalty, beta, eta, res, x_std, l1, l2, pl_along, units)
                    if move is not None:
                        j, b = move
                        eta += (b - beta[j]) * x_std[:, j]
                        beta[j] = b
                        res = work(eta)
                        if res is None:
                            stop = "stopped early"
                            break
                        cur_dev = -2.0 * res[2]
                        continue
                # Check directions that move several coefficients at once.
                # For convex fits this includes coefficients currently at zero.
                # Where it cannot check them, the fit is not reported converged.
                joint = joint_step(l1, l2)
                if joint == "moved":
                    continue
                if (
                    joint == "unverified"
                    and penalty.kind == "lasso"
                    and l1 > 0
                    and l2 == 0
                    and not np.array_equal(eta, eta_old)
                    # Do not repeat sweeps at a stationary point of a
                    # rounded likelihood. _path checks resolution again
                    # with the additional error from the design transform.
                    and not _unresolved(x_std, beta, ctx, float(res[2]), ties=raw)
                ):
                    # A small coefficient change can precede a small dual
                    # gap. Keep refining even if no Newton step is available.
                    continue
                stop = joint
                break
            # A slow lambda may be crawling along a direction that moves
            # several coefficients at once: try the joint step there too.
            if n_iter[li] % _CHECK_AFTER == 0:
                joint = joint_step(l1, l2)
                if joint == "moved":
                    continue
            if not can_stall:
                continue
            obj = -res[2] / n + _penalty_total(penalty, beta, l1, l2)
            # The first finite objective is progress (inf - its rounding is NaN).
            if best_obj == np.inf or obj < best_obj - _rounding(best_obj):
                best_obj, flat = obj, 0
            else:
                flat += 1
                if flat >= _STALL_AFTER:
                    stop = "stalled"
                    break
        return stop

    # The 0.11.0 path (closed-form steps from its own warm start), kept beside
    # the reported one for MCP and SCAD: a fit that stops above its point at a
    # lambda is refitted from that point (see below).
    legacy = penalty.kind in ("mcp", "scad")
    if legacy:
        # A shift of a column changes no risk set, but it changes the
        # diagonal working curvature and so the steps.
        x_legacy = x_std - x_std.mean(axis=0)
        beta_l, eta_l, res_l = beta.copy(), eta.copy(), res
    for li in range(n_lambda):
        lam = float(lambdas[li])
        l1 = lam * alpha
        l2 = lam * (1.0 - alpha)
        cur_dev = -2.0 * res[2]
        stop = solve(li, l1, l2)
        if legacy and (res is None or diverged[li]):
            legacy = False  # nothing finite to compare with
        if legacy:
            res_l = _legacy_lambda(
                x_legacy, work, beta_l, eta_l, res_l, penalty, l1, l2, max_iter, tol, null_dev
            )
            if res_l is None:
                legacy = False
            else:
                f_fit = -res[2] / n + _penalty_total(penalty, beta, l1, l2)
                f_legacy = -res_l[2] / n + _penalty_total(penalty, beta_l, l1, l2)
                if f_legacy < f_fit - _rounding(f_fit):
                    # Nonconvex: the warm start chose a basin that is higher here
                    # than the one the 0.11.0 steps followed. Refit from that point
                    # (which only lowers it) and keep the lower fit.
                    kept = (beta.copy(), eta.copy(), res, cur_dev, stop)
                    beta[:] = beta_l
                    eta[:] = x_std @ beta
                    res = work(eta)
                    if res is not None:
                        cur_dev = -2.0 * res[2]
                        stop_l = solve(li, l1, l2)
                    if (
                        res is None
                        or diverged[li]
                        or (stop == "converged" and stop_l != "converged")
                        or not -res[2] / n + _penalty_total(penalty, beta, l1, l2) < f_fit
                    ):
                        beta[:], eta[:], res, cur_dev, stop = kept
                        diverged[li] = False
                    else:
                        stop = stop_l
        coef_path[:, li] = beta
        deviance[li] = cur_dev
        if res is not None and not diverged[li]:
            tails = _tail_points(penalty, beta, eta, res, x_std, l1, l2, pl_along, units)
            if tails:
                # reported where the searches stopped; the warm start stays finite
                diverged[li] = True
                reported = eta.copy()
                for j, b in tails.items():
                    coef_path[j, li] = b
                    reported += (b - beta[j]) * x_std[:, j]
                at_tails = work(reported)
                deviance[li] = np.nan if at_tails is None else -2.0 * at_tails[2]
            else:
                diverged[li] = _unbounded_along_fit(
                    penalty, beta, eta, l1, l2, -res[2] / n, pl_along
                ) or (
                    # no penalty: also separation along one fitted covariate
                    l1 == 0.0
                    and l2 == 0.0
                    and any(
                        pl_along.separated(x_std[:, j], float(np.sign(beta[j])), key=j)
                        for j in np.flatnonzero(beta)
                    )
                )
        status[li] = "separated" if diverged[li] else stop
        if res is None:
            break
    return coef_path, n_iter, deviance, null_dev, status


def _standardize(
    x: np.ndarray, scale_columns: bool, ctx: RiskSetContext
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centre columns and, with ``scale_columns``, scale them to unit
    (population) variance.

    Centring never changes the partial likelihood, but the diagonal curvature
    of the coordinate descent is accurate only for centred columns (uncentred
    ones converge slowly or not at all), so it is always done (:func:`_centred`:
    the median, then the mean of the rest, over ``ctx.members``, the subjects
    that enter a risk set: a subject censored before the first event changes
    no risk set, and with a large covariate it shifted the centre far from
    every risk set, so the quadratic approximation, whose working residual a
    constant shift does not leave alone, stepped far off). The scale, part of
    the penalty's definition, uses every subject.

    Returns ``(x_std, scale, keep, err)`` where ``err`` bounds the
    rounding of each entry of ``x_std`` (see :func:`_centred`) and ``keep`` masks columns
    that vary beyond rounding (``_SCALE_FLOOR``); constant columns are dropped
    from ``x_std`` (their fitted coefficient is forced to zero). Without scaling,
    ``scale`` is 1 and every column is kept.
    """
    if not scale_columns:
        design, _, _, err = _centred(x, ctx)
        p = x.shape[1]
        return design, np.ones(p), np.ones(p, dtype=bool), err
    # Differences of values near 2**1023 overflow: such columns are taken in
    # a unit smaller by a power of two (exact), which leaves the
    # standardized design unchanged.
    power = _far_powers(x)
    x = np.ldexp(x, -power)
    design, ref, _, err = _centred(x, ctx)
    d = x - ref
    # In a unit scaled by a power of two, so that the squares neither
    # underflow (values near 2**-537) nor overflow; exact otherwise.
    _, spread = np.frexp(np.max(np.abs(d), axis=0, initial=0.0))
    scale = np.ldexp((np.ldexp(d, -spread)).std(axis=0, ddof=0), spread)
    # Constant up to rounding, judged from the deviations from the median, so
    # that an exact shift of the column does not drop or keep it.
    keep = scale > _SCALE_FLOOR * np.max(np.abs(d), axis=0, initial=0.0)
    safe_scale = np.where(keep, scale, 1.0)
    x_std = design / safe_scale
    scale = np.ldexp(scale, power)
    return x_std[:, keep], scale, keep, (err / safe_scale)[:, keep]


def _far_powers(x: np.ndarray) -> np.ndarray:
    """Per column, the smallest power of two by which to divide it so that
    its values stay below ``2**1021 / n``: their differences and sums over
    the ``n`` rows are then finite. It is 0 for all but columns near
    float64's limit, and no larger than needed, so that the column's small
    values (and a fold's small standard deviation) keep their digits."""
    top = np.max(np.abs(x), axis=0, initial=0.0)
    room = 1021 - int(np.ceil(np.log2(max(x.shape[0], 1))))
    return np.maximum(np.frexp(top)[1] - room, 0)


_EPS = float(np.finfo(float).eps)
# A centring of the solver's design keeps a member's value if the rounding of
# its design value stays below this fraction (half of float64's digits) of the
# distance to the nearest distinct member value (_centred).
_DESIGN_DIGITS = 2.0**-26


def _sub_err(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a - b`` in float64 and the exact rounding error of it (TwoSum)."""
    with np.errstate(invalid="ignore", over="ignore"):
        s = a - b
        bv = s - a
        err = (a - (s - bv)) + (-b - bv)
    return s, np.abs(err)


def _centred(
    x: np.ndarray, ctx: RiskSetContext
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(design, ref, center, err)``: the solver's design ``(x - ref) -
    center``, and per entry the exact rounding of the two subtractions.

    The linear predictor ``design @ beta`` keeps about ``eps * |design_i|`` of
    each member's covariate (``ctx.members``, the subjects that enter a risk
    set), so the centring must keep ``|design_i|`` small next to the distance
    from ``x_i`` to the nearest distinct member value. The loss of a centring
    is the number of members for which ``eps * |design_i|`` exceeds
    ``_DESIGN_DIGITS`` times that distance (rows tied in value impose nothing
    among themselves). ``ref`` is a value of the column, an order statistic
    over the members: the first of the lower median, the lower and upper
    quartiles, the minimum and the maximum that loses fewest members (any
    member may hold a risk set alone). ``center`` is the mean of ``x - ref``
    over the members, unless that loses more members than ``x - ref``
    itself: a few values far from
    the rest (two subjects at 2^40, the others 0 or 1) put the mean far from
    the bulk, where the linear predictor would not tell 0 from 1. Such a
    column stays at its reference (``center`` 0; the curvature check of
    _fit_path covers the less accurate working curvature of a column not
    centred at its mean).

    An exact shift of a column shifts its values and order statistics by the
    same amount and leaves the distances unchanged, so every choice here and
    the design are the same to the last bit: the solver's path, convergence
    and resolution checks do not depend on where the origin of a column is.
    """
    p = x.shape[1]
    members = ctx.members
    some = not bool(np.all(members))
    xm = x[members] if some else x
    m = xm.shape[0]
    design = np.empty_like(x)
    err = np.zeros_like(x)
    ref = np.zeros(p)
    center = np.zeros(p)
    if m == 0:
        return x.copy(), ref, center, err
    srt = np.sort(xm, axis=0)
    ranks = [(m - 1) // 2, (m - 1) // 4, (3 * (m - 1)) // 4, 0, m - 1]
    for j in range(p):
        vals = np.unique(srt[:, j])
        if vals.size > 1:
            gaps = np.diff(vals)
            near = np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
            near_m = near[np.searchsorted(vals, xm[:, j])]
        else:
            near_m = np.full(m, np.inf)

        def loss(dm: np.ndarray, near_m: np.ndarray = near_m) -> int:
            # members whose value the design keeps to fewer than half the
            # digits that separate it from its nearest distinct neighbour
            return int(np.sum(_EPS * np.abs(dm) > _DESIGN_DIGITS * near_m))

        # The first minimum wins. Zero is the best possible loss.
        base_loss = m + 1
        for r in ranks:
            delta, error = _sub_err(x[:, j], srt[r, j])
            cost = loss(delta[members] if some else delta)
            if cost < base_loss:
                base_loss, ref[j], d, e1 = cost, srt[r, j], delta, error
                if cost == 0:
                    break
        dm = d[members] if some else d
        c = float(dm.mean())
        if np.isfinite(c):
            dc, e2 = _sub_err(d, c)
            if loss(dc[members] if some else dc) <= base_loss:
                center[j] = c
                design[:, j] = dc
                err[:, j] = e1 + e2
                continue
        design[:, j] = d
        err[:, j] = e1
    return design, ref, center, err


# A converged fit is checked in the original risk sets
# (:func:`_descends_in_original`): the coordinate descent stops on the relative
# change of the coefficients in its centred design, which can stop short of a
# stationary point where the design rounds distinct covariate values together
# or a few far values dominate the curvature. The check takes Newton steps
# along each coefficient in the original risk sets, and the fit has
# not converged if one moves its coefficient by more than this multiple of
# ``tol`` of the coefficient and also moves the linear predictor (the move
# times the covariate's spread within the risk sets) by more than that
# multiple of the largest effect (a coefficient times its spread); the
# multiple of ``tol`` is kept between ``_FIRST_ORDER_FLOOR`` and
# ``_FIRST_ORDER_CEILING``.
# On pbc, follic, the synthetic data, shifted and rescaled columns and
# simulated cohorts, with every penalty, standardized or not, converged fits
# move by at most 0.42 * tol at a tol of 1e-4 to 0.1; fits that stopped short
# move by 1 or more.
_FIRST_ORDER = 10.0
_FIRST_ORDER_FLOOR = 1e-5
_FIRST_ORDER_CEILING = 0.5


def _first_order_limit(tol: float) -> float:
    """The multiple of the largest effect a move must exceed for a fit to have
    not converged: ``_FIRST_ORDER * tol``, kept between ``_FIRST_ORDER_FLOOR``
    and ``_FIRST_ORDER_CEILING`` (:func:`_descends_in_original`, :func:`_active_step`)."""
    return min(max(_FIRST_ORDER * tol, _FIRST_ORDER_FLOOR), _FIRST_ORDER_CEILING)


# A first-order condition is not checked below this many units of rounding
# of the events' residuals (their size in the risk sets' frames).
_FIRST_ORDER_ROUNDING = 2.0**10
# Newton steps along one coefficient: at most this many, until one moves it
# by less than this fraction of the limit.
_NEWTON_STEPS = 50
_OFFSET_TRIES = 16
# Largest rounding error of the linear predictors the fast Newton steps
# allow before they are taken risk set by risk set (:func:`_event_stats`).
_ETA_SLACK = 2.0**-26
# Spread of the linear predictors beyond which the fast Newton steps' weights
# can underflow (exp(-700) is near float64's smallest normal number).
_WEIGHT_RANGE = 700.0
# Spread of a covariate beyond which its squared differences near overflow.
_SQUARE_POWER = 500
_SQUARE_RANGE = 2.0**_SQUARE_POWER
# What risk-set statistics return when they cannot be computed in float64.
_UNVERIFIED = object()
_NEWTON_RESOLUTION = 0.01
_NEWTON_SCREEN = 1e-3


def _first_order_steps(
    x: np.ndarray,
    scale: np.ndarray,
    beta: np.ndarray,
    eta: np.ndarray,
    ctx: RiskSetContext,
    penalty: _Penalty,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Per column of ``x`` (the kept columns of the original data, with
    ``scale`` and standardized coefficients ``beta``), at the fitted linear
    predictors ``eta``: the first-order gap of the penalized objective in the
    original risk sets, the Newton step it implies (on the scale of ``x``),
    the rounding below which the gap is not resolved, and the covariate's
    spread within the risk sets (the root of the information's diagonal over
    the number of events). ``None`` if a risk set is empty. Where the linear
    predictors spread over more than ``_WEIGHT_RANGE``, the column over more
    than ``_SQUARE_RANGE``, or its score or information is not finite, they
    are taken risk set by risk set (:func:`_event_stats`).

    The score of each column is summed over the events as ``x_i`` minus its
    weighted risk-set mean, both taken relative to a subject of that risk set
    (:func:`_stable_risk_sets`): only differences of the covariates within a
    risk set enter, which the original values keep even where the solver's
    centred design has rounded two of them together. At a nonzero
    coefficient the gap is that score minus ``n`` times the penalty's slope
    (in the solver's coordinates, times the scale); at a zero one, the amount
    by which the score exceeds ``n`` times the penalty's slope at zero
    (``lambda * alpha``). The step is the gap over the curvature: the
    information's diagonal plus the ridge part of the penalty.
    """
    n = x.shape[0]
    l1 = lam * penalty.alpha
    l2 = lam * (1.0 - penalty.alpha)
    st = _stable_risk_sets(eta, x, ctx, drags=False, diag=True)
    if st.empty:
        return None
    res = _event_residuals(x, ctx.time, ctx.is_cause, ctx.event_times, st)
    score = res.sum(axis=0)
    eidx = np.searchsorted(ctx.event_times, ctx.time[ctx.is_cause])
    with np.errstate(over="ignore", invalid="ignore"):
        # in halves: differences of values beyond 2**1021 overflow
        size = (
            np.abs(0.5 * x[ctx.is_cause] - 0.5 * x[st.frame[eidx]])
            + np.abs(0.5 * st.xbar_rel[eidx])
        ).sum(axis=0)
    rounding = (2.0 * _FIRST_ORDER_ROUNDING * np.finfo(float).eps) * size
    rounding[~np.isfinite(rounding)] = 0.0  # unknown: left to the Newton steps
    info = st.information[:, 0].copy()
    live = eta[ctx.members] if not np.all(ctx.members) else eta
    xm = x[ctx.members] if not np.all(ctx.members) else x
    with np.errstate(over="ignore", invalid="ignore"):
        span = np.ptp(xm, axis=0) if xm.shape[0] else np.zeros(x.shape[1])
    wide = live.size and float(np.max(live) - np.min(live)) > _WEIGHT_RANGE
    # weights that underflow can carry the moments, and squares overflow:
    # risk set by risk set
    unverified = []
    for j in range(x.shape[1]):
        if wide or span[j] > _SQUARE_RANGE or not (np.isfinite(info[j]) and np.isfinite(score[j])):
            got = _event_stats(x[:, j], eta, ctx)(0.0, 0.0)
            if got is None:
                return None
            if got is _UNVERIFIED:
                unverified.append(j)
            else:
                info[j], score[j], _ = got
    curvature = info + n * scale * scale * l2
    gap = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        b = float(beta[j])
        if b != 0.0:
            t = abs(b)
            sparse = l1 if penalty.kind == "lasso" else float(penalty.derivative(t, l1))
            gap[j] = score[j] - n * scale[j] * np.sign(b) * (sparse + l2 * t)
        else:
            gap[j] = np.sign(score[j]) * max(abs(score[j]) - n * scale[j] * l1, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.where(gap != 0.0, gap / curvature, 0.0)
    gap[unverified] = np.inf  # left to the Newton steps, which cannot verify them
    step[unverified] = np.inf
    rounding[unverified] = 0.0
    step[(gap != 0.0) & ~np.isfinite(curvature)] = np.inf  # a move without curvature
    spread = np.sqrt(np.maximum(info, 0.0) / max(int(ctx.is_cause.sum()), 1))
    return np.abs(gap), step, rounding, spread


def _member_offset(x: np.ndarray, members: np.ndarray) -> float:
    """The member value ``c`` that keeps every member's difference ``x - c``
    exact and, among those, makes the largest difference smallest (the
    smaller ``c`` on a tie); 0 without members. A shift of the linear
    predictors does not change a risk set, and adding ``c * delta`` to them
    would round away their differences. Only the ``_OFFSET_TRIES`` values
    nearest the middle of the members' range are tried; if none keeps the
    differences exact, ``c`` is the nearest. Since ``c`` is a member's value
    chosen by the members' differences alone, and a rounded difference
    depends only on the exact one, an exact shift of the column gives the
    same ``x - c``."""
    xm = x[members] if not np.all(members) else x
    if not xm.size:
        return 0.0
    values = np.unique(xm)
    lo, hi = values[0], values[-1]
    with np.errstate(over="ignore", invalid="ignore"):
        key = np.maximum(values - lo, hi - values)
    order = np.lexsort((values, key))
    best, size = values[order[0]], np.inf
    for i in order[:_OFFSET_TRIES]:
        if key[i] > size * (1.0 + 2.0**-50):
            break
        c = values[i]
        d = xm - c
        if np.all((d + c == xm) & (xm - d == c)):
            m = float(np.max(np.abs(d)))
            if m < size or (m == size and c < best):
                best, size = c, m
    return float(best)


def _offset_error(x: np.ndarray, members: np.ndarray) -> tuple[np.ndarray, float]:
    """``x - c`` for the ``c`` of :func:`_member_offset`, and a bound on the error, per unit of
    a coefficient step, of the linear predictors it moves: the rounding of
    each member's ``x - c`` plus that of the step times it. Infinite if a
    difference overflows."""
    c = _member_offset(x, members)
    step = x - c
    if not np.any(members):
        return step, 0.0
    xm, dm = x[members], step[members]
    with np.errstate(over="ignore", invalid="ignore"):
        back = dm - xm  # TwoSum of xm and -c: lost = (xm - c) - dm exactly
        lost = np.abs((xm - (dm - back)) + (-c - back))
        bound = float(np.max(np.abs(dm) * 2.0**-52 + lost))
    return step, (bound if np.isfinite(bound) else np.inf)


def _move_from_steps(stats, n, scale, beta, penalty, l1, l2, resolution):
    """The Newton steps of :func:`_newton_move` along one coefficient from
    ``beta``, with ``stats(delta, shift)`` giving the information and score
    after the last step ``delta`` (``shift``: all steps so far), ``None``
    when a risk set has no weight, or ``_UNVERIFIED`` when the weights
    overflow. Returns the move, the spread where the
    steps stop, and the sum of the steps' sizes."""
    b = beta
    spread = 0.0
    travelled = 0.0
    delta = 0.0
    for k in range(_NEWTON_STEPS):
        got = stats(delta, b - beta)
        if got is _UNVERIFIED:
            return np.inf, spread, travelled
        if got is None:
            return (np.inf if k else 0.0), spread, travelled
        info, score, events = got
        spread = np.sqrt(max(info, 0.0) / events)
        curvature = info + n * scale * scale * l2
        if b == 0.0 and abs(score) <= n * scale * l1:
            return abs(b - beta), spread, travelled
        if not (np.isfinite(curvature) and curvature > 0.0):  # a move of unknown size
            return np.inf, spread, travelled
        t = abs(b * scale)
        if b == 0.0:
            sign = np.sign(score)
            sparse = l1
        else:
            sign = np.sign(b)
            sparse = l1 if penalty.kind == "lasso" else float(penalty.derivative(t, l1))
        with np.errstate(over="ignore"):  # a step past float64 crosses zero
            delta = (score - n * scale * sign * (sparse + l2 * t)) / curvature
        if b != 0.0 and l1 > 0.0 and np.sign(b + delta) == -sign:
            delta = -b
        b += delta
        travelled += abs(delta)
        if b != 0.0 and abs(delta) <= resolution * abs(b):
            return abs(b - beta), spread, travelled
    return np.inf, spread, travelled


def _newton_move(
    x: np.ndarray,
    scale: float,
    beta: float,
    eta: np.ndarray,
    ctx: RiskSetContext,
    penalty: _Penalty,
    l1: float,
    l2: float,
    resolution: float,
) -> tuple[float, float]:
    """How far Newton steps along one coefficient, in the original risk sets
    (:func:`_first_order_steps`), move it from its value ``beta`` on the
    scale of ``x`` (the column's original values; ``eta``: the fitted linear
    predictors), and the covariate's spread within the risk sets where they
    stop. The steps stop once one moves the coefficient by at most
    ``resolution`` of itself, or at zero where the penalty's slope there
    (``l1``) holds it; a step that would cross zero stops at zero first
    unless the penalty is smooth there (``l1 == 0``), and from zero the steps
    go the way the score points. If the steps have not stopped after
    ``_NEWTON_STEPS``, or a later step leaves a risk set without weight or
    the coordinate without curvature, the move is not verified and is
    returned as infinite.
    The steps move the linear predictors by the column less one member's
    value (:func:`_member_offset`). If the rounding of that and of the
    additions to the linear predictors, summed over the steps, could move a
    linear predictor by more than ``_ETA_SLACK``, or the linear predictors
    spread over more than ``_WEIGHT_RANGE`` (where weights underflow), the
    column over more than ``_SQUARE_RANGE`` (where its squares overflow), or
    a step's score or information is not finite, they
    are taken again risk set by risk set (:func:`_event_stats`), each in the
    frame of its member with the largest weight, where values close to each
    other keep their differences however far the rest are.
    One step can understate the move: where a few far values dominate the
    curvature, it falls by orders of magnitude as the coefficient grows, and
    so does the spread. The curvature is the likelihood's plus the ridge part
    of the penalty; the bend of MCP and SCAD is left out."""
    n = x.shape[0]
    col = x[:, None]
    events = max(int(ctx.is_cause.sum()), 1)
    step, error = _offset_error(x, ctx.members)
    state = eta.copy()
    members = ctx.members if not np.all(ctx.members) else slice(None)
    added = [0.0]  # rounding of the additions to the linear predictors
    xm = x[members]
    # some weight could underflow, or the covariate's squares overflow
    with np.errstate(over="ignore", invalid="ignore"):
        wide = [bool(xm.size) and float(np.max(xm) - np.min(xm)) > _SQUARE_RANGE]

    def fast(delta, shift):
        if delta:
            state[:] += step * delta
            added[0] += float(np.max(np.abs(state[members]), initial=0.0)) * 2.0**-53
        live = state[members]
        if live.size and float(np.max(live) - np.min(live)) > _WEIGHT_RANGE:
            wide[0] = True
        st = _stable_risk_sets(state, col, ctx, drags=False, diag=True)
        if st.empty:
            return None
        score = float(_event_residuals(col, ctx.time, ctx.is_cause, ctx.event_times, st).sum())
        info = float(st.information[0, 0])
        if not (np.isfinite(info) and np.isfinite(score)):
            wide[0] = True
        return info, score, events

    move, spread, travelled = _move_from_steps(fast, n, scale, beta, penalty, l1, l2, resolution)
    if travelled * error + added[0] <= _ETA_SLACK and not wide[0]:
        return move, spread
    slow = _event_stats(x, eta, ctx)
    move, spread, _ = _move_from_steps(slow, n, scale, beta, penalty, l1, l2, resolution)
    return move, spread


def _integer_grid(values: np.ndarray) -> tuple[list[int], int]:
    """Finite float64 ``values`` as integers on one binary grid: ``values[i]
    == ints[i] / 2**bits`` exactly."""
    ratios = [float(v).as_integer_ratio() for v in values]
    bits = max((d.bit_length() - 1 for _, d in ratios), default=0)
    return [n << (bits - d.bit_length() + 1) for n, d in ratios], bits


def _relative(ints: list[int], top: int, bits: int) -> np.ndarray:
    """``(ints - top) / 2**bits`` rounded once to float64, kept within
    [-2200, 0] (larger values belong to members outside the risk set; below
    -2200 a weight times any float64 covariate squared underflows)."""
    floor = -(2200 << bits)
    return np.array([min(max(floor, v - top), 0) / (1 << bits) for v in ints])


def _times_exp(v: np.ndarray, log_w: np.ndarray, square: bool = False) -> np.ndarray:
    """``v * exp(log_w)`` (``v**2`` if ``square``) for ``v >= 0`` without
    the factors over- or underflowing on their own: the exponent of ``v`` is
    kept apart, and ``log_w`` is reduced by multiples of log(2) (Cody & Waite)."""
    mant, power = np.frexp(v)
    if square:
        mant, power = mant * mant, 2 * power
    k = np.floor(log_w / np.log(2.0))
    reduced = (log_w - k * 0.6931471803691238) - k * 1.9082149292705877e-10
    return np.ldexp(mant * np.exp(reduced), power + k.astype(np.int64))


def _event_stats(x: np.ndarray, eta: np.ndarray, ctx: RiskSetContext):
    """``stats`` for :func:`_move_from_steps` computed risk set by risk set
    from exact linear predictors: ``eta`` plus the steps so far times ``x``
    is formed once per step on an integer grid, the log censoring weights
    are added exactly, and each risk set is taken in the frame of its member
    with the largest weight, so only the log weights relative to it, and the
    covariate's differences from it, are rounded. Slow (risk sets with
    censoring weights cost a pass over their members in Python); used where
    one frame for all risk sets would round differences away."""
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(eta))):
        return lambda delta, shift: _UNVERIFIED
    order = np.argsort(ctx.time, kind="stable")
    start = np.searchsorted(ctx.time[order], ctx.event_times, side="left")
    back = np.flatnonzero(_is_competing(ctx.event, ctx.cause) & (ctx.g_s > 0.0))
    back = back[np.argsort(ctx.time[back], kind="stable")]
    before = np.searchsorted(ctx.time[back], ctx.event_times, side="left")
    cause = np.flatnonzero(ctx.is_cause)
    cause = cause[np.argsort(ctx.time[cause], kind="stable")]
    lo = np.searchsorted(ctx.time[cause], ctx.event_times, side="left")
    hi = np.searchsorted(ctx.time[cause], ctx.event_times, side="right")
    events = max(cause.size, 1)
    xi, xbits = _integer_grid(x)
    ei, ebits = _integer_grid(eta)
    # differences of values beyond 2**1021 overflow: take them in halves
    unit = 0.5 if float(np.max(np.abs(x), initial=0.0)) > 2.0**1021 else 1.0
    xh = x * unit

    def stats(delta, shift):
        if not np.isfinite(shift):
            return _UNVERIFIED
        sn, sd = float(shift).as_integer_ratio()
        pbits = xbits + sd.bit_length() - 1
        bits = max(pbits, ebits)
        z = [
            (e << (bits - ebits)) + ((v * sn) << (bits - pbits))
            for e, v in zip(ei, xi, strict=True)
        ]
        later = np.empty(order.shape[0], dtype=np.intp)  # largest from here on
        top = int(order[-1]) if order.shape[0] else 0
        for k in range(order.shape[0] - 1, -1, -1):
            row = int(order[k])
            if z[row] >= z[top]:
                top = row
            later[k] = top
        frame = cached = None
        score = info = 0.0
        for j in range(start.shape[0]):
            rows = order[start[j] :]
            w = ctx.g_e[j, ctx.cg_index[back[: before[j]]]] / ctx.g_s[back[: before[j]]]
            on = w > 0.0
            if np.any(on):
                rows = np.concatenate([rows, back[: before[j]][on]])
                lw, wbits = _integer_grid(np.log(w[on]))
                local = max(wbits, bits)
                mass = [z[i] << (local - bits) for i in rows]
                for k, v in enumerate(lw, rows.shape[0] - len(lw)):
                    mass[k] += v << (local - wbits)
                best = max(range(len(mass)), key=mass.__getitem__)
                r = int(rows[best])
                rel = _relative(mass, mass[best], local)
            else:
                if rows.shape[0] == 0:
                    return None
                r = int(later[start[j]])
                if frame != z[r]:
                    frame = z[r]
                    cached = _relative(z, frame, bits)
                rel = cached[rows]
            weight = np.exp(rel)
            total = weight.sum()
            weight = weight / total
            dx = xh[rows] - xh[r]
            # weights that underflow can still carry the moments of far values
            tiny = rel < -700.0
            if np.any(tiny):  # their products taken in logs
                lt = rel[tiny] - np.log(total)
                dt = dx[tiny]
                mean = float(weight[~tiny] @ dx[~tiny]) + float(
                    (np.sign(dt) * _times_exp(np.abs(dt), lt)).sum()
                )
                far = float(_times_exp(np.abs(dt - mean), lt, square=True).sum())
                dev = np.sqrt(weight[~tiny]) * (dx[~tiny] - mean)
                second = float(dev @ dev) + far
            else:
                mean = float(weight @ dx)
                dev = np.sqrt(weight) * (dx - mean)  # squares of far values overflow
                second = float(dev @ dev)
            score += float(((xh[cause[lo[j] : hi[j]]] - xh[r]) - mean).sum())
            info += float(hi[j] - lo[j]) * second
        if unit != 1.0:
            with np.errstate(over="ignore"):
                score, info = score / unit, info / (unit * unit)
        if not np.isfinite(score):
            return _UNVERIFIED
        if not np.isfinite(info):  # unknown curvature: no step can be verified
            info = np.inf
        return info, score, events

    return stats


def _check_units(
    x: np.ndarray, scale: np.ndarray, members: np.ndarray, beta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``x`` and ``scale`` with every column multiplied by the power of two
    that brings its span within the risk sets' members into [0.5, 1), the
    unit in which :func:`_descends_in_original` checks a fit. The check then
    sees the same numbers whatever power-of-two unit the column came in,
    except where that unit rounded the column (a value below float64's range
    after the change, which is then off by less than its smallest number). A
    column is not scaled down so far that its coefficient in the new unit
    (``beta / scale``) overflows or its scale leaves float64's normal range,
    nor up so far that a member's value or its scale overflows; a column
    constant within the members is left as it is. Rows of subjects outside
    every risk set are set to 0: they carry no weight in the check, and a
    large value there must not limit the unit. Standardized coefficients,
    effects and relative moves do not change."""
    # the Newton iteration's unit (span over the members in [0.5, 1)), then
    # the limits below; its own cap on the members' values is applied again
    # last, which gives the same shift
    shift = _working_units(x, members)
    xm = x[members] if not np.all(members) else x
    top = np.max(np.abs(xm), axis=0) if xm.shape[0] else np.zeros(x.shape[1])
    # scaling down: keep the coefficient in the new unit below 2**1022 (the
    # check moves it by Newton steps) and the scale a normal number
    with np.errstate(divide="ignore", over="ignore"):
        raw = np.abs(beta / scale)
    shift = np.maximum(shift, np.where(raw > 0.0, np.frexp(raw)[1] - 1022, shift))
    shift = np.maximum(shift, -1021 - np.frexp(scale)[1])
    # scaling up: keep every value below 2**1022 and the scale finite
    shift = np.minimum(shift, 1022 - np.frexp(top)[1])
    shift = np.minimum(shift, 1023 - np.frexp(scale)[1])
    if not np.all(members):
        x = np.where(members[:, None], x, 0.0)
    if not np.any(shift):
        return x, scale
    return np.ldexp(x, shift), np.ldexp(scale, shift)


def _descends_in_original(
    x: np.ndarray,
    scale: np.ndarray,
    beta: np.ndarray,
    eta: np.ndarray,
    ctx: RiskSetContext,
    penalty: _Penalty,
    lam: float,
    tol: float,
    units: np.ndarray,
) -> bool:
    """Whether the penalized objective still decreases along one of the
    covariates ``x`` at the fitted linear predictors ``eta``. For each column
    whose first-order gap exceeds its rounding (:func:`_first_order_steps`),
    Newton steps along its coefficient are taken (:func:`_newton_move`: from
    every such zero coefficient, and from a nonzero one whose first step
    exceeds ``tol`` of it, at most ``_NEWTON_SCREEN``, or moves the linear
    predictor by a hundredth of the limit below). Coefficients move one at a
    time: a decrease that needs two nearly collinear covariates to move
    together is checked separately by the joint step. The fit
    descends along the column if the steps move the coefficient by more than
    ``_FIRST_ORDER * tol`` of itself (at least ``_FIRST_ORDER_FLOOR``, at most
    ``_FIRST_ORDER_CEILING``; always from zero) and move the linear predictor,
    per unit of the covariate's spread within the risk sets, by more than
    that multiple of the largest effect (a coefficient times its covariate's
    spread; effects are compared as logs, so ones below float64's range
    still count). With every coefficient zero, the move must exceed the size the
    solver sets to zero (:func:`_snap_to_zero`). Steps that have not settled
    within ``_NEWTON_STEPS`` leave the fit unverified, and it descends. Effects do not depend on the
    units of the covariates, nor on values of subjects whose weight in the
    risk sets is negligible. The check runs in the unit of :func:`_check_units`,
    so a column's power-of-two unit does not reach it.
    """
    limit = _first_order_limit(tol)
    x, scale = _check_units(x, scale, ctx.members, beta)
    found = _first_order_steps(x, scale, beta, eta, ctx, penalty, lam)
    if found is None:
        return False
    gap, step, rounding, spread = found
    raw = beta / scale
    with np.errstate(divide="ignore"):
        # effects as logs: products of tiny coefficients and spreads underflow
        log_effect = np.where(
            (raw != 0.0) & (spread > 0.0), np.log(np.abs(raw)) + np.log(spread), -np.inf
        )
    allowed = float(np.max(log_effect, initial=-np.inf)) + np.log(limit)
    none = bool(np.all(beta == 0.0))  # every coefficient zero (effects may underflow)
    resolved = gap > rounding

    def above(move, spread_end, j):
        """Whether ``move * max(spread[j], spread_end)`` exceeds the
        allowance, in logs."""
        with np.errstate(divide="ignore"):
            return np.log(move) + np.log(max(spread[j], spread_end)) > allowed

    snap = _NUMERICAL_ZERO * np.minimum(units, 1.0) / scale
    zero = beta == 0.0
    l1 = lam * penalty.alpha
    l2 = lam * (1.0 - penalty.alpha)
    for j in np.flatnonzero(resolved & zero & (step != 0.0)):
        move, spread_end = _newton_move(
            x[:, j],
            float(scale[j]),
            0.0,
            eta,
            ctx,
            penalty,
            l1,
            l2,
            _NEWTON_RESOLUTION * limit,
        )
        if np.isinf(move) or (move > snap[j] if none else above(move, spread_end, j)):
            return True
    if none:
        return False
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        relative = np.abs(step) / np.abs(raw)
        moved = np.log(np.abs(step)) + np.log(spread)
    screen = (relative > min(tol, _NEWTON_SCREEN)) | (moved > np.log(_NEWTON_RESOLUTION) + allowed)
    for j in np.flatnonzero(resolved & ~zero & screen):
        move, spread_end = _newton_move(
            x[:, j],
            float(scale[j]),
            float(raw[j]),
            eta,
            ctx,
            penalty,
            l1,
            l2,
            _NEWTON_RESOLUTION * limit,
        )
        if np.isinf(move) or (move > limit * abs(raw[j]) and above(move, spread_end, j)):
            return True
    return False


def _stays_zero(penalty, z: float, v: float, v_exact: float, lam: float, line: _Line) -> bool:
    """Whether the search along a coordinate from zero (:func:`_zero_lambda`) stays there at ``lam``."""
    l1, l2 = lam * penalty.alpha, lam * (1.0 - penalty.alpha)
    b, tail = _coordinate_step(penalty, z, l1, l2, v, 0.0, lambda: line, v_exact, search=True)
    return b == 0.0 and tail is None


def _zero_lambda(
    penalty: _Penalty, z: float, v: float, v_exact: float, lam_kkt: float, line: _Line
) -> float:
    """Smallest ``lambda`` at which the search along coordinate ``j`` from
    ``beta_j = 0`` (:func:`_coordinate_step` with ``search``) stays at zero.

    ``z`` and ``v`` are the surrogate's linear and curvature terms at
    ``beta = 0`` and ``v_exact`` the exact curvature there, ``lam_kkt`` the
    KKT bound ``|z| / alpha`` and ``line`` the unpenalized objective along
    coefficient ``j``. Where zero is already the
    update at the KKT bound (always for LASSO, ridge and elastic net; for MCP
    and SCAD only if no point along the coordinate beats zero) that bound is
    returned. Otherwise the
    threshold is found by bisection: a larger ``lambda`` raises the penalty at
    every nonzero ``b``, so zero stays the update above it.
    """
    if lam_kkt == 0.0 or v <= 0.0:
        return lam_kkt

    def is_zero(lam: float) -> bool:
        return _stays_zero(penalty, z, v, v_exact, lam, line)

    if is_zero(lam_kkt):
        return lam_kkt
    lo, hi = lam_kkt, 2.0 * lam_kkt
    while not is_zero(hi):
        lo, hi = hi, 2.0 * hi
    while hi - lo > 1e-4 * hi:  # the grid only needs zero at its start
        mid = 0.5 * (lo + hi)
        if is_zero(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _lambda_grid(
    x_std: np.ndarray,
    ctx: RiskSetContext,
    penalty: _Penalty,
    n_lambda: int,
    lambda_min_ratio: float,
    units: np.ndarray,
) -> np.ndarray:
    """Descending ``lambda`` path: ``lambda_max`` down to ``ratio * lambda_max``.

    ``lambda_max`` is the smallest ``lambda`` at which the first coordinate
    sweep from ``beta = 0`` keeps every penalized coefficient at zero. For the
    convex penalties it is the KKT bound ``max_j |grad_j pl(0)| / (n * alpha)``,
    with a floor on ``alpha`` so a usable path is produced for ridge. For MCP
    and SCAD at low curvature, zero can satisfy that bound and still not be the
    update (see :func:`_coordinate_step`), so each coordinate's threshold comes
    from :func:`_zero_lambda`.
    """
    n = x_std.shape[0]
    pl_along = ctx.along
    res0 = _psh_working(np.zeros(n), ctx)
    st0, w0 = res0[0], res0[1]
    grad0 = x_std.T @ st0
    lam_kkt = np.abs(grad0) / (n * max(penalty.alpha, 1e-3))
    if penalty.kind != "lasso":
        v0 = ((x_std * x_std).T @ w0) / n
        eta0 = np.zeros(n)
        v_exact = pl_along.curvatures(eta0, x_std, np.where(ctx.is_cause, 1.0, 0.0) - st0)
        # Only the largest threshold is used. A column that stays at zero a
        # little below the largest so far (by more than the bisection's 1e-4)
        # has a lower threshold, and is not bisected.
        top = 0.0
        for j in np.argsort(-lam_kkt, kind="stable"):
            args = (penalty, float(grad0[j]) / n, float(v0[j]), float(v_exact[j]))
            line = _line_along(pl_along, eta0, x_std, j, 0.0, units[j])
            below = top * (1.0 - 2e-4)
            if lam_kkt[j] < below and v0[j] > 0.0 and _stays_zero(*args, below, line):
                continue
            top = max(top, _zero_lambda(*args, float(lam_kkt[j]), line))
        lam_kkt = np.array([top])
    lambda_max = float(np.max(lam_kkt)) if lam_kkt.size else 0.0
    if not np.isfinite(lambda_max) or lambda_max <= 0.0:
        lambda_max = 1.0
    log_grid = np.linspace(np.log(lambda_max), np.log(lambda_max * lambda_min_ratio), n_lambda)
    return np.exp(log_grid)


def _why_unconverged(status: np.ndarray, max_iter: int) -> str:
    """Why the lambdas that neither converged nor were found separated
    stopped (``status`` from :func:`_fit_path`), for the warnings:
    ``max_iter`` (increase it and refit) or early, where the fit degenerated
    (more iterations do not help)."""
    reached = int((status == "max_iter").sum())
    early = int(np.isin(status, ("stopped early", "not fitted")).sum())
    stalled = int((status == "stalled").sum())
    unresolved = int((status == "unresolved").sum())
    not_stationary = int((status == "not stationary").sum())
    beyond = int((status == "out of range").sum())
    unverified = int((status == "unverified").sum())
    parts = []
    if reached:
        parts.append(f"{reached} reached max_iter={max_iter}: increase it and refit")
    if early:
        parts.append(
            f"{early} stopped early, where the deviance or a risk set degenerated, which "
            "more iterations do not fix"
        )
    if stalled:
        parts.append(
            f"{stalled} stalled: the penalized objective did not decrease beyond rounding "
            f"for {_STALL_AFTER} sweeps, as when covariates far from zero leave the "
            "working quantities with few digits, which more iterations do not fix: "
            "rescale or centre the covariates"
        )
    if unresolved:
        parts.append(
            f"at {unresolved} the linear predictors are too large for float64 to resolve "
            "the differences between the subjects that dominate some risk sets, which "
            "more iterations do not fix: rescale or centre the covariates"
        )
    if not_stationary:
        parts.append(
            f"at {not_stationary} the fit stopped where, in the original risk sets, the "
            "penalized objective still decreases along a covariate (as when the solver's "
            "centred design rounds distinct values together, or a few far values dominate "
            "the curvature), which more iterations do not fix: rescale or centre the "
            "covariates"
        )
    if beyond:
        parts.append(
            f"at {beyond} a coefficient in the unit of X is beyond float64's range, so "
            "there is no estimate to report: rescale the covariates"
        )
    if unverified:
        parts.append(
            f"at {unverified} the coordinate descent stopped but the joint check "
            "could not verify the fit, so it may not be at the "
            "minimum, which more iterations do not fix: the curvature is not positive "
            "definite (as with nearly collinear covariates and no ridge part: drop or "
            "combine them, or add a ridge part, l1_ratio < 1; or with MCP/SCAD on a "
            "concave piece), an MCP/SCAD coefficient is at a kink of its penalty, the score lacks "
            "sufficient precision, or no halving of the joint Newton step gives the "
            "decrease it predicts"
        )
    return "; ".join(parts)


def _count(n: int, noun: str) -> str:
    """``"1 lambda"``, ``"3 lambdas"``: a count with its noun, for warnings."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _select(
    lambdas: np.ndarray, criterion: np.ndarray, converged: np.ndarray, intervals: dict
) -> tuple[int | None, list[int], bool]:
    """Choose a prediction penalty and retain uncertainty about the winner.

    A ridge interval can be valid even when the BIC point estimate is
    unavailable. A scored zero penalty has no ridge interval. Plain paths
    retain their exact minimum rule. Neither rule depends on input order.
    """
    eligible = converged & np.isfinite(criterion)
    if intervals:
        scores = {i: bounds for i, bounds in intervals.items() if converged[i]}
        for i in np.flatnonzero(eligible):
            scores.setdefault(i, (criterion[i], criterion[i]))
        candidates = jr.contenders(scores)
    elif eligible.any():
        minimum = criterion[eligible].min()
        candidates = np.flatnonzero(eligible & (criterion == minimum)).tolist()
    else:
        candidates = []

    if not candidates:
        return None, [], False
    best = int(max(candidates, key=lambdas.__getitem__))
    if not intervals:
        return best, [best], True
    resolved = bool(eligible[best] and np.all(lambdas[candidates] == lambdas[best]))
    return best, candidates, resolved


# The sandwich's bread ``I + n P``, scaled to a unit diagonal, is taken as
# singular when its smallest eigenvalue is at most this: the square of
# FineGrayRegression's rank cutoff on the design (_RANK_TOL = eps**0.375), the
# scale of the information along a direction that cutoff calls dependent.
_SE_SINGULAR = float(np.finfo(np.float64).eps) ** 0.75


def _information_root(x, b, ctx):
    """Compress weighted risk-set differences only after centering them."""
    return _compress_information(_stable_risk_sets(x @ b, x, ctx, drags=False, factor=True))


def _compress_information(stats):
    if stats.empty or not np.isfinite(stats.information).all():
        raise np.linalg.LinAlgError
    return np.linalg.qr(stats.information, mode="r")


def _scaled_svd(root, correction):
    """Factor the augmented design on a unit diagonal.

    The caller chooses the rank threshold for its own calculation.
    """
    stack = np.vstack((root, np.diag(np.sqrt(correction))))
    scale = np.hypot.reduce(stack, axis=0)
    if not (np.all(np.isfinite(scale)) and np.all(scale > 0)):
        raise np.linalg.LinAlgError
    u, values, vt = np.linalg.svd(stack / scale, full_matrices=False)
    return u, values, vt, scale


def _sandwich_sd(root, correction, raw, scale_keep, beta, ctx):
    """Row norms of (F.T F + diag(correction))^-1 F.T via augmented least squares.

    The columns are normalized before the SVD so the rank decision is
    invariant to changes of units. Only the data rows contribute to the
    covariance. Penalty rows contribute to the solve but carry no noise.
    """
    u, values, vt, scale = _scaled_svd(root, correction)
    if values[-1] <= np.sqrt(_SE_SINGULAR):
        raise np.linalg.LinAlgError
    if len(values) == 1:
        # A dominant penalty can erase the data rows in the left
        # singular vector. Divide by the augmented norm twice instead.
        sd = (np.hypot.reduce(root, axis=0) / scale) / scale
    else:
        influence = (vt.T / values) @ u[: len(root)].T
        norms = np.hypot.reduce(influence, axis=1)
        # Roundoff in the factor is amplified by the inverse information.
        # A small influence row needs accuracy relative to its OWN size.
        noise = len(values) * np.finfo(float).eps / values[-1] ** 2
        if np.any(noise > 1e-8 * norms):
            sd = _penalized_precision.sandwich_sd(raw, scale_keep, beta, ctx, correction)
        else:
            sd = norms / scale
    if not np.all(np.isfinite(sd)):
        raise np.linalg.LinAlgError
    return sd


def _sandwich_se_path(
    n: int,
    coef_path_std: np.ndarray,
    lambdas: np.ndarray,
    scale_keep: np.ndarray,
    penalty: _Penalty,
    x,
    ctx,
    no_estimate: np.ndarray,
    raw,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-lambda sandwich SE on the standardized scale, then unscaled.

    ``se_j(lambda) = sqrt(diag( M I M )) / scale_j`` with
    ``M = inv(I + n P)``, ``I`` the observed information of the weighted
    Fine-Gray partial likelihood at the fitted coefficients (the full matrix,
    as ``FineGrayRegression`` uses), and ``P``
    the diagonal penalty correction ``p'_lambda(|beta_j|) / |beta_j|`` from
    :meth:`_Penalty.curvature`. This is the sandwich of Fan & Li (2001, eq. 3.10)
    in its model-based form: the observed information stands in for the
    covariance of the score. Both are restricted to the selected (nonzero)
    coefficients when the penalty has an active L1-type part.
    Coefficients it sets to zero, and every coefficient at a lambda in
    ``no_estimate``, get NaN, and so does every coefficient at a lambda where
    ``I + n P``, scaled to a unit diagonal, has an eigenvalue at most
    ``_SE_SINGULAR`` (the second array returned flags these): a pseudo-inverse
    there drops the nearly flat direction and gives the coefficients along it
    standard errors far too small (0.20 where the information gives 2.4e7 for
    two columns agreeing to 2**-26 at lambda = 0). The flag also covers
    a failed higher-precision check. Ridge selects nothing, so every
    coefficient keeps its standard error. As ``lambda -> 0`` this is the
    unpenalized model-based SE (``FineGrayRegression`` with its default
    ``robust_se=False``), and it does not depend on where the covariates
    are centred. crrp uses the diagonal working curvature of the coordinate
    descent in place of ``I``, which is neither.
    """
    se_kept = np.full(coef_path_std.shape, np.nan)  # not selected: no standard error
    singular = np.zeros(lambdas.shape[0], dtype=bool)
    for li in range(lambdas.shape[0]):
        if no_estimate[li]:
            continue
        b = coef_path_std[:, li]
        lam = float(lambdas[li])
        active = penalty.selected(b, lam)
        if not active.any():
            continue
        # A zero coefficient leaves the linear predictor unchanged, so the
        # information on the active columns alone is the active block exactly.
        pdiag = penalty.curvature(np.abs(b[active]), lam)
        try:
            root = _information_root(x[:, active], b[active], ctx)
            se_kept[active, li] = _sandwich_sd(
                root, n * pdiag, raw[:, active], scale_keep[active], b[active], ctx
            )
        except (np.linalg.LinAlgError, ArithmeticError):
            singular[li] = True
    se_kept = se_kept / scale_keep[:, None]
    return se_kept, singular


# ---------------------------------------------------------------------------
# Fit artifacts container
# ---------------------------------------------------------------------------


@dataclass
class _PFGState:
    """Non-public artifacts needed by ``predict_cumulative_incidence``."""

    baseline_times: np.ndarray
    baseline_cum_hazard: np.ndarray
    # log cumulative baseline hazard, kept when the hazard underflows
    baseline_log_cum_hazard: np.ndarray | None = None
    # "log" for models fitted now; "0.11.0" predicts exactly as 0.11.0 did. A
    # pickled state without it gets it from __setstate__ (see _FGState).
    prediction: str = "log"
    # The covariate values the baseline is at (None: zero); as in _FGState,
    # predictions use X - x_centre.
    x_centre: np.ndarray | None = None
    # log Λ_0 = rel - offset where baseline_log_cum_hazard cannot hold its
    # O(1) part (None otherwise); as in _FGState.
    baseline_log_cum_hazard_offset: np.ndarray | None = None
    baseline_log_cum_hazard_rel: np.ndarray | None = None
    # The offset subjects' covariates and rows, as in _FGState.
    baseline_offset_x: np.ndarray | None = None
    baseline_offset_at: np.ndarray | None = None

    def __setstate__(self, state: dict) -> None:
        _restore_prediction_mode(self, state)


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
        Elastic-net mixing ``alpha``: the penalty on a coefficient ``t`` is
        ``P(|t|; alpha * lambda) + (1 - alpha) * lambda * t^2 / 2``, where
        ``P(.; l)`` is the L1 penalty ``l |t|`` for ``"lasso"`` /
        ``"elasticnet"`` and the MCP or SCAD penalty with parameter ``l`` (and
        ``gamma``) for those: for MCP/SCAD, ``alpha`` scales their ``lambda``,
        not the whole penalty. Ignored for ``"ridge"`` (fixed at ``0``) and
        ``"lasso"`` (fixed at ``1``). Use ``"elasticnet"`` to mix L1 and L2.
        Must be in ``(0, 1]`` otherwise. The automatic
        grid starts at the smallest ``lambda`` that sets every coefficient to
        zero, computed with ``alpha`` at least ``0.001`` (as glmnet does), so
        with ``l1_ratio`` below ``0.001`` the first ``lambda`` can leave
        coefficients nonzero.
    gamma : float or None, default None
        Concavity parameter for MCP (finite, > 1; default 2.7) and SCAD
        (finite, > 2; default 3.7). Ignored for the convex penalties.
    n_lambda : int, default 100
        Number of ``lambda`` values on the auto-generated path.
    lambda_min_ratio : float, default 0.001
        Smallest ``lambda`` as a fraction of ``lambda_max``, in ``(0, 1)``.
    lambdas : array-like or None, default None
        Explicit ``lambda`` grid; overrides ``n_lambda`` /
        ``lambda_min_ratio``. A non-empty 1-D array of finite, non-negative
        values (0 is no penalty). Sorted to descending order internally.
    standardize : bool, default True
        Scale covariates to unit variance before fitting; the penalty then
        acts on the standardized coefficients (coefficients are reported on
        the original scale). Covariates are always centred, which does not
        change the model. The scale of each covariate comes from all
        subjects, also from subjects who enter no risk set (for example,
        subjects censored before the first event). Such subjects do not change
        the partial likelihood, but through the scale they change the penalty,
        so they can change which covariates a penalized fit selects. Use
        ``standardize=False`` with covariates on a scale you choose if this is
        not wanted. With ``standardize=False`` the standard errors are
        computed in the unit of ``X``: for a column multiplied by about
        ``2**512`` or ``2**-512`` they can be ``inf`` while ``converged_`` is
        True, or the fit can raise a ``LinAlgError``. Keep such columns on an
        ordinary scale, or use ``standardize=True``.
    cause : int, default 1
        Cause-of-interest event code.
    cencode : int, default 0
        Censoring event code. Event codes must be non-negative
        integers, except this one.
    cv : int or None, default None
        If a positive integer ``K``, select ``lambda`` by ``K``-fold
        cross-validation of the weighted partial likelihood, scored as in
        Verweij & van Houwelingen (1993): each fold contributes the full-data
        log partial likelihood minus that of the other folds, both at the
        coefficients fitted without it. ``K`` must be between 2 and the
        number of subjects. Otherwise ``lambda`` is chosen by BIC over the
        path. A fold is scored through its subjects' places in the full-data
        risk sets, so it needs no target events of its own; with very few
        target events most folds hold none, and the selection rests on little
        information.
    cv_random_state : int or None, default None
        Seed for the cross-validation fold split.
    n_jobs : int or None, default None
        Parallelism for the cross-validation folds (``joblib``);
        ``None`` -> serial, ``-1`` -> all cores. The selected ``lambda``
        is unaffected by scheduling. Unused when ``cv`` is ``None``.
    max_iter : int, default 1000
        Maximum coordinate sweeps or positive ridge Newton iterations per ``lambda`` (a positive integer).
    tol : float, default 1e-4
        Relative-change convergence tolerance (finite, >= 0). For convex
        fits with multiple covariates, a joint check also bounds the possible
        improvement of the penalized objective on the deviance scale by
        ``10 * tol``, clipped to [1e-5, 0.5]. The joint check for MCP and
        SCAD is local to the current smooth piece.
        Positive ridge uses joint Newton steps and a residual bound on the
        slopes. Overlapping score intervals trigger higher precision.
        The roundoff allowances are estimates. Unverified ridge fits have
        NaN standard errors and BIC and cannot be selected.

    Attributes
    ----------
    selection_resolved_ : bool
        Whether a single penalty was identified. On an unresolved ridge
        comparison the largest candidate supplies predictions, with a warning.
    lambda_candidates_ : ndarray
        Penalties remaining after score comparison. Empty if none converged.
    coef_ : ndarray, shape (n_features,)
        Coefficients at the selected ``lambda``.
    se_ : ndarray, shape (n_features,)
        Model-based sandwich standard errors at the selected ``lambda`` (Fan &
        Li 2001, eq. 3.10, with the observed partial-likelihood information
        in place of the score covariance), for the selected
        (nonzero) coefficients; NaN for coefficients an L1-type penalty sets
        to zero (ridge keeps every coefficient). A numerically singular
        penalized information matrix or a sandwich that cannot be resolved
        even at higher precision gives NaN standard errors. As
        ``lambda -> 0`` they equal ``FineGrayRegression``'s model-based
        standard errors (``robust_se=False``, its default).
    lambda_ : float
        Penalty used for prediction. If a ridge fit converged but
        ``selection_resolved_`` is False, this is the largest value in
        ``lambda_candidates_``. Do not report it as a unique minimum.
        Selection by BIC or cross-validation only
        considers ``lambda`` values whose full-data fit converged
        (``converged_path_`` True). The others stay in the path attributes for
        diagnosis. If none converged, ``lambda_`` is the largest, ``coef_`` its
        last iterate, ``converged_`` False, and ``fit`` warns to increase
        ``max_iter``.
        A ``lambda`` with a coefficient beyond float64 in the unit of ``X`` has no estimate, NaN
        standard errors and BIC, and is not selected. Reported anyway, it gives NaN ``predict``
        and ``score``, and a cumulative incidence of 0 before the first target event, NaN after.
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
        ``deviance + df * log(n)`` along the path (``df`` = #nonzero). NaN
        where there is no finite estimate or the positive ridge support
        cannot be determined (see ``selection_resolved_``).
    n_iter_path_ : ndarray of int, shape (n_lambda,)
    converged_path_ : ndarray of bool, shape (n_lambda,)
        False also where the penalized objective has no finite minimizer (a
        coefficient, or the fitted combination of coefficients, keeps
        improving the fit as it grows on the flat part of an MCP/SCAD
        penalty, or with no penalty at ``lambda = 0``). The
        standard errors and ``bic_path_`` there are NaN, and neither BIC nor
        cross-validation selects such a ``lambda``. If no ``lambda`` has one,
        ``lambda_`` is the largest, ``coef_`` is where the search stopped, and
        ``fit`` warns. Separation (every target event's subject has the
        largest value in its risk set) is checked at the fitted point of each
        ``lambda``: along each covariate, with the other coefficients at their
        fitted values, and along the fitted linear predictor ``X @ coef``
        (also after slow sweeps). A coefficient whose flat tail wins during
        the sweeps is kept finite, as the other coefficients can still move,
        so the verdict is about the fitted point and not about an intermediate
        iterate that depends on the column order. Separation along a
        combination of covariates is not detected in general, only along the
        fitted direction itself: a jointly separated fit can still be reported
        as converged, or reach ``max_iter``, with very large coefficients and
        standard errors, and on such data which ``lambda`` values are flagged
        can depend on the column order.
    lambda_min_ : float or None
        CV-deviance-minimizing ``lambda`` (only when ``cv`` is set), among the
        ``lambda`` values whose full-data fit converged. None if no fit
        converged or if ridge selection is unresolved.
    lambda_1se_ : float or None
        Largest ``lambda`` within one SE of the CV minimum, among the same
        ``lambda`` values. None if ``lambda_min_`` is None. Also None if only
        one fold is valid because the standard error is then undefined.
        ``cv_deviance_`` still reports every ``lambda``.
    cv_deviance_ : ndarray or None
        CV deviance per ``lambda``: ``-2`` times the cross-validated partial
        likelihood, summed over the valid folds. NaN for a ``lambda`` that a
        valid fold could not score: its training fit there did not converge,
        has no finite estimate, or has no finite partial likelihood.
    cv_deviance_se_ : ndarray or None
        Standard error of the CV deviance per ``lambda`` (NaN with one valid fold).
        It is the spread of the valid folds' deviances, so with two or three
        valid folds it says little; with very few target events (where folds
        are skipped) neither it nor ``lambda_1se_`` is a reliable guide.
    cv_n_valid_folds_ : int or None
        Number of folds that could be scored. A fold needs cause-of-interest
        events in its training part (the other folds), or no model can be
        fitted without it. It needs none of its own: its subjects still enter
        the full-data risk sets. Folds without such events are skipped with a
        warning, and nothing else makes a fold invalid: a ``lambda`` that a
        valid fold cannot score (its training fit did not converge, has no
        finite estimate or partial likelihood, or has linear predictors too
        large for float64 to resolve, there or on all the data) has no CV
        deviance and is not selected, so which folds rank the ``lambda``
        values does not depend on the grid. ``fit`` raises ``ValueError``
        when no ``lambda`` can be scored and some full-data fit converged or
        every ``lambda`` was flagged for separation.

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
            if not (np.isfinite(gamma) and gamma > 1.0):
                raise ValueError(f"gamma must be > 1 for MCP and finite; got {gamma}")
        elif self.penalty == "scad":
            prox_kind = "scad"
            gamma = 3.7 if self.gamma is None else float(self.gamma)
            if not (np.isfinite(gamma) and gamma > 2.0):
                raise ValueError(f"gamma must be > 2 for SCAD and finite; got {gamma}")
        else:
            prox_kind = "lasso"
            gamma = float("nan")
        return _Penalty(prox_kind, alpha, gamma)

    def _check_iteration_params(self) -> None:
        """Validate ``tol``, ``max_iter`` and ``lambda_min_ratio`` (the explicit
        grid is checked by :meth:`_explicit_lambdas`)."""
        tol = self.tol
        if not (isinstance(tol, numbers.Real) and np.isfinite(tol) and tol >= 0.0):
            raise ValueError(f"tol must be a finite number >= 0; got {tol!r}")
        max_iter = self.max_iter
        if not (
            isinstance(max_iter, numbers.Integral)
            and not isinstance(max_iter, bool)
            and max_iter >= 1
        ):
            raise ValueError(f"max_iter must be a positive integer; got {max_iter!r}")
        if self.lambdas is None:
            ratio = self.lambda_min_ratio
            if not (isinstance(ratio, numbers.Real) and 0.0 < ratio < 1.0):
                raise ValueError(f"lambda_min_ratio must be in (0, 1); got {ratio!r}")

    def _explicit_lambdas(self) -> np.ndarray:
        """``lambdas`` as a descending float64 grid: a non-empty 1-D array of
        finite, non-negative values."""
        lambdas = np.asarray(self.lambdas, dtype=np.float64)
        if lambdas.ndim != 1:
            raise ValueError(f"lambdas must be a 1-D array; got shape {lambdas.shape}")
        if lambdas.size < 1:
            raise ValueError("lambdas must be non-empty")
        if not np.all(np.isfinite(lambdas)):
            raise ValueError("lambdas must be finite (no NaN or inf)")
        if np.any(lambdas < 0.0):
            raise ValueError("lambdas must be non-negative")
        return np.sort(lambdas)[::-1].copy()

    # -- input handling -----------------------------------------------------

    def _prepare(self, x, time_arr, event_arr, cengroup):
        """Validate / normalize inputs; build the IPCW machinery and the
        risk sets of these data once.

        Returns ``(x, ctx)``: the design as floats and its
        :class:`RiskSetContext` (internal event coding, censoring = 0).
        """
        reject_masked(x, "X")
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"X must be 2-D; got shape {x.shape}")
        check_finite_X(x)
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
        ctx = RiskSetContext.build(
            time_arr, event_internal, cg_index, cause, event_times,
            g_at_event_times, g_at_subject_times, X=x,
        )  # fmt: skip
        return x, ctx

    # -- fit ----------------------------------------------------------------

    def _path(
        self, X, time_arr, event_arr, cengroup, *, refine=(), bic=False, compute_se=True
    ) -> dict:
        """Fit the coefficient path over the lambda grid.

        Shared by :meth:`fit` and the cross-validation folds, which use the
        coefficient path and the training data's IPCW quantities. Returns the
        intermediate arrays :meth:`fit` uses for standard errors, BIC and the
        baseline hazard.
        """
        penalty = self._resolve_penalty()
        self._check_iteration_params()
        explicit = None if self.lambdas is None else self._explicit_lambdas()
        # The data's weights, risk-set members and centre, computed here once:
        # a cross-validation fold calls this with its own rows, so it gets its own.
        x, ctx = self._prepare(X, time_arr, event_arr, cengroup)
        p = x.shape[1]

        members = ctx.members
        x_kept, scale, keep, design_err = _standardize(x, self.standardize, ctx)
        scale_keep = scale[keep]
        # Fortran order makes the per-coordinate column slices in the
        # coordinate-descent sweep contiguous (cache-friendly).
        x_kept = np.asfortranarray(x_kept)
        units = _line_units(x_kept[members])

        if explicit is not None:
            lambdas = explicit
        else:
            if self.n_lambda < 2:
                raise ValueError("n_lambda must be at least 2")
            lambdas = _lambda_grid(
                x_kept, ctx, penalty, self.n_lambda, self.lambda_min_ratio, units
            )
            if not np.all(np.isfinite(lambdas)):
                raise ValueError(
                    f"lambda_min_ratio={self.lambda_min_ratio!r} times lambda_max underflows "
                    "to 0; use a larger lambda_min_ratio"
                )

        # A positive ridge has a unique minimum, even on dependent columns.
        # At zero penalty the usual identifiability and separation checks apply.
        count = int(np.count_nonzero(lambdas)) if penalty.alpha == 0 else 0
        fits = {}
        if count:
            solver = jr.Ridge(
                x,
                ctx,
                self.standardize,
                scale,
                self.tol,
                self.max_iter,
                _far_powers(x[members]),
                compute_se=compute_se,
            )
            coef_path_std = np.zeros((int(keep.sum()), len(lambdas)))
            n_iter_path = np.zeros(len(lambdas), int)
            status = np.full(len(lambdas), "unverified", object)
            null_dev = -2 * _psh_working(np.zeros(len(x)), ctx)[2]
            deviance_path = np.full(len(lambdas), null_dev)
            initial = None
            for j in range(count):
                try:
                    f = solver.solve(lambdas[j], initial, 112 if j in refine else None)
                except jr.IterationLimitError:
                    status[j] = "max_iter"
                except (ArithmeticError, np.linalg.LinAlgError):
                    status[j] = "unverified"
                else:
                    fits[j] = f
                    initial = f.coef
                    status[j] = "converged"
                n_iter_path[j] = solver.steps
                if j not in fits:
                    # Keep the last finite iterate for diagnosis only.
                    coef_path_std[:, j] = solver.last[keep] * scale_keep
                    last = _psh_working(x_kept @ coef_path_std[:, j], ctx)
                    deviance_path[j] = np.nan if last is None else -2 * last[2]
            if bic:
                options = jr.contenders({j: f.bic for j, f in fits.items()})
                if len(options) > 1 or any(fits[j].ambiguous for j in options):
                    for j in options:
                        try:
                            fits[j] = solver.solve(lambdas[j], fits[j].coef, 112)
                        except (ArithmeticError, np.linalg.LinAlgError):
                            # Keep the wider interval if refinement fails.
                            continue
            for j, f in fits.items():
                coef_path_std[:, j] = f.coef[keep] * scale_keep
                deviance_path[j] = float(f.dev)
            if count < len(lambdas):
                tail = slice(count, None)
                start = None if not fits else coef_path_std[:, max(fits)]
                (
                    coef_path_std[:, tail],
                    n_iter_path[tail],
                    deviance_path[tail],
                    _,
                    status[tail],
                ) = _fit_path(
                    x_kept,
                    ctx,
                    lambdas[tail],
                    penalty,
                    self.max_iter,
                    self.tol,
                    units,
                    x[:, keep],
                    scale_keep,
                    start,
                )
        else:
            coef_path_std, n_iter_path, deviance_path, null_dev, status = _fit_path(
                x_kept,
                ctx,
                lambdas,
                penalty,
                self.max_iter,
                self.tol,
                units,
                x[:, keep],
                scale_keep,
            )
        # A fit whose linear predictors are too large for float64 to resolve
        # the risk sets has not converged to an estimate, and more iterations
        # would not help (:func:`~comprisk._risk_sets._unresolved`). The check
        # runs here, for every lambda before any is selected, so fit only
        # reports it (converged_ is converged_path_ at the selection), and in
        # the solver's design, which is centred at the column means (medians
        # for far columns), so an exact shift of a column does not change it.
        for j in np.flatnonzero(
            np.isin(status, ("converged", "max_iter", "stalled", "unverified"))
        ):
            ll = -0.5 * float(deviance_path[j])
            if _unresolved(x_kept, coef_path_std[:, j], ctx, ll, ties=x[:, keep], err=design_err):
                status[j] = "unresolved"
        # The solver stops on the relative change of its coefficients in its
        # centred design. Each converged lambda is also checked against the
        # first-order condition in the original risk sets, where the design's
        # rounding of the covariates does not enter (_descends_in_original).
        if keep.any():
            x_check = x[:, keep]
            for j in np.flatnonzero(status == "converged"):
                b = coef_path_std[:, j]
                if j in fits:
                    continue
                if _descends_in_original(
                    x_check,
                    scale_keep,
                    b,
                    x_kept @ b,
                    ctx,
                    penalty,
                    float(lambdas[j]),
                    self.tol,
                    units,
                ):
                    status[j] = "not stationary"
        # Unstandardize. A standardized coefficient can be beyond float64 in
        # the unit of X (a column spanning 2**-1023): such a lambda has no
        # estimate to report or predict with, and is not selected.
        coef_path = np.zeros((p, lambdas.shape[0]))
        with np.errstate(over="ignore"):
            coef_path[keep] = coef_path_std / scale_keep[:, None]
        for j, f in fits.items():
            coef_path[:, j] = f.coef
        beyond = ~np.all(np.isfinite(coef_path), axis=0) & (status != "separated")
        status[beyond] = "out of range"
        return dict(
            x=x,
            ridge=fits,
            x_kept=x_kept,
            keep=keep,
            scale_keep=scale_keep,
            ctx=ctx,
            penalty=penalty,
            lambdas=lambdas,
            coef_path_std=coef_path_std,
            coef_path=coef_path,
            n_iter_path=n_iter_path,
            deviance_path=deviance_path,
            null_dev=null_dev,
            status=status,
            conv_flags=status == "converged",
            diverged=status == "separated",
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
            As in ``crr``, a stratum's censoring survival is 0 at times
            strictly later than the stratum's last observed time. Its
            subjects with a competing event then leave the later risk sets.

        Returns
        -------
        self
        """
        if self.cv is not None and not (isinstance(self.cv, (int, np.integer)) and self.cv >= 2):
            raise ValueError("cv must be None or an integer >= 2")
        time_arr, event_arr = resolve_time_event(time, event, y, self.cencode)
        if self.cv is not None and self.cv > len(time_arr):
            # More folds than subjects leaves folds empty, and an empty fold
            # scores 0 at every lambda, which would count as a valid fold.
            raise ValueError(f"cv={self.cv} exceeds the number of subjects ({len(time_arr)})")
        path = self._path(X, time_arr, event_arr, cengroup, bic=self.cv is None)
        x, x_kept, keep, scale_keep = path["x"], path["x_kept"], path["keep"], path["scale_keep"]
        ctx = path["ctx"]  # the full data's risk sets (internal event coding)
        penalty, lambdas = path["penalty"], path["lambdas"]
        coef_path_std, coef_path = path["coef_path_std"], path["coef_path"]
        n_iter_path, deviance_path = path["n_iter_path"], path["deviance_path"]
        null_dev, conv_flags = path["null_dev"], path["conv_flags"]
        diverged = path["diverged"]
        n, p = x.shape
        se_path = np.full((p, lambdas.shape[0]), np.nan)

        # No finite estimate (separation, or a coefficient beyond float64 in
        # the unit of X), so no standard error and nothing to select.
        no_estimate = diverged | (path["status"] == "out of range")
        joint = (penalty.alpha == 0) & (lambdas > 0)
        no_estimate |= joint & ~conv_flags
        se_path[keep], se_singular = _sandwich_se_path(
            n,
            coef_path_std,
            lambdas,
            scale_keep,
            penalty,
            x_kept,
            ctx,
            no_estimate | joint,
            x[:, keep],
        )
        for j, f in path["ridge"].items():
            if conv_flags[j]:
                se_path[:, j] = f.se
                se_singular[j] = not np.all(np.isfinite(f.se))
        se_path[:, no_estimate] = np.nan

        df = (np.abs(coef_path) > 0.0).sum(axis=0)
        bic_path = deviance_path + df * np.log(n)
        bic_path[no_estimate] = np.nan
        intervals = {}
        for j, f in path["ridge"].items():
            if conv_flags[j]:
                intervals[j] = f.bic
                if f.ambiguous:
                    bic_path[j] = np.nan

        # lambda selection; fitted attributes are set only once nothing can
        # raise, so a failed refit leaves an earlier fit as it was.
        lambda_min = lambda_1se = cvm = cvse = n_valid = None
        if self.cv is not None:
            cv, intervals = self._cross_validate(
                x, time_arr, event_arr, cengroup, lambdas, ctx, conv_flags
            )
            cvm, cvse, n_valid, n_no_events, n_unconverged, n_unresolved, n_no_estimate = cv
            # Nothing scored raises, as before, unless no full-data fit converged
            # and some only ran out of iterations: then fit warns to refit.
            if np.all(np.isnan(cvm)) and (conv_flags.any() or diverged.all()):
                causes = []
                if n_valid < self.cv:
                    causes.append(
                        f"{_count(self.cv - n_valid, 'fold')} "
                        f"{'has' if self.cv - n_valid == 1 else 'have'} no "
                        f"cause-{self.cause} events in their training part"
                    )
                if n_no_estimate:
                    causes.append(
                        f"at {_count(n_no_estimate, 'lambda')} a training fit has no finite "
                        "estimate (separation in that fold: with MCP/SCAD or at lambda=0 "
                        "the penalized objective keeps improving as a coefficient grows) or "
                        "no finite partial likelihood, or the CV deviance is beyond "
                        "float64's range"
                    )
                if n_unresolved:
                    causes.append(
                        f"at {_count(n_unresolved, 'lambda')} the joint check could not verify "
                        "the training fit, the covariates are too far apart for float64 "
                        "to resolve the risk sets, or the training fit stalled at its "
                        "rounding level or stopped where the original risk sets still "
                        "improve. For a precision problem, rescale or centre the covariates"
                    )
                if n_unconverged:
                    causes.append(
                        f"at {_count(n_unconverged, 'lambda')} a training fit did not converge "
                        f"(max_iter={self.max_iter})"
                    )
                raise ValueError(
                    f"cross-validation could not score any lambda on all of its {n_valid} "
                    f"valid folds: {'; '.join(causes) or 'no fold could be scored'}. A "
                    "fold that cannot score a lambda is not dropped, so that the folds do "
                    "not depend on the grid. Use cv=None to select lambda by BIC."
                )
            if n_valid < self.cv:
                why = [f"{n_no_events} with no cause-{self.cause} events in the other folds"]
                if n_valid == 1:
                    rest = (
                        " The CV deviance comes from the one remaining fold, so it has no "
                        "standard error and lambda_1se_ is not set. cv=None selects lambda "
                        "by BIC."
                    )
                elif n_valid == 2:
                    rest = (
                        " The CV deviance sums the remaining 2 folds, so its standard error "
                        "(and lambda_1se_) rests on two values and can be far too small."
                    )
                elif n_valid:
                    rest = f" The CV deviance sums the remaining {n_valid} folds."
                else:
                    rest = " No fold could be scored."
                warnings.warn(
                    f"{self.cv - n_valid} of {self.cv} cross-validation folds could not be "
                    f"scored ({' and '.join(why)}) and were skipped.{rest}",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            if n_unconverged:
                warnings.warn(
                    f"at {n_unconverged} of {lambdas.size} lambdas the training fit of a valid "
                    f"fold did not converge (max_iter={self.max_iter} reached or the fit "
                    "stopped early), so they have no CV deviance and were not selected. "
                    "Increase max_iter to score them.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            if n_unresolved:
                warnings.warn(
                    f"at {n_unresolved} of {lambdas.size} lambdas the linear predictors of a "
                    "valid fold, in its training fit or scored on all the data, were too "
                    "large for float64 to resolve the differences between the subjects that "
                    "dominate some risk sets, or its training fit stalled, failed the joint "
                    "check or stopped where the original risk sets still improve. These "
                    "lambdas have no CV deviance and were not selected.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            if n_no_estimate:
                warnings.warn(
                    f"at {n_no_estimate} of {lambdas.size} lambdas the training fit of a valid "
                    "fold has no finite estimate or partial likelihood (as under separation "
                    "with MCP/SCAD, or at lambda=0), or the CV deviance is beyond float64's "
                    "range, so they have no CV deviance and were not selected.",
                    ConvergenceWarning,
                    stacklevel=2,
                )

        criterion = bic_path if self.cv is None else cvm
        i_min, candidates, resolved = _select(lambdas, criterion, conv_flags, intervals)
        if self.cv is not None:
            if i_min is None and conv_flags.any():
                raise ValueError(
                    "cross-validation scored only lambdas at which the full-data fit did not "
                    "converge or has no finite minimizer (separation). Use cv=None to select "
                    "lambda by BIC, or increase max_iter."
                )
            if resolved:
                lambda_min = float(lambdas[i_min])
                if n_valid > 1 and intervals and cvse[i_min] == 0:
                    lambda_1se = lambda_min
                elif n_valid > 1:
                    within = conv_flags & np.isfinite(cvm) & (cvm <= cvm[i_min] + cvse[i_min])
                    lambda_1se = float(lambdas[within].max())
        # Nothing converged to select: report the largest lambda.
        sel = int(np.argmax(lambdas)) if i_min is None else i_min
        converged = bool(conv_flags[sel])
        lam = float(lambdas[sel])
        if candidates and not resolved:
            warnings.warn(
                f"Ridge selection is uncertain. Using lambda={lam} for prediction. "
                "See lambda_candidates_ for all remaining values.",
                ConvergenceWarning,
                stacklevel=2,
            )
        unconverged = ~conv_flags & ~diverged
        why_unconverged = _why_unconverged(path["status"], self.max_iter)
        coef = coef_path[:, sel].copy()

        # Columns far from zero are centred for the baseline and predictions,
        # as in FineGrayRegression, so they keep the precision of X - centre.
        centre = ctx.centre
        if _no_estimate(coef):
            bt, bdl, log_cum, parts = _undefined_baseline(ctx)
        else:
            bt, bdl, log_cum, parts = _baseline_subdist_hazard(
                coef, _fit_design(x, centre, ctx.members), ctx
            )
        state = _PFGState(
            baseline_times=bt,
            baseline_cum_hazard=_cumsum_ignoring_overflow(bdl),
            baseline_log_cum_hazard=log_cum,
            prediction="log",
            x_centre=centre if centre.any() else None,
            **_log_cum_parts_fields(parts),
        )

        # Warn before any fitted attribute is set: a warning turned into an
        # error leaves an earlier fit as it was.
        name = type(self).__name__
        if i_min is None and unconverged.any() and lambdas.size > 1:
            n_div = int(diverged.sum())
            also = (
                f", and at {n_div} the penalized objective has no finite minimizer (separation)"
                if n_div
                else ""
            )
            warnings.warn(
                f"{name} converged at no lambda on the path, so none could be selected "
                f"(lambda_ is the largest and coef_ its last iterate): "
                f"{int(unconverged.sum())} of {lambdas.size} lambdas did not converge "
                f"({why_unconverged}){also}. converged_ is False.",
                ConvergenceWarning,
                stacklevel=2,
            )
        elif diverged[sel]:
            where = (
                "at every lambda on the path, so none could be selected (lambda_ is the largest)"
                if diverged.all()
                else f"at lambda={lam:g}"
            )
            warnings.warn(
                f"{name} found no finite minimizer of the penalized objective {where}: a "
                "coefficient, or the fitted combination of coefficients, keeps improving "
                "the partial likelihood as it grows on the flat part of the penalty, or "
                "with no penalty at lambda=0 (separation in the data). coef_ is where the "
                "search stopped, and the standard errors are NaN. converged_ is False.",
                ConvergenceWarning,
                stacklevel=2,
            )
        else:
            if path["status"][sel] == "stalled":
                warnings.warn(
                    f"{name}: at lambda={lam:g} the penalized objective did not decrease "
                    f"beyond rounding for {_STALL_AFTER} sweeps (covariates far from zero "
                    "leave the working quantities with few digits), so the fit stopped; "
                    "more iterations will not help. Rescale or centre the covariates. "
                    "converged_ is False.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            elif path["status"][sel] == "unresolved":
                warnings.warn(
                    f"{name}: at lambda={lam:g} the linear predictors are too large for "
                    "float64 to resolve the differences between the subjects that dominate "
                    "some risk sets, so the estimates may be inaccurate; more iterations "
                    "will not help. Rescale or centre the covariates. converged_ is False.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            elif path["status"][sel] == "out of range":
                warnings.warn(
                    f"{name}: at lambda={lam:g} a coefficient in the unit of X is beyond "
                    "float64's range, so "
                    + _no_estimate_text(self, "the covariates", "se_, predict and score"),
                    ConvergenceWarning,
                    stacklevel=2,
                )
            elif path["status"][sel] == "unverified":
                warnings.warn(
                    f"{name}: at lambda={lam:g} the solver stopped, but the "
                    "joint check could not verify the fit, so it "
                    "may not be at the minimum; more iterations will not help. Either the "
                    "curvature is not positive definite (as with nearly collinear covariates "
                    "and no ridge part: drop or combine them, or add a ridge part, "
                    "l1_ratio < 1; or with MCP/SCAD on a concave piece), or an MCP/SCAD "
                    "coefficient is at a kink of its penalty, the score lacks sufficient "
                    "precision, or no halving of the joint Newton step gives the decrease "
                    "it predicts. converged_ is False.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            elif path["status"][sel] == "not stationary":
                warnings.warn(
                    f"{name}: at lambda={lam:g} the fit stopped where, in the original risk "
                    "sets, the penalized objective still decreases along a covariate (as "
                    "when the solver's centred design rounds distinct values together, or a "
                    "few far values dominate the curvature), so the estimates may be "
                    "inaccurate; more iterations will not help. Rescale or centre the "
                    "covariates. converged_ is False.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            elif not converged:
                warnings.warn(
                    f"{name} did not converge in {self.max_iter} iterations; increase "
                    "max_iter. converged_ is False.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            if converged and unconverged.any():
                warnings.warn(
                    f"at {int(unconverged.sum())} of {unconverged.size} lambdas the fit did "
                    f"not converge ({why_unconverged}). They have converged_path_ False and "
                    "were not selected.",
                    ConvergenceWarning,
                    stacklevel=2,
                )
            if se_singular[sel]:  # False wherever no_estimate (_sandwich_se_path)
                warnings.warn(
                    f"{name}: at lambda={lam:g} the information of the nonzero "
                    "coefficients (plus the penalty's curvature) is singular to within "
                    f"{_SE_SINGULAR:.1e} on a unit diagonal, as with nearly collinear "
                    "covariates and no ridge part, or the sandwich could not be resolved "
                    "numerically. The standard errors are NaN.",
                    UserWarning,
                    stacklevel=2,
                )
            if diverged.any():
                warnings.warn(
                    f"at {int(diverged.sum())} of {diverged.size} lambdas the penalized "
                    "objective has no finite minimizer (a coefficient, or the fitted "
                    "combination of coefficients, keeps improving the partial likelihood as "
                    "it grows on the flat part of the penalty, or with no penalty at lambda=0: "
                    "separation in the data). They "
                    "have converged_path_ False and NaN standard errors, and were not "
                    "selected.",
                    ConvergenceWarning,
                    stacklevel=2,
                )

        self.coef_path_ = coef_path
        self.se_path_ = se_path
        self.lambdas_ = lambdas
        self.deviance_path_ = deviance_path
        self.null_deviance_ = null_dev
        self.bic_path_ = bic_path
        self.n_iter_path_ = n_iter_path
        self.converged_path_ = conv_flags
        self.n_features_in_ = p
        self.lambda_min_ = lambda_min
        self.lambda_1se_ = lambda_1se
        self.cv_deviance_ = cvm
        self.cv_deviance_se_ = cvse
        self.cv_n_valid_folds_ = n_valid
        self.selection_resolved_ = resolved
        self.lambda_candidates_ = lambdas[candidates].copy()
        self.lambda_index_ = sel
        self.coef_ = coef
        self.se_ = se_path[:, sel].copy()
        self.lambda_ = lam
        self.n_iter_ = int(n_iter_path[sel])
        self.converged_ = converged
        self.log_likelihood_ = float(-0.5 * deviance_path[sel])
        self._state = state
        record_feature_names(self, X)
        return self

    # -- cross-validation ---------------------------------------------------

    def _cross_validate(self, x, time_arr, event_arr, cengroup, lambdas, ctx_full, conv_flags):
        """K-fold cross-validated weighted partial-likelihood deviance.

        The cross-validated partial likelihood of Verweij & van Houwelingen
        (1993): fold ``k`` scores the coefficients ``b_{-k}`` fitted
        without it by ``l(b_{-k}) - l_{-k}(b_{-k})``, the weighted log partial
        likelihood of all the data minus that of the data without fold ``k``.
        A subject's term in the partial likelihood depends on everyone in its
        risk set, so a fold cannot be scored on its own; the difference is
        what adding the fold back contributes, through its events and through
        its subjects' places in every other risk set. Each term uses censoring
        weights estimated from the data it is computed on, as the fit does.
        The deviance is ``-2`` times this, summed over folds. Folds run in
        parallel (``n_jobs``); the result is independent of how the folds are
        scheduled. Returns the summary and a mapping from eligible ridge
        indices to intervals for the summed deviance. The summary gives ``(deviance, deviance_se)`` per ``lambda``, the
        number of valid folds, how many were skipped for want of
        cause-of-interest events in their training part (the only reason a
        fold is skipped), at how many lambdas a valid fold's training fit did
        not converge, at how many others its linear predictors could not be
        resolved (in the training fit or on all the data), and at how many
        others a valid fold could not score the lambda. A training fit that
        did not converge is not scored, like one without a finite estimate.

        ``x`` is the design as floats and ``ctx_full`` the risk sets of all
        the data (:meth:`_prepare`), which score ``l(b_{-k})``. Each training
        fit builds the context of its own rows: its censoring weights and
        risk-set members are estimated from the training data alone (a
        subject with a positive weight in all the data can have none there).
        """
        time_arr = np.asarray(time_arr, dtype=np.float64)
        event_arr = np.asarray(event_arr, dtype=np.int64)
        n = x.shape[0]
        k = int(self.cv)
        rng = np.random.default_rng(self.cv_random_state)
        fold_of = np.tile(np.arange(k), n // k + 1)[:n]
        rng.shuffle(fold_of)

        n_lambda = lambdas.shape[0]
        cengroup_arr = None if cengroup is None else np.asarray(cengroup)
        template = clone(self).set_params(lambdas=lambdas, cv=None)
        cause_rows = ctx_full.is_cause
        # A model can be fitted only with cause-of-interest events in the
        # training part. The fold itself needs none: its subjects still enter
        # the full-data risk sets, so the difference is defined.
        fittable = [bool(np.any(cause_rows[fold_of != fi])) for fi in range(k)]
        n_no_events = k - sum(fittable)
        # The scores are differences of log partial likelihoods, which do not
        # depend on a shift of X. Each is computed, and checked for
        # resolution, in its solver's design (centred at the column means, or
        # medians for far columns): all the data here, the training fit's own
        # design in a fold. Neither changes with an exact shift of a column.
        # Columns near 2**1023 in a unit smaller by a power of two (their
        # coefficients larger by the same power), so differences stay finite.
        # The unit is set by the subjects that enter a risk set: a far value
        # censored before every event changes no score, but in its unit a
        # fold's coefficient can overflow.
        members = ctx_full.members
        score_power = _far_powers(x if np.all(members) else x[members])
        x_unit = np.ldexp(x, -score_power)
        x_score, _, _, score_err = _centred(x_unit, ctx_full)

        joint = self.penalty == "ridge" and np.any(lambdas > 0)
        full = (
            jr.Ridge(
                x,
                ctx_full,
                self.standardize,
                np.ones(x.shape[1]),
                self.tol,
                self.max_iter,
                score_power,
            )
            if joint
            else None
        )

        def _fold(fi, refine=()):
            """Fold deviance per lambda, which lambdas a training fit left
            unscored for not converging, and which were unscored because the
            linear predictors were too large for float64 to resolve the risk
            sets, in the training fit or in the full-data score (NaN deviance
            in every case)."""
            train = fold_of != fi
            unconverged = np.zeros(n_lambda, dtype=bool)
            unresolved = np.zeros(n_lambda, dtype=bool)
            bounds = {}
            if not fittable[fi]:
                return np.full(n_lambda, np.nan), unconverged, unresolved, bounds
            cg_train = None if cengroup_arr is None else cengroup_arr[train]
            # The training path builds the training data's own context
            # (censoring weights, members, centre) from its rows.
            indices = [i for i in refine if lambdas[i] > 0] if refine else range(n_lambda)
            if not indices:
                return np.full(n_lambda, np.nan), unconverged, unresolved, bounds
            model = clone(template).set_params(lambdas=lambdas[indices]) if refine else template
            tr = model._path(
                x[train],
                time_arr[train],
                event_arr[train],
                cg_train,
                refine=range(len(indices)) if refine else (),
                compute_se=False,
            )
            ctx_train = tr["ctx"]
            dev = np.full(n_lambda, np.nan)
            for li, original in enumerate(indices):
                if tr["diverged"][li]:
                    continue  # no finite training estimate to score
                if tr["status"][li] in (
                    "unresolved",
                    "stalled",
                    "not stationary",
                    "out of range",
                    "unverified",
                ):
                    unresolved[original] = True  # more iterations would not help
                    continue
                if not tr["conv_flags"][li]:
                    unconverged[original] = True  # not an estimate either: max_iter reached
                    continue
                # From the standardized coefficient, not the original one,
                # which at such a scale can be subnormal.
                beta = np.zeros(x.shape[1])
                keep = tr["keep"]
                # Divided by the mantissa of the scale, then multiplied by
                # the power of two: no intermediate under- or overflows, and
                # a zero coefficient stays 0.
                mantissa, exponent = np.frexp(tr["scale_keep"])
                beta[keep] = np.ldexp(
                    tr["coef_path_std"][:, li] / mantissa, score_power[keep] - exponent
                )
                res_full = _psh_working(x_score @ beta, ctx_full)
                if res_full is None:
                    continue
                # The training coefficients are scored on all the data, whose
                # risk sets hold subjects the training fit did not see: their
                # differences can be beyond float64 there although the
                # training fit resolved its own (the same check as the fit).
                if _unresolved(
                    x_score, beta, ctx_full, float(res_full[2]), ties=x_unit, err=score_err
                ):
                    unresolved[original] = True
                    continue
                if li in tr["ridge"]:
                    lo, hi = jr.cv_interval(
                        full, tr["ridge"][li], -2.0 * res_full[2], beta, refine=bool(refine)
                    )
                    bounds[original] = (lo, hi)
                    with localcontext(Context(prec=180)):
                        dev[original] = float((lo + hi) / 2)
                else:
                    res_train = _psh_working(tr["x_kept"] @ tr["coef_path_std"][:, li], ctx_train)
                    if res_train is not None:
                        dev[original] = -2.0 * (res_full[2] - res_train[2])
            return dev, unconverged, unresolved, bounds

        n_jobs = 1 if self.n_jobs is None else self.n_jobs
        folds = Parallel(n_jobs=n_jobs)(delayed(_fold)(fi) for fi in range(k))

        def totals(results):
            scores = {}
            for i in np.flatnonzero(conv_flags):
                if not all(np.isfinite(f[0][i]) for j, f in enumerate(results) if fittable[j]):
                    continue
                with localcontext(Context(prec=180)):
                    cells = [
                        f[3].get(i, (jr.dec(f[0][i]),) * 2)
                        for j, f in enumerate(results)
                        if fittable[j]
                    ]
                    scores[i] = tuple(sum(side, jr.ZERO) for side in zip(*cells, strict=True))
            return scores

        scores = {}
        if joint and any(fittable):
            scores = totals(folds)
            options = jr.contenders(scores)
            if len(set(lambdas[options])) > 1:
                improved = Parallel(n_jobs=n_jobs)(delayed(_fold)(fi, options) for fi in range(k))
                updated = totals(improved)
                for i in options:
                    if i in updated and lambdas[i] > 0:
                        scores[i] = updated[i]
                        for old, new in zip(folds, improved, strict=True):
                            old[0][i] = new[0][i]
        dev_per_fold = np.vstack([f[0] for f in folds])
        unconv_per_fold = np.vstack([f[1] for f in folds])
        unres_per_fold = np.vstack([f[2] for f in folds])

        # A fold is valid when a model can be fitted on its training part
        # (cause-of-interest events there), and only then: whether it scores a
        # given lambda never decides it, or the candidate grid would decide
        # which subjects the lambdas are ranked on. Every lambda is summed over
        # the same valid folds; a lambda that one of them cannot score (its
        # training fit did not converge, has no finite estimate, or its
        # linear predictors cannot be resolved there or on all the data) has
        # no CV deviance (NaN), not a smaller sum.
        valid = np.asarray(fittable)
        n_valid = int(valid.sum())
        if n_valid == 0:
            nan = np.full(n_lambda, np.nan)
            return (nan, nan, 0, n_no_events, 0, 0, 0), {}
        # lambdas without a CV deviance because a valid fold's fit did not
        # converge, because the linear predictors could not be resolved (in
        # its training fit or in its full-data score), or (the others)
        # because it had no finite estimate or partial likelihood
        unconv = unconv_per_fold[valid].any(axis=0)
        unres = unres_per_fold[valid].any(axis=0) & ~unconv
        n_unconverged = int(unconv.sum())
        n_unresolved = int(unres.sum())
        # A fold deviance beyond float64 is no score either. The sum and the
        # standard error are taken in a unit scaled by a power of two, which
        # changes no digit of ordinary deviances; a sum still beyond float64
        # is no score.
        dev = dev_per_fold[valid]
        dev = np.where(np.isfinite(dev), dev, np.nan)
        top = np.max(np.where(np.isnan(dev), 0.0, np.abs(dev)), axis=0)
        power = np.frexp(top)[1]
        unit = np.ldexp(dev, -power)
        with np.errstate(over="ignore"):
            cvm = np.ldexp(unit.sum(axis=0), power)  # NaN where a valid fold could not score
            cvm = np.where(np.isfinite(cvm), cvm, np.nan)
            if n_valid > 1:
                cvse = np.ldexp(np.sqrt(n_valid) * unit.std(axis=0, ddof=1), power)
            else:
                cvse = np.full(n_lambda, np.nan)
        n_no_estimate = int((np.isnan(cvm) & ~unconv & ~unres).sum())
        for i in list(scores):
            if not np.isfinite(cvm[i]):
                del scores[i]
        return (cvm, cvse, n_valid, n_no_events, n_unconverged, n_unresolved, n_no_estimate), scores

    # -- predict ------------------------------------------------------------

    def predict(self, X) -> np.ndarray:
        """Linear predictor ``X @ coef_`` at the selected ``lambda``, a relative risk score.

        Not an absolute risk: use :meth:`predict_cumulative_incidence` for the
        cause-specific cumulative incidence.

        The score is ``X @ coef_`` as given, not centred: for a column far
        from zero relative to its spread (say values near 1e14), it keeps
        only about ``eps * |x| * |coef|`` of absolute resolution, so nearby
        rows can come out tied. :meth:`score` ranks rows by their exact
        linear predictors, and :meth:`predict_cumulative_incidence` works
        relative to the training centre; neither is affected.
        """
        check_is_fitted(self, "coef_")
        X = validate_predict_X(self, X)
        return _linear_risk_score(X, self.coef_)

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
        check_is_fitted(self, "coef_")
        X = validate_predict_X(self, X)
        state = self._state
        centre = state.x_centre
        if state.prediction == "0.11.0":
            return _predict_cif_v0_11_0(
                X @ self.coef_, times, state.baseline_times, state.baseline_cum_hazard
            )
        eta = _relative_linear(X, [] if centre is None else [centre], self.coef_)
        return _predict_cif(
            eta,
            times,
            state.baseline_times,
            state.baseline_cum_hazard,
            state.baseline_log_cum_hazard,
            _log_cum_parts(state),
            X,
            self.coef_,
            centre,
        )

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
