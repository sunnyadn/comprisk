"""Tests for ``comprisk.PenalizedFineGrayRegression``.

Correctness is pinned three ways:

* the ``lambda -> 0`` limit must reproduce the unpenalized
  ``FineGrayRegression`` (an independently implemented Newton-Raphson fit);
* coefficients and sandwich SEs along the path must match R ``crrp`` (Fu
  et al. 2017) to 1e-3 on the ``pbc`` / ``follic`` fixtures (regenerate via
  ``Rscript tests/cross_check_crrp.R``);
* the first-order (KKT) optimality conditions must hold at the fitted
  coefficients.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError

from comprisk import FineGrayRegression, PenalizedFineGrayRegression, Surv
from comprisk.fine_gray import _build_event_time_grid, _km_censoring_left_limit
from comprisk.penalized_fine_gray import (
    _penalty_value,
    _prox_lasso,
    _prox_mcp,
    _prox_scad,
    _psh_working,
    _soft_threshold,
)
from tests._fg_data import (
    far_apart_data,
    fg_and_ridge,
    ipcw,
    oracle_loglik,
    risk_sets,
    separation_data,
    two_group_data,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _toy_cr(n: int = 300, p: int = 8, seed: int = 0, signal=(0.9, -0.7, 0.4)):
    """Competing-risks data with sparse Fine-Gray signal in the first columns."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    eta = np.zeros(n)
    for j, b in enumerate(signal):
        eta += b * x[:, j]
    t1 = rng.exponential(np.exp(-eta))  # cause 1 (depends on covariates)
    t2 = rng.exponential(2.0, n)  # competing cause 2
    cens = rng.exponential(3.0, n)
    # The first of the three times decides the event; the offset comes after.
    # (Comparing time - 0.01 with t1 in floating point labelled 21 of the
    # 300 seed-0 events as censored.)
    raw = np.stack([t1, t2, cens])
    event = np.array([1, 2, 0], dtype=np.int64)[np.argmin(raw, axis=0)]
    time = raw.min(axis=0) + 0.01
    return x, time, event


# ---------------------------------------------------------------------------
# Proximal / threshold operators
# ---------------------------------------------------------------------------


def test_soft_threshold():
    assert _soft_threshold(5.0, 2.0) == 3.0
    assert _soft_threshold(-5.0, 2.0) == -3.0
    assert _soft_threshold(1.5, 2.0) == 0.0
    assert _soft_threshold(-1.5, 2.0) == 0.0


def test_prox_lasso_basic():
    # Below the L1 threshold -> exactly zero.
    assert _prox_lasso(0.5, 1.0, 0.0, 2.0) == 0.0
    # Above: soft-thresholded then divided by (v + l2).
    assert _prox_lasso(3.0, 1.0, 0.0, 2.0) == pytest.approx((3.0 - 1.0) / 2.0)
    # Pure ridge (l1 = 0): linear shrinkage, never zero for nonzero z.
    assert _prox_lasso(3.0, 0.0, 1.0, 2.0) == pytest.approx(3.0 / 3.0)


def test_prox_mcp_unbiased_for_large_signal():
    # |z| > gamma*l1 -> no shrinkage from the L1 part (the MCP point).
    gamma, l1, v = 3.0, 1.0, 2.0
    assert _prox_mcp(10.0, l1, 0.0, gamma, v) == pytest.approx(10.0 / v)
    assert _prox_mcp(0.5, l1, 0.0, gamma, v) == 0.0


def test_prox_scad_three_regimes():
    gamma, l1, v = 3.7, 1.0, 2.0
    assert _prox_scad(0.5, l1, 0.0, gamma, v) == 0.0  # regime 1: zero
    # regime 3 (|z| > gamma*l1): unbiased
    assert _prox_scad(20.0, l1, 0.0, gamma, v) == pytest.approx(20.0 / v)


_PROX = {"mcp": (_prox_mcp, 2.7), "scad": (_prox_scad, 3.7)}


def _curvature_bound(kind: str, gamma: float) -> float:
    # Breheny & Huang (2011): Eq. (3.6) needs gamma > 1/v (MCP), Eq. (3.7) gamma > 1 + 1/v (SCAD).
    return 1.0 / gamma if kind == "mcp" else 1.0 / (gamma - 1.0)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
@pytest.mark.parametrize("v_scale", [1.5, 4.0])
def test_prox_minimizes_scalar_objective_above_the_curvature_bound(kind, v_scale):
    """Above the curvature bound, where the solver uses it, the closed-form prox
    is the global minimizer of (v/2) b^2 - z b + p(|b|), checked on a fine grid."""
    prox, gamma = _PROX[kind]
    v = v_scale * _curvature_bound(kind, gamma)
    l1 = 0.3
    grid = np.linspace(-6.0, 6.0, 240_001)
    pen = np.array([_penalty_value(abs(b), l1, gamma, kind) for b in grid])
    for z in np.linspace(-0.9, 0.9, 37):
        q_grid = 0.5 * v * grid**2 - z * grid + pen
        b = prox(z, l1, 0.0, gamma, v)
        q_b = 0.5 * v * b * b - z * b + _penalty_value(abs(b), l1, gamma, kind)
        assert q_b <= q_grid.min() + 1e-9, (z, b, grid[q_grid.argmin()])


def _low_curvature_cohort():
    # 40 subjects; target events at t = 1..3, then 18 competing events and 19
    # censored. The first update has curvature 0.073, below both bounds (0.37).
    x = np.tile([1.0, 1.0, -1.0, -1.0], 10)
    time = np.arange(1.0, 41.0)
    event = np.repeat([1, 2, 0], [3, 18, 19])
    return x, time, event


def _low_curvature_objective(x, beta, lam, kind, gamma):
    # Risk sets are suffixes: no one is censored or has a competing event
    # before the last target event, so every censoring weight is 1.
    eta = x * beta
    loss = sum(np.logaddexp.reduce(eta[i:]) - eta[i] for i in range(3)) / len(x)
    return loss + _penalty_value(abs(beta), lam, gamma, kind)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
@pytest.mark.parametrize("lam, expected", [(0.03, 0.3728367), (0.30, 0.0)])
def test_low_curvature_mcp_scad_reach_the_lower_objective(kind, lam, expected):
    """pyOpenSci #340, round 3: at lambda = 0.03 0.11.0 stopped at zero although
    0.373 has a lower penalized objective. At 0.30 zero is still selected."""
    x, time, event = _low_curvature_cohort()
    gamma = _PROX[kind][1]
    m = PenalizedFineGrayRegression(penalty=kind, lambdas=[lam], tol=1e-9).fit(
        x[:, None], time=time, event=event
    )
    assert m.converged_
    np.testing.assert_allclose(m.coef_[0], expected, atol=1e-7)
    f_fit = _low_curvature_objective(x, m.coef_[0], lam, kind, gamma)
    f_zero = _low_curvature_objective(x, 0.0, lam, kind, gamma)
    f_other = _low_curvature_objective(x, 0.3728367 if expected == 0.0 else 0.0, lam, kind, gamma)
    assert f_fit <= min(f_zero, f_other) + 1e-12


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_low_curvature_update_never_raises_the_objective(kind):
    """On pbc at the KKT bound of lambda (the 0.11.0 lambda_max) the curvature is
    below the MCP/SCAD bound for some coordinates. For SCAD, minimizing the
    quadratic surrogate alone jumps far from zero there and does not converge in
    1000 sweeps. Minimizing the penalized objective itself along the coordinate
    converges, no higher than at zero, for both penalties."""
    cols = ["age", "edema", "bili", "albumin", "protime", "stage"]
    data = pd.read_csv(FIXTURES_DIR / "cmprsk_pbc_data.csv")
    x = data[cols].to_numpy(dtype=float)
    x = (x - x.mean(0)) / x.std(0)
    time = data["time"].to_numpy(dtype=float)
    event = data["event"].to_numpy(dtype=int)
    n = len(time)
    cg, et, g_e, g_s = ipcw(time, event)

    def objective(beta, lam):
        loglik = _psh_working(x @ beta, risk_sets(time, event, cg, et, g_e, g_s))[2]
        return -loglik / n + sum(_penalty_value(abs(b), lam, gamma, kind) for b in beta)

    st0 = _psh_working(np.zeros(n), risk_sets(time, event, cg, et, g_e, g_s))[0]
    lam_kkt = float(np.max(np.abs(x.T @ st0))) / n
    gamma = _PROX[kind][1]
    m = PenalizedFineGrayRegression(
        penalty=kind, lambdas=[lam_kkt], standardize=False, max_iter=1000, tol=1e-9
    ).fit(x, time=time, event=event)
    assert m.converged_
    assert objective(m.coef_, lam_kkt) <= objective(np.zeros(x.shape[1]), lam_kkt) + 1e-12


def _correlated_pair_cohort(seed):
    # A reproduction from our pre-release checks (round 3, second pass).
    rng = np.random.default_rng(seed)
    n = int(rng.integers(50, 100))
    z = rng.normal(size=(n, 2))
    rho = rng.uniform(0.65, 0.97)
    x = np.c_[z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho * rho) * z[:, 1]]
    eta = x @ rng.uniform(-1.6, 1.6, 2)
    clocks = np.array(
        [
            rng.exponential(9 * np.exp(-eta)),
            rng.exponential(14 * np.exp(0.2 * x[:, 0])),
            rng.exponential(10, size=n),
        ]
    )
    time = np.floor(clocks.min(axis=0)) + 1
    event = np.array([1, 2, 0])[clocks.argmin(axis=0)]
    return x, time, event


def _fitted_objectives(m, x, kind):
    """The penalized objective at each fitted lambda: the package's loss
    (deviance / 2n) plus the penalty of the standardized coefficients."""
    gamma = _PROX[kind][1]
    b = np.abs(m.coef_path_ * x.std(axis=0)[:, None])
    pen = [
        sum(_penalty_value(t, lam, gamma, kind) for t in col)
        for col, lam in zip(b.T, m.lambdas_, strict=True)
    ]
    return m.deviance_path_ / (2 * x.shape[0]) + np.array(pen)


@pytest.mark.parametrize(
    "kind, seed, objective_0_11_0",
    [("scad", 42018, 1.38837991222349), ("mcp", 42171, 1.1076573963477014)],
)
def test_correlated_pair_does_not_settle_above_0_11_0(kind, seed, objective_0_11_0):
    """Pre-release check, round 3: with two correlated covariates the search
    along the whole first coordinate, the second still at zero, took up their
    shared signal ([-0.834, 0] for SCAD on 53 subjects, objective 1.5073), and
    the fit converged there, above 0.11.0's [0, -1.260] (1.3884); MCP on 86
    subjects went from 1.1077 to 1.1960. Reversing the columns gave the lower
    point. The steps of a sweep are now local, so both orders reach 0.11.0's
    point."""
    x, time, event = _correlated_pair_cohort(seed)
    fits = []
    for cols in ([0, 1], [1, 0]):
        m = PenalizedFineGrayRegression(penalty=kind, lambdas=[0.24], tol=1e-8).fit(
            x[:, cols], time, event
        )
        assert m.converged_
        assert _fitted_objectives(m, x[:, cols], kind)[0] <= objective_0_11_0 + 1e-9
        fits.append(m.coef_[np.argsort(cols)])
    np.testing.assert_allclose(fits[0], fits[1], atol=1e-7)


def test_single_lambda_from_zero_does_not_settle_above_0_11_0():
    """41 subjects, three covariates correlated about 0.9, MCP at lambda = 0.24
    from zero. The local step along the first column, to the minimizer of the
    objective along it (-1.63 standardized), is longer than 0.11.0's
    closed-form step (-0.78) and leads to a coordinate-wise minimum at 1.0498,
    above 0.11.0's 0.9230: 0.11.0's descent, run beside the fit, decides."""
    rng = np.random.default_rng(910144)
    n, p = int(rng.integers(40, 151)), int(rng.integers(2, 7))
    rho = rng.uniform(0.5, 0.97)
    f = rng.normal(size=(n, 1))
    x = np.sqrt(rho) * f + np.sqrt(1 - rho) * rng.normal(size=(n, p))
    x = x * rng.uniform(0.5, 3, p)
    beta = rng.uniform(-1.6, 1.6, p) * (rng.uniform(size=p) < 0.7)
    eta = x @ beta / np.sqrt(p)
    clocks = np.array(
        [
            rng.exponential(9 * np.exp(-eta)),
            rng.exponential(14 * np.exp(0.2 * x[:, 0])),
            rng.exponential(10, size=n),
        ]
    )
    time = np.floor(clocks.min(axis=0)) + 1 if rng.uniform() < 0.5 else clocks.min(axis=0)
    event = np.array([1, 2, 0])[clocks.argmin(axis=0)]
    x = x[:, ::-1]
    m = PenalizedFineGrayRegression(penalty="mcp", lambdas=[0.24], tol=1e-8).fit(x, time, event)
    assert m.converged_
    assert _fitted_objectives(m, x, "mcp")[0] <= 0.922964717116181 + 1e-9


def test_mcp_path_does_not_stay_in_a_basin_above_0_11_0():
    """Pre-release check, round 3: on the bundled 17-column pbc (cause 2), MCP
    on 0.11.0's grid. The fit at the first lambda found a lower point than
    0.11.0's zero and the warm starts followed that basin, which is lower down
    to the 18th lambda and higher than the one 0.11.0's steps follow at the
    19th and 20th (1.8063880 and 1.7963578 against 1.8059500 and 1.7951506).
    0.11.0's path now runs beside the fit, and a fit above it is refitted
    from its point."""
    path = Path(__file__).parents[1] / "validation" / "data" / "pbc.parquet"
    if not path.exists():
        pytest.skip("validation data not available")
    pytest.importorskip("pyarrow")
    data = pd.read_parquet(path)
    x = data.drop(columns=["time", "event"]).to_numpy(dtype=float)
    grid = np.exp(np.linspace(np.log(0.30145043062685056), np.log(0.30145043062685056e-3), 100))
    m = PenalizedFineGrayRegression(penalty="mcp", cause=2, lambdas=grid[:20]).fit(
        x, data["time"].to_numpy(dtype=float), data["event"].to_numpy(dtype=int)
    )
    assert m.converged_path_.all()
    objective = _fitted_objectives(m, x, "mcp")
    assert objective[18] <= 1.8059499671417147 + 1e-9
    assert objective[19] <= 1.7951506386514413 + 1e-9


@pytest.mark.parametrize("kind, gamma", [("mcp", None), ("mcp", 8.0), ("scad", 8.0)])
def test_path_does_not_repeat_the_whole_coordinate_search(monkeypatch, kind, gamma):
    """Review: the whole-coordinate search kept taking moves within a piece of
    the penalty that only refined a coefficient (85x 0.11.0's time on 400 x 60;
    59, 34, 28 moves here). They are left to the local steps; counts, not times."""
    import comprisk.penalized_fine_gray as pfg

    rng = np.random.default_rng(0)
    n, p = 200, 30
    x = np.sqrt(0.65) * rng.normal(size=(n, p)) + np.sqrt(0.35) * rng.normal(size=(n, 1))
    clocks = np.stack(
        [
            rng.exponential(9, size=n),
            rng.exponential(8 * np.exp(-0.47 * x[:, 0] + 0.35 * x[:, 1])),
            rng.exponential(11 * np.exp(-0.5 * x[:, 2])),
        ]
    )
    calls = {"scans": 0, "moves": 0}
    escape = pfg._escape_step

    def counted(*args):
        move = escape(*args)
        calls["scans"] += 1
        calls["moves"] += move is not None
        return move

    monkeypatch.setattr(pfg, "_escape_step", counted)
    m = PenalizedFineGrayRegression(penalty=kind, gamma=gamma, n_lambda=10).fit(
        x, clocks.min(axis=0), clocks.argmin(axis=0)
    )
    assert m.converged_path_.all()
    # one search per converged solve (at most two per lambda) and one per move
    assert calls["moves"] <= 2 and calls["scans"] <= 2 * 10 + calls["moves"]


@pytest.mark.parametrize("kind", ["mcp", "scad"])
@pytest.mark.parametrize("lam, expected", [(0.03, np.log(38 / np.sqrt(2))), (0.30, 0.0)])
def test_low_curvature_far_minimizer_is_located_on_the_true_objective(kind, lam, expected):
    """Pre-release check of the round-3 fix (rare-coordinate.py): x = 1 for two of
    40 subjects, the first two subjects are target events. The surrogate's far
    candidate (about 13) overshoots the true minimizer log(38 / sqrt 2) = 3.291
    and loses to zero, so ranking surrogate candidates stopped at 0. Locating the
    candidate on the penalized objective itself finds 3.291."""
    n = 40
    x = np.zeros(n)
    x[[0, -1]] = 1.0
    time = np.arange(1.0, n + 1)
    event = np.array([1, 1] + [2] * (n - 2))
    gamma = _PROX[kind][1]

    def objective(b):
        # risk sets: {two with x = 1, 38 with x = 0}, then {one with x = 1, 38 with x = 0}
        loss = (np.logaddexp(np.log(2) + b, np.log(38)) - b + np.logaddexp(b, np.log(38))) / n
        return loss + _penalty_value(abs(b), lam, gamma, kind)

    m = PenalizedFineGrayRegression(penalty=kind, standardize=False, lambdas=[lam], tol=1e-9).fit(
        x[:, None], time, event
    )
    assert m.converged_
    np.testing.assert_allclose(m.coef_[0], expected, atol=1e-6)
    assert objective(m.coef_[0]) <= min(objective(0.0), objective(np.log(38 / np.sqrt(2)))) + 1e-12


@pytest.mark.parametrize("kind, lam", [("mcp", 0.202), ("scad", 0.147)])
def test_low_curvature_search_does_not_depend_on_surrogate_candidates(kind, lam):
    """Pre-release check (single-candidate.py): 200 subjects, one 0/1 covariate,
    54 target events at a shared time. The working curvature (0.269) is below the
    bound and the surrogate has zero as its only local minimizer, yet the true
    objective is lower at the unpenalized optimum log(53 / 3). The search runs
    whenever the curvature is below the bound."""
    from comprisk.penalized_fine_gray import _Penalty

    n = 200
    x = np.r_[np.ones(150), np.zeros(50)]
    event = np.full(n, 2)
    event[:53] = 1
    event[150] = 1
    time = np.where(event == 1, 1.0, 2.0)
    sd = x.std()
    gamma = _PROX[kind][1]
    q, y = x.mean(), 53 / 54
    z = 54 / n * (y - q) / sd  # surrogate at zero, standardized scale
    v = 54 / n * (1 - 1 / n)
    pen = _Penalty(kind, 1.0, gamma)
    # Below the bound; and |z| <= lambda with z / v inside the penalty's curved
    # range, so zero is the surrogate's only local minimizer.
    assert pen.low_curvature(0.0, v) and abs(z) <= lam and abs(z) / v <= gamma * lam
    b = np.log(53 / 3)
    gain = 54 / n * (y * np.log(y / q) + (1 - y) * np.log((1 - y) / (1 - q)))
    assert gain - pen.value(sd * b, lam, 0.0) > 0.003  # 0 is not the minimizer
    m = PenalizedFineGrayRegression(penalty=kind, lambdas=[lam], tol=1e-9).fit(
        x[:, None], time, event
    )
    assert m.converged_
    np.testing.assert_allclose(m.coef_[0], b, atol=1e-6)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
@pytest.mark.parametrize("unit", [1.0, 1e-3])
def test_flat_tail_search_does_not_depend_on_the_units_of_x(kind, unit):
    """Pre-release check: with the group coded 0/0.001 and standardize=False the
    minimizer is 2871.68 on the coefficient scale, and an absolute cap on the
    tail search (1000) stopped short of it while reporting convergence. The
    search is bounded in units of the linear predictor, so both codings give
    the group log-hazard difference log(53 / 3)."""
    n = 200
    x = np.r_[np.ones(150), np.zeros(50)] * unit
    event = np.full(n, 2)
    event[:53] = 1
    event[150] = 1
    time = np.where(event == 1, 1.0, 2.0)
    m = PenalizedFineGrayRegression(penalty=kind, lambdas=[0.05], standardize=False, tol=1e-9).fit(
        x[:, None], time, event
    )
    assert m.converged_
    np.testing.assert_allclose(m.coef_[0] * unit, np.log(53 / 3), rtol=1e-9)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_low_curvature_step_is_the_minimum_along_the_coordinate(kind):
    """Below the curvature bound the search along a coordinate (``search=True``,
    the step a fit takes once its local steps have converged) finds the minimum
    of the penalized objective along it, checked against a dense grid at random
    points of pbc and several lambdas (including the concave middle piece of
    the penalty, which a search from the endpoints alone can miss)."""
    from comprisk.penalized_fine_gray import _coordinate_step, _Line, _Penalty

    cols = ["age", "edema", "bili", "albumin", "protime", "stage"]
    data = pd.read_csv(FIXTURES_DIR / "cmprsk_pbc_data.csv")
    x = data[cols].to_numpy(dtype=float)
    x = (x - x.mean(0)) / x.std(0)
    time = data["time"].to_numpy(dtype=float)
    event = data["event"].to_numpy(dtype=int)
    n = len(time)
    cg, et, g_e, g_s = ipcw(time, event)
    along = risk_sets(time, event, cg, et, g_e, g_s).along
    pen = _Penalty(kind, 1.0, _PROX[kind][1])
    rng = np.random.default_rng(0)
    grid = np.linspace(-3.0, 3.0, 1201)
    checked = 0
    for lam in (0.05, 0.2, 0.28):
        for _ in range(3):
            beta = rng.normal(scale=0.4, size=x.shape[1]) * (rng.random(x.shape[1]) < 0.5)
            eta = x @ beta
            st, w, _, _ = _psh_working(eta, risk_sets(time, event, cg, et, g_e, g_s))
            for j in range(x.shape[1]):
                xj = x[:, j]
                v = float(w @ (xj * xj)) / n
                if not pen.low_curvature(0.0, v):
                    continue
                u = float(xj @ st) / n + v * beta[j]

                def at(b, xj=xj, eta=eta, bj=beta[j]):
                    return along(eta + (b - bj) * xj, xj)

                step = _coordinate_step(
                    pen, u, lam, 0.0, v, beta[j], lambda at=at: _Line(at), search=True
                )[0]
                f_step = at(step)[0] + pen.value(step, lam, 0.0)
                f_grid = min(at(b)[0] + pen.value(b, lam, 0.0) for b in grid)
                assert f_step <= f_grid + 1e-9
                checked += 1
    assert checked >= 10


def test_partial_likelihood_along_a_coordinate():
    """The O(n) line evaluation equals _psh_working's loss and gradient, and its
    second derivative the numerical one, with two censoring strata."""

    rng = np.random.default_rng(3)
    n = 120
    x = rng.normal(size=(n, 2))
    time = rng.integers(1, 30, n).astype(float)  # ties
    event = rng.integers(0, 3, n)
    cg, et, g_e, g_s = ipcw(time, event, rng.integers(0, 2, n))
    along = risk_sets(time, event, cg, et, g_e, g_s).along
    eta = x @ np.array([0.4, -0.3])
    xj = x[:, 1]
    st, _, loglik, _ = _psh_working(eta, risk_sets(time, event, cg, et, g_e, g_s))
    loss, grad, curv = along(eta, xj)
    assert loss == pytest.approx(-loglik / n, rel=1e-12)
    assert grad == pytest.approx(-float(xj @ st) / n, rel=1e-10)
    h = 1e-5
    numeric = (along(eta + h * xj, xj)[1] - along(eta - h * xj, xj)[1]) / (2 * h)
    assert curv == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_mcp_scad_path_is_stationary(kind):
    """Every converged MCP/SCAD solution on the pbc path satisfies the first-order
    conditions of the penalized objective, so keeping the current value when no
    candidate lowers the objective does not stop the solver early."""
    cols = ["age", "edema", "bili", "albumin", "protime", "stage"]
    data = pd.read_csv(FIXTURES_DIR / "cmprsk_pbc_data.csv")
    x = data[cols].to_numpy(dtype=float)
    x = (x - x.mean(0)) / x.std(0)
    time = data["time"].to_numpy(dtype=float)
    event = data["event"].to_numpy(dtype=int)
    n = len(time)
    m = PenalizedFineGrayRegression(penalty=kind, standardize=False, max_iter=20000, tol=1e-10).fit(
        x, time=time, event=event
    )
    assert m.converged_path_.all()
    cg, et, g_e, g_s = ipcw(time, event)
    gamma = _PROX[kind][1]
    for li, lam in enumerate(m.lambdas_):
        b = m.coef_path_[:, li]
        st = _psh_working(x @ b, risk_sets(time, event, cg, et, g_e, g_s))[0]
        grad = x.T @ st / n
        nz = b != 0.0
        t = np.abs(b[nz])
        if kind == "mcp":
            dp = np.maximum(lam - t / gamma, 0.0)
        else:
            dp = np.where(t <= lam, lam, np.maximum(gamma * lam - t, 0.0) / (gamma - 1.0))
        np.testing.assert_allclose(grad[nz], dp * np.sign(b[nz]), atol=1e-7)
        assert np.all(np.abs(grad[~nz]) <= lam + 1e-9)


# ---------------------------------------------------------------------------
# Path endpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("penalty", ["lasso", "elasticnet", "mcp", "scad"])
def test_lambda_max_zeros_all_coefficients(penalty):
    x, time, event = _toy_cr()
    kw = {"l1_ratio": 0.5} if penalty == "elasticnet" else {}
    m = PenalizedFineGrayRegression(penalty=penalty, n_lambda=50, **kw).fit(
        x, time=time, event=event
    )
    np.testing.assert_allclose(m.coef_path_[:, 0], 0.0, atol=1e-9)


def test_small_lambda_matches_unpenalized_fine_gray():
    x, time, event = _toy_cr()
    y = Surv.from_arrays(event=event, time=time)
    fg = FineGrayRegression().fit(x, y)
    # A negligible penalty: the LASSO path's last value scaled way down.
    m = PenalizedFineGrayRegression(penalty="lasso", n_lambda=60)
    lam_small = m.fit(x, y).lambdas_[-1] * 1e-4
    pen = PenalizedFineGrayRegression(
        penalty="lasso", lambdas=[lam_small], max_iter=5000, tol=1e-8
    ).fit(x, y)
    np.testing.assert_allclose(pen.coef_path_[:, 0], fg.coef_, atol=1e-3)


def test_ridge_shrinks_without_zeroing():
    x, time, event = _toy_cr()
    m = PenalizedFineGrayRegression(penalty="ridge", n_lambda=40).fit(x, time=time, event=event)
    # No exact zeros anywhere on a ridge path (with non-degenerate data).
    assert np.all(np.abs(m.coef_path_) > 0.0)
    # Coefficient norm decreases as lambda grows (lambdas_ is descending).
    norms = np.linalg.norm(m.coef_path_, axis=0)
    assert norms[0] < norms[-1]
    assert np.all(np.diff(norms) >= -1e-9)  # non-decreasing toward small lambda


def test_elasticnet_sparser_than_ridge_denser_than_lasso():
    x, time, event = _toy_cr(seed=3)
    common = dict(n_lambda=50)
    lasso = PenalizedFineGrayRegression(penalty="lasso", **common).fit(x, time=time, event=event)
    enet = PenalizedFineGrayRegression(penalty="elasticnet", l1_ratio=0.4, **common).fit(
        x, time=time, event=event
    )
    ridge = PenalizedFineGrayRegression(penalty="ridge", **common).fit(x, time=time, event=event)
    # Compare active-set sizes at a comparable mid-path lambda.
    idx = 30
    nz_lasso = int((np.abs(lasso.coef_path_[:, idx]) > 1e-8).sum())
    nz_enet = int((np.abs(enet.coef_path_[:, idx]) > 1e-8).sum())
    nz_ridge = int((np.abs(ridge.coef_path_[:, idx]) > 1e-8).sum())
    assert nz_lasso <= nz_enet <= nz_ridge == x.shape[1]


# ---------------------------------------------------------------------------
# First-order optimality (KKT) at the fitted coefficients
# ---------------------------------------------------------------------------


def test_kkt_conditions_at_lasso_solution():
    x, time, event = _toy_cr(n=400, seed=1)
    # standardize=False so KKT is stated directly on the reported coefficients.
    m = PenalizedFineGrayRegression(
        penalty="lasso", n_lambda=60, standardize=False, max_iter=5000, tol=1e-9
    ).fit(x, time=time, event=event)
    # Pick a lambda giving a genuinely partial model.
    nnz = (np.abs(m.coef_path_) > 1e-8).sum(axis=0)
    li = int(np.argmax((nnz > 0) & (nnz < x.shape[1])))
    lam = float(m.lambdas_[li])
    beta = m.coef_path_[:, li]

    n = x.shape[0]
    cengroup, et, g_e, g_s = ipcw(time, event)
    st, _w, _ll, _ls = _psh_working(x @ beta, risk_sets(time, event, cengroup, et, g_e, g_s))
    grad = (x.T @ st) / n  # gradient of the (1/n)-scaled partial log-likelihood

    active = np.abs(beta) > 1e-8
    assert active.any() and (~active).any()
    # Active coordinates: |grad_j| == lambda, sign(grad_j) == sign(beta_j).
    np.testing.assert_allclose(np.abs(grad[active]), lam, atol=2e-3)
    np.testing.assert_array_equal(np.sign(grad[active]), np.sign(beta[active]))
    # Inactive coordinates: |grad_j| <= lambda.
    assert np.all(np.abs(grad[~active]) <= lam + 2e-3)


# ---------------------------------------------------------------------------
# R `crrp` regression
# ---------------------------------------------------------------------------

_CRRP_CASES = [
    ("pbc", ["age", "edema", "bili", "albumin", "protime", "stage"], "event"),
    ("follic", ["age", "hgb", "clinstg", "ch"], "status"),
]


# LASSO only: crrp's SCAD/MCP prox is the v=1 form (Breheny-Huang Eq. 2.6), so
# comprisk's Eq. (3.7) path differs by design; test_objective_dominates_crrp gates those.
@pytest.mark.parametrize("name, cov_cols, event_col", _CRRP_CASES)
def test_path_matches_crrp_to_1e_3(name, cov_cols, event_col):
    fixture = FIXTURES_DIR / f"crrp_{name}_lasso_fit.csv"
    if not fixture.exists():
        pytest.skip(f"{fixture.name} missing; run Rscript tests/cross_check_crrp.R")
    ref = pd.read_csv(fixture)
    lambdas = ref["lambda"].drop_duplicates().to_numpy()
    n_lambda, p = lambdas.shape[0], len(cov_cols)
    beta_ref = ref["coef"].to_numpy().reshape(n_lambda, p).T
    se_ref = ref["se"].to_numpy().reshape(n_lambda, p).T

    data = pd.read_csv(FIXTURES_DIR / f"cmprsk_{name}_data.csv")
    x = data[cov_cols].to_numpy(dtype=float)
    time = data["time"].to_numpy(dtype=float)
    event = data[event_col].to_numpy(dtype=int)

    m = PenalizedFineGrayRegression(penalty="lasso", lambdas=lambdas, max_iter=5000, tol=1e-7).fit(
        x, time=time, event=event
    )
    order = np.argsort(m.lambdas_)[::-1]  # align to crrp's descending grid
    np.testing.assert_allclose(m.coef_path_[:, order], beta_ref, atol=1e-3)
    # crrp's SE uses the diagonal working curvature of its coordinate descent
    # over all coefficients; comprisk uses the full information on the selected
    # ones (Fan & Li 2001, Section 3.4), which differs by a few percent here.
    sel = beta_ref != 0  # comprisk gives no SE for unselected coefficients
    assert np.all(np.isnan(m.se_path_[:, order][~sel]))
    np.testing.assert_allclose(m.se_path_[:, order][sel], se_ref[sel], rtol=0.05, atol=1e-3)


# ---------------------------------------------------------------------------
# Positive correctness gate for SCAD / MCP: crforest's coefficient path must
# achieve a no-worse penalised-objective value at every lambda than the
# crrp fixture at the same lambda. The Eq.(3.7) patch was motivated by the
# observation that crrp / fastcmprsk converge to non-stationary points of
# their claimed objective when v != 1; this test makes the implicit ordering
# explicit. It is the load-bearing correctness check for SCAD and MCP; crrp's
# own SCAD/MCP paths are not matched (see test_path_matches_crrp_to_1e_3).
# ---------------------------------------------------------------------------


def _scad_pen_val(beta: float, lam: float, gamma: float) -> float:
    t = abs(beta)
    if t <= lam:
        return lam * t
    if t <= gamma * lam:
        return -(t * t - 2.0 * gamma * lam * t + lam * lam) / (2.0 * (gamma - 1.0))
    return lam * lam * (gamma + 1.0) / 2.0


def _mcp_pen_val(beta: float, lam: float, gamma: float) -> float:
    t = abs(beta)
    if t <= gamma * lam:
        return lam * t - t * t / (2.0 * gamma)
    return gamma * lam * lam / 2.0


def _penalised_objective(beta_vec, x_std, time, event, lam, penalty, gamma):
    from comprisk.penalized_fine_gray import _psh_working

    n = len(time)
    eta = x_std @ beta_vec
    event_times = _build_event_time_grid(time, event, cause=1)
    cg = np.zeros(n, dtype=np.int64)
    g_evt = _km_censoring_left_limit(time, event, cg, event_times)
    g_subj = _km_censoring_left_limit(time, event, cg, time)[:, 0]
    res = _psh_working(eta, risk_sets(time, event, cg, event_times, g_evt, g_subj))
    pen = _scad_pen_val if penalty == "scad" else _mcp_pen_val
    return -float(res[2]) / n + sum(pen(b, lam, gamma) for b in beta_vec)


@pytest.mark.parametrize("name, cov_cols, event_col", _CRRP_CASES)
@pytest.mark.parametrize("penalty", ["mcp", "scad"])
def test_objective_dominates_crrp(name, cov_cols, event_col, penalty):
    """At every lambda crrp emits, crforest's β must give an objective <=
    crrp's β + a tiny float-noise tolerance. Strict dominance at most
    lambdas (Eq.(3.7) finds genuinely better stationary points)."""
    fixture = FIXTURES_DIR / f"crrp_{name}_{penalty}_fit.csv"
    if not fixture.exists():
        pytest.skip(f"{fixture.name} missing")
    ref = pd.read_csv(fixture)
    lambdas = ref["lambda"].drop_duplicates().to_numpy()
    p = len(cov_cols)
    crrp_beta = ref["coef"].to_numpy().reshape(len(lambdas), p).T

    data = pd.read_csv(FIXTURES_DIR / f"cmprsk_{name}_data.csv")
    x = data[cov_cols].to_numpy(dtype=float)
    time = data["time"].to_numpy(dtype=float)
    event = data[event_col].to_numpy(dtype=int)
    x_std = (x - x.mean(0)) / x.std(0, ddof=0)

    gamma = 3.7 if penalty == "scad" else 2.7
    m = PenalizedFineGrayRegression(
        penalty=penalty,
        lambdas=lambdas,
        gamma=gamma,
        standardize=False,
        max_iter=20000,
        tol=1e-10,
    ).fit(x_std, time=time, event=event)
    order = np.argsort(m.lambdas_)[::-1]
    cf_beta = m.coef_path_[:, order]

    wins = ties = 0
    for i, lam in enumerate(lambdas):
        f_crrp = _penalised_objective(crrp_beta[:, i], x_std, time, event, lam, penalty, gamma)
        f_cf = _penalised_objective(cf_beta[:, i], x_std, time, event, lam, penalty, gamma)
        assert f_cf <= f_crrp + 1e-9, (
            f"crforest's β at lambda={lam} has worse objective "
            f"(f={f_cf:.6f}) than crrp's β (f={f_crrp:.6f}), Δ={f_cf - f_crrp:+.2e}"
        )
        if f_cf < f_crrp - 1e-9:
            wins += 1
        else:
            ties += 1
    # Strict dominance at the bulk of lambdas, not just ties everywhere
    # (would indicate the patch didn't take effect).
    assert wins >= 0.5 * len(lambdas), (
        f"crforest only strictly beat crrp at {wins}/{len(lambdas)} lambdas; "
        f"expected the Eq.(3.7) patch to dominate at >= half."
    )


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------


def test_cv_selects_lambda_and_orders_min_within_1se():
    x, time, event = _toy_cr(n=400, seed=2)
    m = PenalizedFineGrayRegression(penalty="lasso", n_lambda=40, cv=5, cv_random_state=0).fit(
        x, time=time, event=event
    )
    assert m.cv_deviance_.shape == (40,)
    assert m.cv_deviance_se_.shape == (40,)
    assert m.lambda_min_ is not None and m.lambda_1se_ is not None
    assert m.lambda_1se_ >= m.lambda_min_
    # Selected coef_ corresponds to lambda_min_.
    assert m.lambda_ == pytest.approx(m.lambda_min_)
    # The CV-selected model should recover the true signal sign on x0..x2.
    assert m.coef_[0] > 0 and m.coef_[1] < 0


def _brute_force_fg_loglik(time, event, x, beta):
    """Weighted Fine-Gray log partial likelihood by direct risk-set sums.

    One censoring stratum, distinct times, cause 1. The censoring survival is
    the Kaplan-Meier estimate from these data, evaluated just before a time.
    """

    def g_before(at):
        cens = time[(event == 0) & (time < at)]
        return np.prod([1.0 - 1.0 / np.sum(time >= c) for c in cens])

    eta = x @ beta
    total = 0.0
    for i in np.flatnonzero(event == 1):
        w = (time >= time[i]).astype(float)
        for j in np.flatnonzero((time < time[i]) & (event == 2)):
            w[j] = g_before(time[i]) / g_before(time[j])
        total += eta[i] - np.log(w @ np.exp(eta))
    return total


def test_cv_deviance_is_verweij_van_houwelingen():
    """pyOpenSci #340, round 3: fold k scores b_{-k} by l(b_{-k}) - l_{-k}(b_{-k})
    (Verweij & van Houwelingen 1993), not by its events' terms on the full risk
    sets. On the reviewer's fixture the two pick lambda 0.30 and 0.10."""
    time = np.arange(1.0, 11.0)
    event = np.array([1, 2, 0, 1, 0, 1, 2, 1, 0, 1])
    x = np.array(
        [[2, 0], [-1, 2], [0, -1], [1, -1], [-2, 0], [0, 1], [2, -2], [-1, 1], [0, 2], [1, 0]],
        dtype=float,
    )
    grid = np.array([0.3, 0.1, 0.02])
    settings = dict(
        penalty="elasticnet", l1_ratio=0.4, standardize=False, lambdas=grid, max_iter=5000, tol=1e-9
    )
    m = PenalizedFineGrayRegression(**settings, cv=3, cv_random_state=11).fit(
        x, time=time, event=event
    )
    # The package's fold assignment.
    fold = np.tile(np.arange(3), 4)[:10]
    np.random.default_rng(11).shuffle(fold)
    expected = np.zeros(grid.size)
    for k in range(3):
        train = fold != k
        fit = PenalizedFineGrayRegression(**settings).fit(
            x[train], time=time[train], event=event[train]
        )
        for li, beta in enumerate(fit.coef_path_.T):
            full = _brute_force_fg_loglik(time, event, x, beta)
            minus_k = _brute_force_fg_loglik(time[train], event[train], x[train], beta)
            expected[li] += -2.0 * (full - minus_k)
    np.testing.assert_allclose(m.cv_deviance_, expected, rtol=1e-10)
    # The reviewer's independent computation.
    np.testing.assert_allclose(m.cv_deviance_, [24.434000, 25.214200, 25.478588], atol=1e-6)
    assert m.lambda_min_ == 0.3


def test_cv_requires_integer_at_least_two():
    x, time, event = _toy_cr(n=120)
    with pytest.raises(ValueError, match="cv must be"):
        PenalizedFineGrayRegression(cv=1).fit(x, time=time, event=event)


def test_cv_cannot_exceed_number_of_subjects():
    """pyOpenSci #340 review: with more folds than subjects the empty folds
    scored 0 and counted as valid, which changed cv_deviance_se_."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 2))
    time = np.arange(1.0, 11.0)
    event = np.array([1, 0, 2, 1, 0, 1, 2, 0, 1, 0])
    with pytest.raises(ValueError, match="exceeds the number of subjects"):
        PenalizedFineGrayRegression(lambdas=[0.3, 0.1], cv=11).fit(X, time, event)
    est = PenalizedFineGrayRegression(lambdas=[0.3, 0.1], cv=10, cv_random_state=0).fit(
        X, time, event
    )
    assert est.cv_n_valid_folds_ == 10  # one subject per fold; every training part has events


def test_parallel_cv_matches_serial():
    x, time, event = _toy_cr(n=300, seed=2)
    common = dict(penalty="lasso", n_lambda=25, cv=4, cv_random_state=0)
    serial = PenalizedFineGrayRegression(n_jobs=1, **common).fit(x, time=time, event=event)
    parallel = PenalizedFineGrayRegression(n_jobs=2, **common).fit(x, time=time, event=event)
    np.testing.assert_array_equal(serial.cv_deviance_, parallel.cv_deviance_)
    np.testing.assert_array_equal(serial.cv_deviance_se_, parallel.cv_deviance_se_)
    assert serial.lambda_min_ == parallel.lambda_min_
    np.testing.assert_array_equal(serial.coef_, parallel.coef_)


# ---------------------------------------------------------------------------
# Standardization invariance
# ---------------------------------------------------------------------------


def test_standardize_makes_path_scale_equivariant():
    x, time, event = _toy_cr(seed=4)
    scales = np.array([1.0, 100.0, 0.01, 5.0, 1.0, 2.0, 1.0, 50.0])
    m1 = PenalizedFineGrayRegression(penalty="lasso", n_lambda=30).fit(x, time=time, event=event)
    m2 = PenalizedFineGrayRegression(penalty="lasso", n_lambda=30).fit(
        x * scales, time=time, event=event
    )
    # On the original scale, beta_j(scaled) = beta_j(orig) / scale_j.
    np.testing.assert_allclose(m2.coef_path_ * scales[:, None], m1.coef_path_, atol=1e-5)


# ---------------------------------------------------------------------------
# sklearn surface
# ---------------------------------------------------------------------------


def test_surv_y_equivalent_to_legacy_kwargs():
    x, time, event = _toy_cr(seed=5)
    y = Surv.from_arrays(event=event, time=time)
    a = PenalizedFineGrayRegression(penalty="lasso", n_lambda=30).fit(x, y)
    b = PenalizedFineGrayRegression(penalty="lasso", n_lambda=30).fit(x, time=time, event=event)
    np.testing.assert_array_equal(a.coef_path_, b.coef_path_)


# ---------------------------------------------------------------------------
# predict / predict_cumulative_incidence
# ---------------------------------------------------------------------------


def test_predict_returns_linear_predictor():
    x, time, event = _toy_cr()
    m = PenalizedFineGrayRegression(penalty="lasso", n_lambda=20).fit(x, time=time, event=event)
    np.testing.assert_allclose(m.predict(x[:5]), x[:5] @ m.coef_)


def test_predict_cumulative_incidence_shape_and_bounds():
    x, time, event = _toy_cr()
    m = PenalizedFineGrayRegression(penalty="lasso", n_lambda=20, cv=5, cv_random_state=0).fit(
        x, time=time, event=event
    )
    f_default = m.predict_cumulative_incidence(x[:7])
    assert f_default.shape[0] == 7
    assert np.all((f_default >= 0.0) & (f_default <= 1.0))
    # Monotone non-decreasing in time.
    assert np.all(np.diff(f_default, axis=1) >= -1e-12)
    f_times = m.predict_cumulative_incidence(x[:3], times=[0.5, 1.0, 2.0, 5.0])
    assert f_times.shape == (3, 4)
    assert np.all((f_times >= 0.0) & (f_times <= 1.0))


def test_coef_at_index_and_value():
    x, time, event = _toy_cr()
    m = PenalizedFineGrayRegression(penalty="lasso", n_lambda=30).fit(x, time=time, event=event)
    np.testing.assert_array_equal(m.coef_at(lambda_index=0), m.coef_path_[:, 0])
    # Nearest-lambda lookup.
    target = float(m.lambdas_[7])
    np.testing.assert_array_equal(m.coef_at(lambda_value=target), m.coef_path_[:, 7])
    with pytest.raises(ValueError, match="exactly one"):
        m.coef_at()


def test_predict_before_fit_raises():
    m = PenalizedFineGrayRegression()
    with pytest.raises(NotFittedError):
        m.predict(np.zeros((3, 4)))
    with pytest.raises(NotFittedError):
        m.predict_cumulative_incidence(np.zeros((3, 4)))
    with pytest.raises(NotFittedError):
        m.coef_at(0)


# ---------------------------------------------------------------------------
# BIC selection (default when cv is None)
# ---------------------------------------------------------------------------


def test_bic_selection_yields_sparse_coef():
    x, time, event = _toy_cr(n=400, seed=6)
    m = PenalizedFineGrayRegression(penalty="lasso", n_lambda=60).fit(x, time=time, event=event)
    assert m.lambda_min_ is None  # no CV ran
    assert m.lambda_index_ == int(np.nanargmin(m.bic_path_))
    # The true model has 3 active covariates; BIC should land near that.
    assert 1 <= int((np.abs(m.coef_) > 0).sum()) <= 5
    assert m.coef_[0] > 0 and m.coef_[1] < 0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_invalid_penalty_raises():
    x, time, event = _toy_cr(n=100)
    with pytest.raises(ValueError, match="penalty must be one of"):
        PenalizedFineGrayRegression(penalty="bridge").fit(x, time=time, event=event)


def test_invalid_gamma_raises():
    x, time, event = _toy_cr(n=100)
    with pytest.raises(ValueError, match="gamma must be > 1 for MCP"):
        PenalizedFineGrayRegression(penalty="mcp", gamma=0.5).fit(x, time=time, event=event)
    with pytest.raises(ValueError, match="gamma must be > 2 for SCAD"):
        PenalizedFineGrayRegression(penalty="scad", gamma=1.5).fit(x, time=time, event=event)


def test_invalid_l1_ratio_raises():
    x, time, event = _toy_cr(n=100)
    with pytest.raises(ValueError, match="l1_ratio must be in"):
        PenalizedFineGrayRegression(penalty="elasticnet", l1_ratio=0.0).fit(
            x, time=time, event=event
        )


# The reviewer's six subjects for the grid checks.
_GRID_X = np.array([[1.0], [1.0], [-1.0], [-1.0], [1.0], [-1.0]])
_GRID_T = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_GRID_E = np.array([1, 1, 1, 0, 2, 0])


@pytest.mark.parametrize(
    "lambdas, match",
    [
        ([np.nan, 0.1], "finite"),
        ([np.inf], "finite"),
        ([0.1, -np.inf], "finite"),
        ([-0.01], "non-negative"),
        ([0.1, -0.01], "non-negative"),
        ([[0.1, 0.2]], "1-D"),
        (0.1, "1-D"),
        ([], "non-empty"),
    ],
)
def test_invalid_explicit_lambdas_raise(lambdas, match):
    """A NaN in the grid got a finite CV deviance and was selected
    (``lambda_ = nan``, also by BIC; 0.11.0 raised ``LinAlgError``), and a
    negative or infinite ``lambda`` gave a fit reported as converged."""
    for kw in ({}, {"cv": 3, "cv_random_state": 2, "n_jobs": 1}):
        with pytest.raises(ValueError, match=f"lambdas must be .*{match}"):
            PenalizedFineGrayRegression(penalty="ridge", lambdas=lambdas, **kw).fit(
                _GRID_X, _GRID_T, _GRID_E
            )


def test_valid_explicit_lambdas_are_unchanged():
    """0 (no penalty) and an unsorted list stay valid."""
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0, 0.1, 0.05]).fit(
        _GRID_X, _GRID_T, _GRID_E
    )
    np.testing.assert_array_equal(m.lambdas_, [0.1, 0.05, 0.0])
    assert np.isfinite(m.lambda_)


@pytest.mark.parametrize("ratio", [0.0, -1.0, 1.0, 2.0, np.nan, np.inf])
def test_invalid_lambda_min_ratio_raises(ratio):
    """``lambda_min_ratio=0`` made the automatic grid ``[nan, 0, 0, ...]``, a
    negative or NaN ratio an all-NaN grid, and a ratio above 1 an ascending
    one."""
    with pytest.raises(ValueError, match=r"lambda_min_ratio must be .*\(0, 1\)"):
        PenalizedFineGrayRegression(lambda_min_ratio=ratio).fit(_GRID_X, _GRID_T, _GRID_E)


def test_lambda_min_ratio_that_underflows_raises():
    with pytest.raises(ValueError, match="underflows"):
        PenalizedFineGrayRegression(lambda_min_ratio=5e-324).fit(_GRID_X, _GRID_T, _GRID_E)


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"penalty": "mcp", "gamma": np.nan}, "gamma must be > 1 for MCP and finite"),
        ({"penalty": "mcp", "gamma": np.inf}, "gamma must be > 1 for MCP and finite"),
        ({"penalty": "scad", "gamma": np.nan}, "gamma must be > 2 for SCAD and finite"),
        ({"penalty": "scad", "gamma": np.inf}, "gamma must be > 2 for SCAD and finite"),
        ({"tol": np.nan}, "tol must be"),
        ({"tol": np.inf}, "tol must be"),
        ({"tol": -1.0}, "tol must be"),
        ({"max_iter": -3}, "max_iter must be"),
        ({"max_iter": 0}, "max_iter must be"),
        ({"max_iter": 2.5}, "max_iter must be"),
    ],
)
def test_invalid_numeric_hyperparameters_raise(kw, match):
    """gamma=NaN raised ``LinAlgError`` (MCP) or ran to ``max_iter`` (SCAD);
    gamma=inf, and tol=inf, gave fits reported as converged; tol=NaN or
    negative, and max_iter of 0 or below, ran without iterating to a
    convergence warning."""
    with pytest.raises(ValueError, match=match):
        PenalizedFineGrayRegression(lambdas=[0.1], **kw).fit(_GRID_X, _GRID_T, _GRID_E)


def test_boundary_hyperparameters_stay_valid():
    """tol=0 and max_iter=1 are not rejected."""
    PenalizedFineGrayRegression(lambdas=[0.1], tol=0.0).fit(_GRID_X, _GRID_T, _GRID_E)
    with pytest.warns(ConvergenceWarning):
        PenalizedFineGrayRegression(lambdas=[0.1], max_iter=1).fit(_GRID_X, _GRID_T, _GRID_E)


def test_no_cause_events_raises():
    x, time, event = _toy_cr(n=120)
    event = np.where(event == 1, 2, event)  # delete all cause-1 events
    with pytest.raises(ValueError, match="no subjects have event == cause"):
        PenalizedFineGrayRegression().fit(x, time=time, event=event)


def test_mismatched_lengths_raise():
    x, time, event = _toy_cr(n=120)
    with pytest.raises(ValueError, match="length"):
        PenalizedFineGrayRegression().fit(x, time=time[:-1], event=event)


def test_cengroup_path_runs():
    x, time, event = _toy_cr(n=200, seed=7)
    cg = (np.arange(200) % 2).astype(np.int64)
    m = PenalizedFineGrayRegression(penalty="lasso", n_lambda=20).fit(
        x, time=time, event=event, cengroup=cg
    )
    assert m.coef_path_.shape == (8, 20)


def test_cencode_remap():
    x, time, event = _toy_cr(n=200, seed=8)
    # Recode censored 0 -> 9 and ask the estimator to treat 9 as censoring.
    event_remap = np.where(event == 0, 9, event)
    a = PenalizedFineGrayRegression(penalty="lasso", n_lambda=20).fit(x, time=time, event=event)
    b = PenalizedFineGrayRegression(penalty="lasso", n_lambda=20, cencode=9).fit(
        x, time=time, event=event_remap
    )
    np.testing.assert_allclose(a.coef_path_, b.coef_path_, atol=1e-12)


# ---------------------------------------------------------------------------
# pyOpenSci review #340 (reviewer 2, round 2)
# ---------------------------------------------------------------------------


def _cr_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    t1 = rng.exponential(np.exp(-0.8 * X[:, 0]))
    t2 = rng.exponential(2.0, n)
    tc = rng.exponential(3.0, n)
    time = np.minimum.reduce([t1, t2, tc])
    event = np.where((t1 <= t2) & (t1 <= tc), 1, np.where(t2 <= tc, 2, 0))
    return X, time, event


def test_penalty_curvature_matches_each_family():
    """p'(|b|)/|b| for the package's penalty lambda*(p_{alpha}(|t|) + (1-alpha) t^2/2)."""
    from comprisk.penalized_fine_gray import _Penalty

    b = np.array([0.0, 0.2, 1.5])
    lam = 0.3
    nan = float("nan")
    np.testing.assert_allclose(
        _Penalty("lasso", 1.0, nan).curvature(b, lam), [0, lam / 0.2, lam / 1.5]
    )
    np.testing.assert_allclose(_Penalty("lasso", 0.0, nan).curvature(b, lam), [lam, lam, lam])
    a = 0.4
    np.testing.assert_allclose(
        _Penalty("lasso", a, nan).curvature(b, lam),
        [lam * (1 - a), lam * a / 0.2 + lam * (1 - a), lam * a / 1.5 + lam * (1 - a)],
    )
    g = 3.0
    l1 = lam * a
    np.testing.assert_allclose(
        _Penalty("mcp", a, g).curvature(b, lam),
        [
            lam * (1 - a),
            max(l1 - 0.2 / g, 0) / 0.2 + lam * (1 - a),
            max(l1 - 1.5 / g, 0) / 1.5 + lam * (1 - a),
        ],
    )


def test_elastic_net_standard_errors_are_continuous_in_the_mixing_parameter():
    """Ridge is elastic-net with alpha = 0, so its SEs are the alpha -> 0 limit.

    Before the fix, ridge and elastic-net used the lasso correction lambda/|b|,
    so ridge SEs were far too small for small coefficients."""
    X, time, event = _cr_data()
    ridge = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.05]).fit(X, time, event)
    near = PenalizedFineGrayRegression(penalty="elasticnet", l1_ratio=1e-6, lambdas=[0.05]).fit(
        X, time, event
    )
    np.testing.assert_allclose(near.coef_, ridge.coef_, rtol=1e-4)
    np.testing.assert_allclose(near.se_, ridge.se_, rtol=1e-4)


def test_cv_fold_without_held_out_events_is_scored():
    """pyOpenSci #340: one cause-1 event and two folds. 0.11.0 raised because no
    fold had events on both sides. Under Verweij & van Houwelingen the fold
    without the event is scored (its training part has it); the fold holding
    the event cannot be fitted without it and is skipped."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 2))
    time = np.arange(1.0, 11.0)
    event = np.zeros(10, dtype=int)
    event[3], event[6] = 1, 2
    with pytest.warns(UserWarning, match="1 of 2 cross-validation folds.*one remaining fold"):
        est = PenalizedFineGrayRegression(lambdas=[0.3, 0.1, 0.02], cv=2, cv_random_state=0).fit(
            X, time, event
        )
    assert est.cv_n_valid_folds_ == 1
    assert np.all(np.isfinite(est.cv_deviance_))
    assert np.all(np.isnan(est.cv_deviance_se_)) and est.lambda_1se_ is None


def test_cv_with_no_valid_fold_raises(monkeypatch):
    """When no fold can be scored, fit raises rather than pick a lambda."""
    X, time, event = _cr_data(n=60, seed=1)
    nan = np.full(2, np.nan)
    monkeypatch.setattr(
        PenalizedFineGrayRegression,
        "_cross_validate",
        lambda self, *a: ((nan, nan, 3, 0, 0, 0, 2), {}),
    )
    est = PenalizedFineGrayRegression(lambdas=[0.3, 0.1], cv=3, cv_random_state=0)
    with pytest.raises(ValueError, match="could not score any lambda"):
        est.fit(X, time, event)


def test_cv_skips_only_folds_without_training_events():
    """All cause-1 events in one fold: that fold cannot be fitted without them and
    is skipped. The other two have no held-out events and are still scored."""
    X, time, event = _cr_data(n=60, seed=1)
    k = 3
    fold_of = np.tile(np.arange(k), 60 // k + 1)[:60]  # the package's assignment
    np.random.default_rng(0).shuffle(fold_of)
    event = np.where(event == 1, 0, event)
    event[np.flatnonzero(fold_of == 0)[:4]] = 1
    with pytest.warns(UserWarning, match="1 of 3 cross-validation folds"):
        est = PenalizedFineGrayRegression(lambdas=[0.3, 0.1], cv=k, cv_random_state=0).fit(
            X, time, event
        )
    assert est.cv_n_valid_folds_ == 2
    assert np.all(np.isfinite(est.cv_deviance_)) and np.all(np.isfinite(est.cv_deviance_se_))


@pytest.mark.parametrize("standardize", [True, False])
def test_se_reduces_to_fine_gray_as_lambda_vanishes(standardize):
    """With a vanishing ridge penalty the sandwich is the inverse information,
    so the SEs equal FineGrayRegression's model-based SEs, wherever the
    covariates are centred (pyOpenSci review #340)."""
    X, time, event = _cr_data()
    fg = FineGrayRegression().fit(X, time, event)
    for shift in (0.0, 3.0):
        Xs = X + np.array([shift, 0.0, 0.0])
        m = PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[1e-9], standardize=standardize, max_iter=5000, tol=1e-10
        ).fit(Xs, time, event)
        np.testing.assert_allclose(m.coef_, fg.coef_, rtol=1e-4)
        np.testing.assert_allclose(m.se_, fg.se_, rtol=1e-4)


def test_unstandardized_fit_does_not_depend_on_covariate_location():
    """standardize=False: shifting a covariate leaves the partial likelihood,
    hence the fit, unchanged; the coordinate descent must converge either way."""
    X, time, event = _cr_data()
    base = PenalizedFineGrayRegression(lambdas=[0.02], standardize=False).fit(X, time, event)
    shifted = PenalizedFineGrayRegression(lambdas=[0.02], standardize=False).fit(
        X + np.array([50.0, 0.0, 0.0]), time, event
    )
    assert shifted.converged_path_.all()
    np.testing.assert_allclose(shifted.coef_, base.coef_, atol=1e-6)
    np.testing.assert_allclose(shifted.se_, base.se_, rtol=1e-5)


def test_se_is_the_sandwich_on_the_selected_coefficients():
    """Fan & Li (2001, Section 3.4): the sandwich covers the nonzero
    coefficients only. Here elastic net keeps the first covariate, and its SE
    equals that of the same penalized fit on that covariate alone; the
    unselected one has no SE (pyOpenSci review #340)."""
    X = np.array([[4, 3], [3, 2], [0, 1], [1, 2], [2, 1], [-1, 0], [-2, -1], [-3, -2]], float)
    time = np.arange(1.0, 9.0)
    event = np.array([1, 1, 2, 0, 1, 2, 1, 0])
    kw = dict(penalty="elasticnet", lambdas=[0.1], l1_ratio=0.8, standardize=False, tol=1e-10)
    both = PenalizedFineGrayRegression(**kw).fit(X, time, event)
    one = PenalizedFineGrayRegression(**kw).fit(X[:, :1], time, event)
    assert both.coef_[1] == 0.0 and np.isnan(both.se_[1])
    np.testing.assert_allclose(both.coef_[0], one.coef_[0], rtol=1e-6)
    np.testing.assert_allclose(both.se_[0], one.se_[0], rtol=1e-6)
    assert both.se_[0] == pytest.approx(0.387096, abs=1e-6)


def test_ridge_keeps_the_standard_error_of_a_zero_estimate():
    """Ridge does not select, so a coefficient that lands exactly at zero is
    still estimated and keeps its SE (pyOpenSci review #340)."""
    X = np.array([[1.0], [-1.0], [1.0], [-1.0], [1.0], [-1.0]])
    time = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    event = np.array([1, 1, 1, 1, 0, 0])
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.3], standardize=False).fit(
        X, time, event
    )
    assert m.coef_[0] == 0.0
    assert np.isfinite(m.se_[0]) and m.se_[0] > 0


@pytest.mark.parametrize("penalty", ["lasso", "elasticnet"])
def test_unpenalized_fit_keeps_every_coefficient_in_the_sandwich(penalty):
    """At lambda = 0 nothing is selected, so a coefficient that lands at zero
    keeps its SE and the others match FineGrayRegression (pyOpenSci review #340)."""
    u = np.repeat([2, -1, -2, 1, 1, 0, -1, 0], 2).astype(float)
    time = np.repeat(np.arange(1.0, 9.0), 2)
    event = np.repeat([1, 2, 1, 0, 1, 2, 1, 0], 2)
    X = np.column_stack([u, u + np.tile([-0.4, 0.4], 8)])
    kw = {"l1_ratio": 0.5} if penalty == "elasticnet" else {}
    m = PenalizedFineGrayRegression(
        penalty=penalty, lambdas=[0.0], tol=1e-12, max_iter=10_000, **kw
    ).fit(X, time, event)
    fg = FineGrayRegression().fit(X, time, event)
    np.testing.assert_allclose(m.se_, fg.se_, rtol=1e-5)


# ---------------------------------------------------------------------------
# Separation: MCP/SCAD with no finite minimizer (pyOpenSci #340 follow-up)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_mcp_scad_separation_is_not_reported_as_converged(kind):
    """x = 1 for four subjects who all have the target event: on the flat tail of
    the penalty the partial likelihood keeps improving as the coefficient grows,
    so there is no finite minimizer. The fit used to stop at 18.87 with a zero
    standard error and converged_ True."""
    x, time, event = separation_data()
    x = x[:, None]
    with pytest.warns(ConvergenceWarning, match="no finite minimizer"):
        m = PenalizedFineGrayRegression(penalty=kind, lambdas=[0.04], max_iter=30).fit(
            x, time, event
        )
    assert not m.converged_ and not m.converged_path_[0]
    assert np.isnan(m.se_).all()
    # The L1 penalty grows without bound, so LASSO still has a finite minimizer.
    lasso = PenalizedFineGrayRegression(penalty="lasso", lambdas=[0.04]).fit(x, time, event)
    assert lasso.converged_ and np.all(np.isfinite(lasso.se_)) and np.all(lasso.se_ > 0)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_separation_with_a_large_lambda_selects_zero(kind):
    """Under the same separation a large enough lambda makes zero the minimizer:
    the tail's limiting objective (loss limit plus the flat penalty) is higher."""
    x, time, event = separation_data()
    x = x[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = PenalizedFineGrayRegression(penalty=kind, lambdas=[5.0]).fit(x, time, event)
    assert m.converged_ and m.coef_[0] == 0.0


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_separation_with_a_ridge_part_has_a_finite_minimizer(kind):
    """With l1_ratio < 1 the ridge part grows on the tail, so the coefficient is
    finite, converged, and has a standard error."""
    x, time, event = separation_data()
    x = x[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = PenalizedFineGrayRegression(penalty=kind, l1_ratio=0.5, lambdas=[0.04]).fit(
            x, time, event
        )
    assert m.converged_ and 0.0 < m.coef_[0] < 10.0
    assert np.isfinite(m.se_[0]) and m.se_[0] > 0.0


def test_separation_limit_of_the_partial_likelihood():
    """tail_limit recognizes separation from the risk sets (each event subject has
    the largest covariate in its risk set, some risk set a smaller one) and
    returns the loss's limit, which the loss approaches from above."""

    x, time, event = separation_data()
    n = len(time)
    cg, et, g_e, g_s = ipcw(time, event)
    along = risk_sets(time, event, cg, et, g_e, g_s).along
    eta = np.zeros(n)
    limit = along.tail_limit(eta, x, 1.0)
    assert along.tail_limit(eta, x, -1.0) is None  # the other way the loss grows
    losses = [along(eta + t * x, x)[0] for t in (1.0, 5.0, 20.0)]
    assert losses[0] > losses[1] > losses[2] >= limit
    # events 1-4 at times 1-4: risk sets {4 - k + 1 ones, 8 zeros} ... limit = sum log(#ones)
    expected = -sum(-np.log(4 - k) for k in range(4)) / n
    assert limit == pytest.approx(expected, rel=1e-12)


def _separated_group_data():
    # An example: 12 of 80 subjects form a group with target
    # events or censoring only, so the group effect has no finite estimate.
    rng = np.random.default_rng(3)
    n = 80
    time = np.arange(1.0, n + 1)
    rng.shuffle(time)
    grp = (np.arange(n) < 12).astype(float)
    event = np.where(rng.uniform(size=n) < 0.5, 2, 0)
    event[grp == 1] = np.where(rng.uniform(size=12) < 0.5, 1, 0)
    return np.c_[grp, rng.normal(size=n)], time, event


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_mcp_scad_separation_on_the_automatic_path(kind):
    """Default settings used to report coef 37.6 with SE 3.3e7 and every lambda
    converged. The working curvature of the coordinate descent does not see the
    likelihood flatten, so a closed-form step onto the flat tail of a separated
    coordinate is checked on the partial likelihood itself."""
    X, time, event = _separated_group_data()
    with pytest.warns(ConvergenceWarning, match="no finite minimizer"):
        m = PenalizedFineGrayRegression(penalty=kind).fit(X, time=time, event=event)
    bad = ~m.converged_path_
    assert bad.any()
    assert np.isnan(m.se_path_[:, bad]).all() and np.isnan(m.bic_path_[bad]).all()
    assert m.converged_ and not bad[m.lambda_index_]  # BIC selects a finite estimate
    assert np.all(np.abs(m.coef_) < 10.0)
    # Cross-validation does not score training fits without a finite estimate.
    # Here one fold is separated at every lambda, so no lambda can be scored on
    # all folds, and fit says so (the fold is not dropped: which folds rank the
    # lambdas must not depend on the grid).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        with pytest.raises(ValueError, match="no finite estimate \\(separation"):
            PenalizedFineGrayRegression(penalty=kind, cv=3, cv_random_state=0).fit(
                X, time=time, event=event
            )


def test_cv_error_names_separation_in_a_fold():
    """In one fold of the 40-subject example the only remaining x = 1 subject is a
    target event, so every SCAD training fit is separated. That fold is not
    dropped (an earlier candidate of this release skipped it, which made the
    valid folds depend on the grid), so no lambda can be scored, and the error
    names separation, not missing events or max_iter."""
    n = 40
    x = np.zeros(n)
    x[[0, -1]] = 1.0
    time = np.arange(1.0, n + 1)
    event = np.array([1, 1] + [2] * (n - 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        with pytest.raises(ValueError, match="no finite estimate \\(separation") as err:
            PenalizedFineGrayRegression(
                penalty="scad", standardize=False, cv=5, cv_random_state=0, n_lambda=30
            ).fit(x[:, None], time, event)
    assert "max_iter" not in str(err.value) and "have no cause" not in str(err.value)


# ---------------------------------------------------------------------------
# Risk-set sums offset by the risk-set members only (pyOpenSci #340 follow-up)
# ---------------------------------------------------------------------------


def test_subject_outside_every_risk_set_does_not_underflow_the_sums():
    """A subject censored before the first target event enters no risk set, so its
    linear predictor cannot change the partial likelihood. Offsetting the sums by
    the largest linear predictor overall underflowed them when that subject's was
    large (covariate 1000), and the CV scores became NaN."""
    rng = np.random.default_rng(4)
    n = 18
    x = rng.normal(size=(n, 2))
    time = np.arange(1.0, n + 1)
    event = np.array([0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 0, 1, 2, 0, 1, 0, 2])
    cg, et, g_e, g_s = ipcw(time, event)
    eta = x @ np.array([0.3, -0.2])
    reference = _psh_working(eta, risk_sets(time, event, cg, et, g_e, g_s))
    eta[0] = 1000.0 * 0.3  # subject 0 is censored at time 1, before any target event
    shifted = _psh_working(eta, risk_sets(time, event, cg, et, g_e, g_s))
    assert shifted is not None
    assert shifted[2] == pytest.approx(reference[2], rel=1e-12)
    np.testing.assert_allclose(shifted[0][1:], reference[0][1:], rtol=1e-10, atol=1e-14)

    x[0, 0] = 1000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        m = PenalizedFineGrayRegression(
            penalty="lasso",
            lambdas=[0.3, 0.1, 0.03, 0.01],
            cv=3,
            cv_random_state=0,
            standardize=False,
        ).fit(x, time, event)
    assert m.cv_n_valid_folds_ == 3 and np.all(np.isfinite(m.cv_deviance_))
    assert m.converged_path_.all()


def _outside_subject_data(value):
    # Subject 0 is censored at time 1, before the first target event, so it
    # enters no risk set and its covariate cannot change the partial likelihood.
    rng = np.random.default_rng(4)
    n = 18
    x = rng.normal(size=(n, 2))
    x[0, 0] = value
    time = np.arange(1.0, n + 1)
    event = np.array([0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 0, 1, 2, 0, 1, 0, 2])
    return x, time, event


_CONVEX = [("lasso", {}), ("elasticnet", {"l1_ratio": 0.5}), ("ridge", {})]


@pytest.mark.parametrize("kind, kw", _CONVEX)
def test_subject_outside_every_risk_set_does_not_move_the_path(kind, kw):
    """The columns were centred at their mean over all subjects. With subject 0's
    covariate at 1000 the centre was far from every risk set, the quadratic
    approximation stepped far off, and the LASSO deviance rose from 34 to 92
    with converged_path_ False from the second lambda. The centre is now the
    mean over the subjects that enter a risk set."""
    fits = [
        PenalizedFineGrayRegression(
            penalty=kind, lambdas=[0.3, 0.1, 0.03, 0.01], standardize=False, **kw
        ).fit(*_outside_subject_data(v))
        for v in (0.0, 1000.0)
    ]
    a, b = fits
    assert a.converged_path_.all() and b.converged_path_.all()
    np.testing.assert_array_equal(a.n_iter_path_, b.n_iter_path_)
    np.testing.assert_allclose(b.coef_path_, a.coef_path_, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(b.deviance_path_, a.deviance_path_, rtol=1e-12)


@pytest.mark.parametrize("kind, kw", _CONVEX)
def test_path_descends_with_standardization(kind, kw):
    """With standardization subject 0 changes the column scale, so the penalty
    and the path differ from the covariate at 0. Each lambda still ends at a
    penalized objective no higher than at zero or at its warm start."""
    from comprisk.penalized_fine_gray import _Penalty

    x, time, event = _outside_subject_data(1000.0)
    m = PenalizedFineGrayRegression(penalty=kind, lambdas=[0.3, 0.1, 0.03, 0.01], **kw).fit(
        x, time, event
    )
    n = len(time)
    alpha = 0.0 if kind == "ridge" else kw.get("l1_ratio", 1.0)
    pen = _Penalty("lasso", alpha, np.nan)
    b_std = m.coef_path_ * x.std(axis=0)[:, None]

    def objective(dev, b, lam):
        return dev / (2 * n) + sum(pen.value(c, lam * alpha, lam * (1 - alpha)) for c in b)

    assert m.converged_path_.all()
    for k, lam in enumerate(m.lambdas_):
        final = objective(m.deviance_path_[k], b_std[:, k], lam)
        assert final <= objective(m.null_deviance_, np.zeros(2), lam) + 1e-12
        if k:
            warm = objective(m.deviance_path_[k - 1], b_std[:, k - 1], lam)
            assert final <= warm + 1e-12


@pytest.mark.parametrize("kind, kw", _CONVEX)
def test_a_sweep_that_raises_the_objective_is_redone_exactly(kind, kw, monkeypatch):
    """With the old centre (over all subjects) the closed-form sweep raises the
    penalized objective. Such a sweep is undone and the lambda continues with
    exact minimization along each coordinate, so the path still converges to
    the one with the covariate at 0."""
    from dataclasses import replace

    import comprisk.penalized_fine_gray as pfg
    from comprisk._risk_sets import _shift_centre

    plain = pfg._standardize

    def over_everyone(x, scale_columns, ctx):
        everyone = np.ones(x.shape[0], dtype=bool)
        return plain(
            x, scale_columns, replace(ctx, members=everyone, centre=_shift_centre(x, everyone))
        )

    monkeypatch.setattr(pfg, "_standardize", over_everyone)
    est = dict(penalty=kind, lambdas=[0.3, 0.1, 0.03, 0.01], standardize=False, **kw)
    a = PenalizedFineGrayRegression(**est).fit(*_outside_subject_data(0.0))
    b = PenalizedFineGrayRegression(**est).fit(*_outside_subject_data(1000.0))
    assert b.converged_path_.all()
    np.testing.assert_allclose(b.coef_path_, a.coef_path_, rtol=0, atol=1e-4)
    # The two fits stop at different points within tol (the joint step can
    # move one closer to the minimum), so compare the penalized objectives,
    # which are flat there, rather than the deviances.
    n = len(_outside_subject_data(0.0)[1])
    alpha = 0.0 if kind == "ridge" else kw.get("l1_ratio", 1.0)
    pen = pfg._Penalty("lasso", alpha, np.nan)

    def objective(m):
        return np.array([
            m.deviance_path_[k] / (2 * n)
            + sum(pen.value(c, lam * alpha, lam * (1 - alpha)) for c in m.coef_path_[:, k])
            for k, lam in enumerate(m.lambdas_)
        ])  # fmt: skip

    np.testing.assert_allclose(objective(b), objective(a), rtol=0, atol=1e-10)


def test_psh_working_with_risk_sets_far_apart():
    x, time, event = far_apart_data()
    eta = x * np.log(4.0)
    cg = np.zeros(len(time), dtype=np.int64)
    res = _psh_working(
        eta, risk_sets(time, event, cg, np.array([1.0, 2.0]), np.ones((2, 1)), np.ones(21))
    )
    expected = oracle_loglik(np.log(4.0), x, time, event)
    assert res is not None and res[2] == pytest.approx(expected, rel=1e-12)  # -28.029875


@pytest.mark.parametrize("lam, expected", [(1e-4, 1.3844782230), (0.05, 0.8824919409)])
def test_ridge_with_risk_sets_far_apart(lam, expected):
    """Reference values from an independent log-sum-exp computation. The single
    offset made the sums underflow, and the diagonal working curvature (about
    300 times the exact one here) made the steps crawl."""
    x, time, event = far_apart_data()
    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[lam], standardize=False, max_iter=1000, tol=1e-12
    ).fit(x[:, None], time, event)
    assert m.converged_
    np.testing.assert_allclose(m.coef_, [expected], atol=1e-8)
    cif = m.predict_cumulative_incidence(np.array([[2000.0], [0.0]]), times=[0.0, 1.0, 2.0])
    assert np.all(np.isfinite(cif)) and cif[0, 0] == 0.0 and cif[0, 2] == pytest.approx(1.0)


def test_cv_with_risk_sets_far_apart():
    x, time, event = far_apart_data()
    m = PenalizedFineGrayRegression(
        penalty="ridge",
        lambdas=[0.05, 1e-4],
        standardize=False,
        max_iter=1000,
        tol=1e-12,
        cv=3,
        cv_random_state=5,
    ).fit(x[:, None], time, event)
    np.testing.assert_allclose(m.cv_deviance_, [73.08005819, 73.01099760], atol=1e-7)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_separation_at_every_lambda(kind):
    """With every lambda separated there is nothing finite to select: BIC and SEs
    are NaN everywhere, lambda_ is the largest and fit says so."""
    x, time, event = separation_data()
    x = x[:, None]
    with pytest.warns(ConvergenceWarning, match="at every lambda"):
        m = PenalizedFineGrayRegression(penalty=kind, lambdas=[0.04, 0.03, 0.02]).fit(
            x, time, event
        )
    assert np.isnan(m.bic_path_).all() and np.isnan(m.se_path_).all()
    assert not m.converged_path_.any() and not m.converged_
    assert m.lambda_ == 0.04


# ---------------------------------------------------------------------------
# Separation follow-ups (pyOpenSci #340 follow-up)
# ---------------------------------------------------------------------------


def _tied_separation_data():
    # 50 subjects: 20 target events at time 2 (x = 1), 30 censored at 7 (x = 0).
    event = np.r_[np.ones(20, int), np.zeros(30, int)]
    time = np.r_[np.full(20, 2.0), np.full(30, 7.0)]
    return event.astype(float)[:, None], time, event


def test_mcp_zero_is_checked_against_the_separated_tail():
    """The working curvature (0.392) is above MCP's bound, so the closed form
    returned zero and the fit reported a converged zero, although the flat tail
    has a lower objective (limit 1.5358 < 1.5648 at zero)."""
    x, time, event = _tied_separation_data()
    with pytest.warns(ConvergenceWarning, match="no finite minimizer"):
        m = PenalizedFineGrayRegression(penalty="mcp", lambdas=[0.5], tol=1e-9).fit(x, time, event)
    assert not m.converged_ and np.isnan(m.se_[0])
    # The automatic path starts where zero is the minimizer: the tail limit
    # (q log(d) + gamma lambda^2 / 2) is not below the objective at zero.
    with pytest.warns(ConvergenceWarning):
        auto = PenalizedFineGrayRegression(penalty="mcp", n_lambda=6, tol=1e-9).fit(x, time, event)
    lam_max = auto.lambdas_[0]
    assert auto.converged_path_[0] and auto.coef_path_[0, 0] == 0.0
    loss0 = -20 / 50 * (0.0 - np.log(50.0))  # every risk set is everyone, eta = 0
    tail = 20 / 50 * np.log(20.0) + 2.7 * lam_max**2 / 2
    assert tail >= loss0 - 1e-12
    assert auto.lambda_ == lam_max


def test_cv_does_not_select_a_lambda_without_a_finite_full_data_estimate():
    """Both training folds fit 0.36, but the full-data fit there has no finite
    minimizer: cross-validation used to select it."""
    fold = np.tile([0, 1], 10)
    np.random.default_rng(71).shuffle(fold)
    event = np.zeros(20, dtype=int)
    event[np.flatnonzero(fold == 0)[:1]] = 1
    event[np.flatnonzero(fold == 1)[:7]] = 1
    x = (1.75 * event)[:, None]
    with pytest.warns(ConvergenceWarning):
        m = PenalizedFineGrayRegression(
            penalty="scad",
            standardize=False,
            lambdas=[1.6, 0.36, 0.004],
            tol=1e-8,
            cv=2,
            cv_random_state=71,
        ).fit(x, np.ones(20), event)
    assert m.converged_path_.tolist() == [True, False, False]
    assert np.isfinite(m.cv_deviance_[1])  # the fold score is kept as a diagnostic
    assert m.cv_deviance_[1] < m.cv_deviance_[0]
    assert m.lambda_min_ == m.lambda_1se_ == m.lambda_ == 1.6 and m.converged_


def _joint_separation_data(seed=42):
    # An example: target events are the subjects with the largest
    # z1 - z2, but neither z1 nor z2 alone separates them.
    rng = np.random.default_rng(seed)
    n, k = 50, 15
    z1, z2 = rng.normal(size=n) * 2, rng.normal(size=n) * 2
    order = np.argsort(-(z1 - z2))
    time, event = np.empty(n), np.empty(n, int)
    time[order[:k]] = np.arange(1, k + 1)
    event[order[:k]] = 1
    rest = order[k:]
    time[rest] = rng.integers(3, 25, rest.size)
    event[rest] = rng.choice([0, 2], rest.size)
    return np.column_stack([z1, z2]), time, event, rng.integers(0, 2, n)


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_joint_separation_is_detected_along_the_fitted_direction(kind):
    """Coefficients of about +-275 used to be selected by BIC with converged_
    True; the check along X @ coef flags those lambdas."""
    X, time, event, cg = _joint_separation_data()
    with pytest.warns(ConvergenceWarning, match="no finite minimizer"):
        m = PenalizedFineGrayRegression(penalty=kind, n_lambda=20).fit(X, time, event, cengroup=cg)
    bad = ~m.converged_path_
    assert bad.any() and np.isnan(m.bic_path_[bad]).all()
    assert m.converged_ and np.all(np.abs(m.coef_) < 10.0)


def test_joint_separation_fit_is_reproducible():
    """Pins a joint-separation path (another seed of the example above). The
    two coefficients separate the data together, and MCP is flat beyond
    gamma * lambda, so below the first lambda (where zero is a local minimum)
    the penalized objective has no finite minimizer. Until the joint step, the
    coordinate steps crawled along the separating direction and the three
    smallest lambdas reached max_iter (0.000742 at coefficients 14.44 and
    -14.34); the joint step follows that direction, and they are found
    separated like the others. None is selected."""
    X, time, event, cg = _joint_separation_data(seed=37)
    with pytest.warns(ConvergenceWarning, match="at 19 of 20 lambdas .* no finite minimizer"):
        m = PenalizedFineGrayRegression(penalty="mcp", n_lambda=20).fit(X, time, event, cengroup=cg)
    assert m.converged_path_.tolist() == [True] + [False] * 19
    assert np.all(m.n_iter_path_ < 1000)
    assert np.all(np.isnan(m.se_path_[:, 1:])) and np.all(np.isnan(m.bic_path_[1:]))
    assert np.all(np.sign(m.coef_path_[:, 1:]) == np.array([[1.0], [-1.0]]))
    assert m.lambda_ == m.lambdas_[0] and m.converged_


@pytest.mark.parametrize("cv", [None, 3])
def test_selection_considers_only_converged_fits(cv):
    """On the seed-37 joint-separation data the lambdas that are neither
    converged nor flagged depend on the column order (0.0196 and 0.249 reach
    max_iter in one order each), and BIC selected them. Selection now considers
    only converged fits: both orders select 0.358442, with zero coefficients,
    by BIC; 3-fold CV raises in both orders, for the same reason."""
    X, time, event, cg = _joint_separation_data(seed=37)
    if cv is not None:
        # One 3-fold training part is separated at every lambda, so CV can
        # score none (that fold is not dropped, or the grid would decide the
        # folds): both column orders raise, with the same reason.
        msgs = []
        for cols in ([0, 1], [1, 0]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                with pytest.raises(ValueError, match="separation in that fold") as err:
                    PenalizedFineGrayRegression(
                        penalty="mcp", n_lambda=20, cv=cv, cv_random_state=1
                    ).fit(X[:, cols], time, event, cengroup=cg)
            msgs.append(str(err.value))
        assert msgs[0] == msgs[1]
        return
    fits = []
    for cols in ([0, 1], [1, 0]):
        with pytest.warns(ConvergenceWarning, match="not selected"):
            m = PenalizedFineGrayRegression(
                penalty="mcp", n_lambda=20, cv=cv, cv_random_state=1
            ).fit(X[:, cols], time, event, cengroup=cg)
        assert m.converged_ and m.converged_path_[m.lambda_index_]
        fits.append(m)
    a, b = fits
    assert a.lambda_ == b.lambda_ == pytest.approx(0.3584417502296225, rel=1e-12)
    assert np.all(a.coef_ == 0.0) and np.all(b.coef_ == 0.0)
    np.testing.assert_array_equal(a.converged_path_, b.converged_path_)
    if cv is not None:
        assert a.lambda_min_ == b.lambda_min_ == a.lambda_


def test_no_converged_lambda_warns_to_increase_max_iter():
    """With no converged lambda there is nothing to select: lambda_ is the
    largest, converged_ is False and the warning says to increase max_iter. A
    single lambda keeps the usual warning."""
    x, time, event = _toy_cr(n=200, seed=7)
    with pytest.warns(
        ConvergenceWarning,
        match="converged at no lambda.*reached max_iter=1: increase it and refit",
    ):
        m = PenalizedFineGrayRegression(lambdas=[0.01, 0.001], max_iter=1).fit(x, time, event)
    assert not m.converged_ and m.lambda_index_ == 0
    with pytest.warns(ConvergenceWarning, match="did not converge in 1 iterations"):
        one = PenalizedFineGrayRegression(lambdas=[0.001], max_iter=1).fit(x, time, event)
    assert not one.converged_


def _order_case(kind):
    # An example: x0 is largest for every target event's subject (a
    # coefficient on its own has no finite minimizer), x1 is not, and at the
    # small lambda a finite point with x1 alone beats every divergent sequence.
    if kind == "mcp":
        n, top, failures, lam = 80, 48, 24, 0.285
        x = np.column_stack(
            [
                np.r_[np.full(top, 2.35), np.zeros(n - top)],
                np.r_[np.zeros(top), np.full(30, -200.0), 1.0, 1.0],
            ]
        )
        flat = 2.7 * lam**2 / 2
        lambdas, expected = [110.0, lam], 0.02410752
    else:
        n, top, failures, lam = 200, 188, 64, 0.089
        x = np.column_stack(
            [
                np.r_[np.full(top, 4.6), np.zeros(n - top)],
                np.r_[np.zeros(top), np.full(10, -2000.0), 0.01, 0.01],
            ]
        )
        flat = (3.7 + 1.0) * lam**2 / 2
        lambdas, expected = [1000.0, lam], 0.00296782
    event = np.r_[np.ones(failures, dtype=int), np.zeros(n - failures, dtype=int)]
    time = np.where(event == 1, 2.0, 4.0)
    # every target event at one time with everyone at risk, x0 largest for the
    # top subjects only: the loss tends to (failures / n) log(top) as b0 -> inf
    bound = failures / n * np.log(top) + flat
    return x, time, event, lam, lambdas, expected, bound


@pytest.mark.parametrize("kind", ["mcp", "scad"])
def test_separated_coordinate_mid_sweep_does_not_decide_the_fit(kind):
    """With x0 updated first its flat tail beats zero while x1 is still zero, and
    the whole lambda used to be reported as having no finite minimizer (NaN SE
    and BIC, not selected). Reversing the columns gave a converged fit. The
    check is now made at the fitted point, where x1 has moved."""
    x, time, event, lam, lambdas, expected, bound = _order_case(kind)
    fits = []
    for cols in ([0, 1], [1, 0]):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = PenalizedFineGrayRegression(
                penalty=kind, standardize=False, lambdas=lambdas, tol=1e-10, max_iter=2000
            ).fit(x[:, cols], time, event)
        assert m.converged_path_.all() and m.lambda_ == lam
        assert np.all(np.isfinite(m.bic_path_))
        coef = m.coef_[np.argsort(cols)]
        np.testing.assert_allclose(coef, [0.0, expected], atol=1e-7)
        assert m.se_[np.argsort(cols)][1] > 0.0
        fits.append((coef, m.bic_path_))
    np.testing.assert_allclose(fits[0][0], fits[1][0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(fits[0][1], fits[1][1], rtol=1e-12)
    # the fit is below every divergent sequence: a finite minimizer exists
    n, failures = len(time), int(event.sum())
    eta = x @ fits[0][0]
    loss = failures / n * (np.logaddexp.reduce(eta) - eta[0])
    b = fits[0][0][1]  # below lambda: MCP's lam b - b^2 / (2 gamma), SCAD's linear piece
    penalty = lam * b - b * b / (2 * 2.7) if kind == "mcp" else lam * b
    assert b < lam and loss + penalty < bound


def test_extreme_baseline_does_not_raise_on_overflow():
    """A risk set of subjects with very negative linear predictors makes the
    ordinary-scale baseline hazard overflow; the fit and predictions keep the
    log scale and do not raise under np.errstate(over="raise")."""
    rng = np.random.default_rng(32741)
    xs, ts, es, gs = [], [], [], []
    for block, level in enumerate([1120.0, -130.0, -1360.0]):
        for g in range(2):
            t = np.repeat(np.arange(1.0, 10.0), 4)
            e = np.tile([1, 1, 0, 2], 9)
            xs.extend(level + rng.normal(0.0, 0.55, t.size) + 0.55 * (e == 1))
            ts.extend(20 * block + t)
            es.extend(e)
            gs.extend(np.full(t.size, 2 * block + g))
    x, time, event, cg = np.array(xs)[:, None], np.array(ts), np.array(es), np.array(gs)
    rows = np.array([[1120.0], [-1360.0]])
    with np.errstate(over="raise"):
        fg = FineGrayRegression(gtol=1e-8, max_iter=100).fit(x, time, event, cengroup=cg)
        pfg = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.003], standardize=False).fit(
            x, time, event, cengroup=cg
        )
        assert np.isinf(fg._state.baseline_hazard_increments).any()  # the extreme case
        for model in (fg, pfg):
            cif = model.predict_cumulative_incidence(rows, times=[0.0, 5.0, 59.0])
            assert np.all((cif >= 0.0) & (cif <= 1.0)) and cif[0, 0] == 0.0
    assert fg.converged_ and fg.coef_[0] == pytest.approx(0.89338943, abs=1e-6)


@pytest.mark.parametrize("offset", [-600.0, -300.0])
def test_prediction_where_only_the_product_overflows(offset):
    """The cumulative baseline hazard (log about 658) and exp(x'b) for a new
    subject (log about 110) are each finite, but their product overflows: the
    prediction takes the log path and does not raise."""
    x, time, event = two_group_data()
    x = x[:, None] + offset
    with np.errstate(over="raise"):
        for model in fg_and_ridge():
            model.fit(x, time, event)
            high = model.predict_cumulative_incidence(np.array([[100.0]]), times=[1.0])
            low = model.predict_cumulative_incidence(np.array([[offset]]), times=[1.0])
            assert high[0, 0] == 1.0
            # x = offset: log Lambda_0(1) + eta = log(5/20) at beta = log 3, ridge close to it
            assert low[0, 0] == pytest.approx(0.2212, abs=2e-3)
    np.testing.assert_allclose(model.coef_, [np.log(3.0)], atol=2e-3)


@pytest.mark.parametrize("index", [0, 1], ids=["fine_gray", "ridge"])
def test_prediction_of_a_row_does_not_depend_on_the_batch(index):
    """A small cumulative hazard keeps its precision (-expm1), and the choice
    between the direct product and the log path is made entry by entry: x = -40
    alone used to give 0 and 2.06e-20 next to x = 1000."""
    x, time, event = two_group_data()
    m = fg_and_ridge()[index].fit(x[:, None], time, event)
    alone = m.predict_cumulative_incidence(np.array([[-40.0]]), times=[1.0])
    batch = m.predict_cumulative_incidence(np.array([[-40.0], [1000.0]]), times=[1.0])
    np.testing.assert_array_equal(alone[0], batch[0])
    expected = np.exp(m._state.baseline_log_cum_hazard[0] - 40.0 * m.coef_[0])  # about 2e-20
    assert alone[0, 0] == pytest.approx(expected, rel=1e-12) and batch[1, 0] == 1.0


@pytest.mark.parametrize("index", [0, 1], ids=["fine_gray", "ridge"])
def test_fit_and_prediction_do_not_depend_on_a_shift_of_x(index):
    """The partial likelihood does not change when x is shifted; the baseline
    hazard scales by exp(-b * shift). Shifts of +645, +700 and -700 used to
    overflow or divide by zero while building the baseline."""
    x, time, event = two_group_data()
    rows = np.array([[0.0], [1.0], [-40.0]])
    ref = fg_and_ridge()[index].fit(x[:, None], time, event)
    ref_cif = ref.predict_cumulative_incidence(rows, times=[0.5, 1.0, 2.0])
    for shift in (645.0, 700.0, -700.0):
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            m = fg_and_ridge()[index].fit((x + shift)[:, None], time, event)
            cif = m.predict_cumulative_incidence(rows + shift, times=[0.5, 1.0, 2.0])
        np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-10)
        np.testing.assert_allclose(cif, ref_cif, rtol=1e-9, atol=1e-12)


def test_cv_warns_when_a_valid_fold_cannot_score_some_lambdas():
    """Every full-data SCAD fit converges and both folds are valid, but one
    fold's training fit has no finite estimate below the largest lambda
    (separation there). Those lambdas have no CV deviance; this was silent."""
    rng = np.random.default_rng(207)
    n = 30
    X = rng.normal(size=(n, 2))
    time = rng.exponential(1, n).round(2) + 0.01
    event = rng.choice([0, 1, 2], n, p=[0.3, 0.5, 0.2])
    X[np.argsort(time)[: n // 3], 0] += 3  # early subjects have high x: near separation
    est = PenalizedFineGrayRegression(
        penalty="scad", lambdas=[0.3, 0.1, 0.03, 0.01, 0.003], cv=2, cv_random_state=207
    )
    with pytest.warns(UserWarning, match="at 4 of 5 lambdas the training fit of a valid fold"):
        est.fit(X, time, event)
    assert est.converged_path_.all() and est.cv_n_valid_folds_ == 2
    assert np.isfinite(est.cv_deviance_[0]) and np.isnan(est.cv_deviance_[1:]).all()
    assert est.lambda_min_ == 0.3


def test_a_competing_subject_with_zero_weight_does_not_move_the_centre():
    """A censoring stratum ends before the first target event, so its
    competing-event subject has IPCW weight 0 in every risk set. It still
    counted towards the centre; with its covariate at 1e10 the ridge
    coefficient converged to -0.0141 instead of -0.0380."""
    rng = np.random.default_rng(11)
    n = 40
    x = rng.normal(size=(n, 1))
    time = np.round(rng.uniform(2.0, 10.0, n), 1)
    event = rng.choice([0, 1, 1, 2], n)
    g = np.zeros(n, dtype=int)
    time[:2], event[:2], g[:2] = (0.5, 0.8), (2, 0), 1
    est = dict(penalty="ridge", lambdas=[0.05], standardize=False)
    ref = PenalizedFineGrayRegression(**est).fit(x, time, event, cengroup=g)
    x[0, 0] = 1e10
    m = PenalizedFineGrayRegression(**est).fit(x, time, event, cengroup=g)
    assert m.converged_
    np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-8)


@pytest.mark.parametrize("penalty", ["ridge", "lasso", "elasticnet"])
def test_separation_at_lambda_zero_is_not_selected(penalty):
    """At lambda = 0 there is no penalty, and every target event's subject has
    the largest covariate in its risk set: the likelihood keeps improving as
    the coefficient grows. Ridge, lasso and elastic net selected lambda = 0
    by BIC and CV with converged_ True, a coefficient of 12.8 and an SE of
    2.6e7, without a warning (MCP/SCAD found it)."""
    x = np.array([2, 2, 2, 2, -1, -1, -1, -1, -1.0])[:, None]
    time = [1, 2, 2, 4, 5, 6, 7, 8, 8]
    event = [1, 1, 0, 1, 2, 0, 2, 0, 0]
    kw = dict(penalty=penalty, lambdas=[0.08, 0.0], standardize=False, max_iter=500, tol=1e-9)
    for cv in (None, 3):
        with pytest.warns(ConvergenceWarning, match="no finite minimizer"):
            m = PenalizedFineGrayRegression(**kw, cv=cv, cv_random_state=16).fit(x, time, event)
        assert m.lambda_ == 0.08 and m.converged_
        assert not m.converged_path_[1] and np.isnan(m.bic_path_[1])
        assert np.isnan(m.se_path_[:, 1]).all()


def test_cv_and_predictions_do_not_depend_on_a_covariate_shift():
    """Shifting the covariates by constants (exactly, so X + c - c == X) does
    not change the model. Cross-validation scored and predict_cumulative_incidence
    used X @ coef_ on the scale of X, so a shift of (2**42, -2**43) moved the
    selected lambda from 0.048 to 0.105 and one of (2**49, -2**50) a CIF from
    0.2913 to 0.3240. Both now use X minus the centre of columns far from zero."""
    rng = np.random.default_rng(65537)
    time = np.r_[0.0, 0.0, np.repeat(np.arange(1.0, 15.0), 5), 0.0, 0.0, 2.0, 3.0]
    event = np.r_[1, 0, np.tile([1, 2, 1, 0, 0], 14), 2, 0, 0, 2]
    group = np.r_[7, 7, np.tile([10, 10, 7, 7, 7], 14), 91, 91, 91, 91]
    main = rng.integers(-6, 7, (70, 2)).astype(float) / 4
    main[event[2:72] == 1] += [1.5, -0.75]
    main[event[2:72] == 2, 1] -= 0.5
    x = np.vstack(
        ([2.75, -0.5], [-1.0, 1.25], main, [[0.25, -0.75], [-0.5, 0.5], [1.5, 0.0], [0.0, 0.75]])
    )
    kw = dict(penalty="ridge", standardize=False, tol=1e-10, max_iter=300)
    shift = np.array([2.0**42, -(2.0**43)])
    ref = PenalizedFineGrayRegression(
        **kw, lambdas=[0.5, 0.19, 0.105, 0.048, 0.025], cv=4, cv_random_state=26
    )
    m = clone(ref).fit(x + shift, time, event, cengroup=group)
    ref.fit(x, time, event, cengroup=group)
    np.testing.assert_allclose(m.cv_deviance_, ref.cv_deviance_, rtol=1e-12)
    assert m.lambda_min_ == ref.lambda_min_ == 0.048
    x[0, 0] = 3e6
    shift = np.array([2.0**49, -(2.0**50)])
    q = np.array([[0.0, 0.0], [1.5, -0.75], [-1.0, 2.0]])
    times = [0.5, 3.0, 8.0, 13.0]
    ref = PenalizedFineGrayRegression(**kw, lambdas=[0.075]).fit(x, time, event, cengroup=group)
    m = PenalizedFineGrayRegression(**kw, lambdas=[0.075]).fit(
        x + shift, time, event, cengroup=group
    )
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(m)).predict_cumulative_incidence(q + shift, times),
        ref.predict_cumulative_incidence(q, times),
        rtol=1e-10,
    )


def test_a_failed_refit_leaves_the_earlier_fit():
    """When cross-validation can score no lambda, fit raises. It had already
    set coef_path_, the CV results and the other path attributes, so they
    came from the failed fit while coef_ and converged_ were the earlier
    fit's."""
    x = np.array([0.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0])[:, None]
    t = np.arange(7.0)
    e = np.r_[1, np.zeros(6, dtype=int)]
    m = PenalizedFineGrayRegression(penalty="lasso", lambdas=[0.01], standardize=False)
    rng = np.random.default_rng(3)
    m.fit(rng.normal(size=(30, 1)), rng.exponential(1.0, 30), rng.choice([0, 1, 2], 30))
    before = {k: np.copy(v) for k, v in vars(m).items() if k.endswith("_")}
    m.set_params(lambdas=[0.01, 0.004], max_iter=1, tol=1e-10, cv=7, cv_random_state=13)
    with pytest.raises(ValueError, match="could not score any lambda"):
        m.fit(x, t, e)
    after = {k: v for k, v in vars(m).items() if k.endswith("_")}
    assert before.keys() == after.keys()
    for k, v in before.items():
        np.testing.assert_array_equal(after[k], v, err_msg=k)


def test_standardization_does_not_depend_on_a_covariate_shift():
    """standardize=True took the mean and standard deviation of X itself. A
    0/(1/512) column shifted by 2**42 (exactly) changed its standard deviation
    from 0.4496 to 0.5303 spacings, and so the ridge coefficient and CV
    deviance. Columns far from zero now have their median subtracted first."""
    rng = np.random.default_rng(2871)
    z = rng.binomial(1, 0.28, 96).astype(float)
    event = rng.choice([0, 1, 2], z.size, p=[0.2, 0.6, 0.2])
    time = np.round(rng.exponential(np.exp(-z)), 1)
    x = z[:, None] / 512
    kw = dict(penalty="ridge", lambdas=[0.08], cv=4, cv_random_state=16, tol=1e-10, max_iter=500)
    shift = 2.0**42
    assert np.array_equal((x + shift) - shift, x)
    ref = PenalizedFineGrayRegression(**kw).fit(x, time, event)
    m = PenalizedFineGrayRegression(**kw).fit(x + shift, time, event)
    np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-12)
    np.testing.assert_allclose(m.cv_deviance_, ref.cv_deviance_, rtol=1e-12)
    q = np.array([[0.0], [1 / 512]])
    np.testing.assert_allclose(
        m.predict_cumulative_incidence(q + shift, [0.1, 0.6, 2.0]),
        ref.predict_cumulative_incidence(q, [0.1, 0.6, 2.0]),
        rtol=1e-12,
    )


def test_a_refit_failing_on_a_warning_or_error_leaves_the_earlier_fit():
    """A refit that raised in cross-validation still replaced
    feature_names_in_, and one whose ConvergenceWarning was turned into an
    error left new coefficients with the old baseline (old CIF moved by 0.45).
    All fitted attributes, names included, are now set after the warnings."""
    rng = np.random.default_rng(48613)
    x = pd.DataFrame(rng.normal(size=(60, 1)), columns=["original"])
    t = rng.exponential(1.0, 60)
    e = np.resize([0, 1, 2, 1], 60)

    def state(m):
        return {k: pickle.dumps(v) for k, v in vars(m).items() if k.endswith("_") or k == "_state"}

    m = PenalizedFineGrayRegression(penalty="lasso", lambdas=[0.01], standardize=False)
    before = state(m.fit(x, t, e))
    m.set_params(lambdas=[0.01, 0.004], max_iter=1, tol=1e-10, cv=7, cv_random_state=13)
    new_x = pd.DataFrame({"replacement": [0.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="could not score any lambda"):
        m.fit(new_x, np.arange(7.0), [1, 0, 0, 0, 0, 0, 0])
    assert state(m) == before

    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[0.08, 0.0], standardize=False, tol=1e-9, max_iter=500
    ).fit(x.to_numpy(), t, e)
    before = state(m)
    xs = np.array([2.0, 2.0, 2.0, 2.0, -1.0, -1.0, -1.0, -1.0, -1.0])[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.raises(ConvergenceWarning):
            m.fit(xs, [1, 2, 2, 4, 5, 6, 7, 8, 8], [1, 1, 0, 1, 2, 0, 2, 0, 0])
    assert state(m) == before


def test_one_far_subject_does_not_switch_off_the_centring():
    """A subject censored before any event, at x = 2**57, inflated the column
    variance, so after an exact shift of 2**51 the column was not centred:
    CV selected 0.15 instead of 0.03 and a CIF moved from 0.1798 to 0.2000,
    all with converged_ True. FineGrayRegression and CauseSpecificCox lost
    convergence on the same data. The centring test now also uses the median
    absolute deviation, which one far value cannot move."""
    from comprisk import CauseSpecificCox

    x = np.array([2.0**57, 3, -4, -2, 4, 2, -4, 1, 0, 0])[:, None]
    t = [0, 1, 1, 2, 3, 3, 3, 4, 5, 6]
    e = [0, 1, 2, 0, 1, 0, 2, 1, 0, 1]
    kw = dict(penalty="ridge", standardize=False, tol=1e-9, max_iter=600)
    shift = 2.0**51
    assert np.array_equal((x + shift) - shift, x)
    fits = []
    for s in (0.0, shift):
        cv = PenalizedFineGrayRegression(**kw, lambdas=[0.15, 0.03, 0.007], cv=3, cv_random_state=5)
        fixed = PenalizedFineGrayRegression(**kw, lambdas=[0.01])
        fits.append(
            (
                cv.fit(x + s, t, e),
                fixed.fit(x + s, t, e).predict_cumulative_incidence([[s]], [4]).item(),
                FineGrayRegression().fit(x + s, t, e),
                CauseSpecificCox().fit(x + s, t, e),
            )
        )
    (cv0, cif0, fg0, cs0), (cv1, cif1, fg1, cs1) = fits
    assert cv1.converged_ and cv1.lambda_ == cv0.lambda_ == 0.03
    np.testing.assert_allclose(cv1.cv_deviance_, cv0.cv_deviance_, rtol=1e-10)
    np.testing.assert_allclose(cif1, cif0, rtol=1e-10)
    for a, b in ((fg0, fg1), (cs0, cs1)):
        assert b.converged_
        np.testing.assert_allclose(b.coef_, a.coef_, rtol=1e-8)


def test_subjects_outside_every_risk_set_do_not_move_the_centre():
    """Twelve subjects censored at time 0 enter no risk set. With their
    covariates at 2**57 + 32 j, the median-absolute-deviation test centred the
    column near them, the other subjects' integer differences vanished in the
    subtraction, FineGrayRegression and CauseSpecificCox reported a singular
    information matrix and ridge returned coefficient 0 (CIF 0.379 for 0.189)
    with converged_ True. The centre now comes from subjects in a risk set."""
    from comprisk import CauseSpecificCox

    main = np.array([3.0, -4.0, -2.0, 4.0, 2.0, -4.0, 1.0, 0.0, 0.0])
    t = np.r_[np.zeros(12), [1, 1, 2, 3, 3, 3, 4, 5, 6]]
    e = np.r_[np.zeros(12, int), [1, 2, 0, 1, 0, 2, 1, 0, 1]]
    results = []
    for extra in (np.zeros(12), 2.0**57 + 32.0 * np.arange(12)):
        x = np.r_[extra, main][:, None]
        pf = PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.01], standardize=False, max_iter=600, tol=1e-9
        ).fit(x, t, e)
        results.append(
            (
                FineGrayRegression().fit(x, t, e).coef_,
                CauseSpecificCox().fit(x, t, e).coef_,
                pf.coef_,
                pf.predict_cumulative_incidence([[0.0]], [4]).item(),
            )
        )
    for a, b in zip(*results, strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-8)


@pytest.mark.parametrize("robust_se", [True, False])
def test_subjects_outside_every_risk_set_do_not_move_the_stable_sums(robust_se):
    """The stable risk-set sums and the robust-SE residuals took their
    reference from every subject. With a target event at x = 1e5 (which forces
    the stable sums) and 26 subjects censored before any event at 2**57 + 32 j,
    FG and Cox reported a singular information matrix and ridge returned
    beta 148.5 with CIF 3e-65. Their reference now comes from subjects in a
    risk set, as for the centring."""
    from comprisk import CauseSpecificCox

    x0 = np.r_[100_000.0, np.ones(8), np.zeros(2), np.ones(2), np.zeros(8)]
    t = np.r_[np.zeros(26), 1.0, np.repeat([2.0, 3.0], 10)]
    e = np.r_[np.zeros(26, int), 1, np.ones(10, int), np.zeros(10, int)]
    results = []
    for extra in (np.zeros(26), 2.0**57 + 32.0 * np.arange(26)):
        x = np.r_[extra, x0][:, None]
        fg = FineGrayRegression(robust_se=robust_se, max_iter=200).fit(x, t, e)
        cs = CauseSpecificCox(max_iter=200).fit(x, t, e)
        pf = PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.01], max_iter=500, standardize=False
        ).fit(x, t, e)
        assert fg.converged_ and cs.converged_ and pf.converged_
        results.append(
            (
                fg.coef_,
                fg.se_,
                cs.coef_,
                cs.se_,
                pf.coef_,
                pf.predict_cumulative_incidence([[0.5]], [2]),
            )
        )
    for a, b in zip(*results, strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-8)


def test_cv_with_two_valid_folds_warns_that_the_se_rests_on_two_values():
    """One target event and cv=3: the fold holding it has no training events
    and is skipped; the CV standard error then comes from two folds."""
    rng = np.random.default_rng(4)
    n = 30
    X = rng.normal(size=(n, 2))
    time = rng.uniform(1, 10, n)
    event = rng.choice([0, 2], size=n)
    event[0] = 1
    est = PenalizedFineGrayRegression(lambdas=[0.3, 0.1], cv=3, cv_random_state=0)
    with pytest.warns(UserWarning, match="rests on two values"):
        est.fit(X, time, event)
    assert est.cv_n_valid_folds_ == 2


def test_closed_form_zero_above_the_bound_is_checked_on_the_objective():
    """Pre-release check: one binary covariate (90 of 100 exposed), 39 exposed and
    1 unexposed target events on day 1. Above the curvature bound the closed
    form returned 0, a stationary point of the quadratic approximation, while
    the unpenalized estimate log(13/3) on the penalty's flat part has a lower
    objective (cmprsk::crr gives the same estimate)."""
    x = np.repeat([1.0, 0.0], [90, 10])
    t = np.full(x.size, 2.0)
    e = np.resize([0, 2], x.size)
    rows = np.r_[np.arange(39), 90]
    t[rows], e[rows] = 1.0, 1
    m = PenalizedFineGrayRegression(penalty="mcp", lambdas=[0.101], tol=1e-10).fit(x[:, None], t, e)
    assert m.converged_path_[0]
    assert m.coef_[0] == pytest.approx(np.log(13 / 3), rel=1e-6)


def test_nonzero_closed_form_point_is_checked_before_convergence():
    """Pre-release check: 24 of 35 exposed, 13 exposed and 1 unexposed target
    events on day 2. The closed-form steps settled at 0.0195 (a stationary
    point of the local model, also in 0.11.0) while the unpenalized estimate
    1.785 on MCP's flat part has a lower objective; convergence now needs an
    exact sweep that moves no coefficient by more than tol."""
    x = np.repeat([1.0, 0.0], [24, 11])[:, None]
    t = np.full(35, 4.0)
    e = np.resize([2, 0], 35)
    rows = np.r_[np.arange(13), 24]
    t[rows], e[rows] = 2.0, 1
    m = PenalizedFineGrayRegression(penalty="mcp", lambdas=[0.209], tol=1e-9).fit(x, t, e)
    assert m.converged_path_[0]
    assert m.coef_[0] == pytest.approx(np.log(13 * 11 / 24), rel=1e-6)


def _collinear_pair():
    """16 subjects, one risk set of five target events; two covariates x and
    x + 2**-16 z, so the coefficients' sum a and 2**-16 times the second, b,
    are the well-conditioned effects. At lambda = 0 both are log 2 (tanh a =
    tanh b = 3/5); crr gives deviance 23.87099208."""
    x = np.repeat([1.0, 1.0, -1.0, -1.0], 4)
    z = np.repeat([1.0, -1.0, 1.0, -1.0], 4)
    event = np.isin(np.arange(16), [0, 1, 2, 4, 8]).astype(int)
    return np.column_stack([x, x + 2.0**-16 * z]), 2.0 - event, event


@pytest.mark.parametrize("kind", ["ridge", "lasso", "elasticnet", "mcp", "scad"])
def test_collinear_pair_converges_to_the_minimum(kind):
    """Coordinate steps move the nearly collinear pair only a little along its
    difference per sweep, and the relative change fell below tol there: from
    the ridge warm start at 0.05, lambda = 0 reported converged after seven
    sweeps at deviance 25.80 (b = 5e-6), with one group's risk 39% instead of
    18%. The joint step on the nonzero coefficients reaches the minimum."""
    X, time, event = _collinear_pair()
    m = PenalizedFineGrayRegression(penalty=kind, lambdas=[0.05, 0.0]).fit(X, time, event)
    assert m.converged_path_[1]
    np.testing.assert_allclose(m.deviance_path_[1], 23.870992081962665, rtol=1e-10)
    b = m.coef_path_[:, 1]
    np.testing.assert_allclose([b[0] + b[1], 2.0**-16 * b[1]], [np.log(2.0)] * 2, rtol=1e-4)
    ref = FineGrayRegression().fit(X, time, event)
    rows = X[::4]
    want = ref.predict_cumulative_incidence(rows, [1.0]).ravel()  # 0.551, 0.181, 0.181, 0.049
    m_at_0 = PenalizedFineGrayRegression(penalty=kind, lambdas=[0.0]).fit(X, time, event)
    assert m_at_0.converged_
    np.testing.assert_allclose(
        m_at_0.predict_cumulative_incidence(rows, [1.0]).ravel(), want, rtol=1e-4
    )


def test_collinear_pair_small_ridge_matches_an_independent_minimum():
    """lambda = 1e-10 alone: the independent minimum has b = 0.16041933. The
    coordinate steps stopped at b = 5e-6."""
    X, time, event = _collinear_pair()
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[1e-10]).fit(X, time, event)
    assert m.converged_
    np.testing.assert_allclose(2.0**-16 * m.coef_[1], 0.16041933, rtol=1e-6)


def test_collinear_pair_cross_validation_selects_the_minimum():
    """Rows repeated four times, three folds. With the training fits at their
    minima the CV deviances are 192.6039 and 186.0111 and lambda = 0 is
    selected; the stopped-short fits gave 192.86 at 0 and selected 0.05."""
    X, time, event = _collinear_pair()
    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[0.05, 0.0], cv=3, cv_random_state=1, n_jobs=1
    ).fit(np.tile(X, (4, 1)), np.tile(time, 4), np.tile(event, 4))
    np.testing.assert_allclose(m.cv_deviance_, [192.603879, 186.011122], rtol=1e-6)
    assert m.lambda_min_ == 0.0


def _factorial_cohort(sizes, counts, h, k):
    """Eight groups of a 2**3 factorial in (x, z, v), group g of size sizes[g]
    with its first counts[g] subjects target events (the rest competing, so
    one target risk set holds everyone); covariates x, x + h z, x + k v. The
    effects a = b1 + b2 + b3, b = h b2, c = k b3 are well-conditioned and the
    partial likelihood is separable in them."""
    from itertools import product

    u = np.repeat(np.array(list(product([1.0, -1.0], repeat=3))), sizes, axis=0)
    event = np.concatenate([np.arange(n) < c for n, c in zip(sizes, counts, strict=True)]).astype(
        int
    )
    x, z, v = u.T
    return np.column_stack([x, x + h * z, x + k * v]), 2.0 - event, event


def test_cancelling_coefficients_do_not_hide_a_remaining_move():
    """Two coefficients near +-25,000 cancel in the linear predictor. The
    joint step's move test, against the largest single effect, let a move of
    0.24 in the third effect pass as converged: deviance 140.577 instead of
    139.724, one group's risk 62.5% instead of 71.8%, with no warning (0.11.0
    reached max_iter and warned). The step's predicted decrease of the
    objective does not depend on how the coefficients share the fit. At
    lambda = 0: a = b = atanh(1/8), c = log(25) / 2 (crr agrees)."""
    X, time, event = _factorial_cohort([2, 50] * 4, [2, 3, 2, 2, 2, 2, 2, 1], 5e-6, 0.02)
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0]).fit(X, time, event)
    assert m.converged_
    np.testing.assert_allclose(m.deviance_path_[0], 139.723542019421, rtol=1e-8)
    b = m.coef_
    np.testing.assert_allclose(
        [b.sum(), 5e-6 * b[1], 0.02 * b[2]],
        [np.arctanh(0.125), np.arctanh(0.125), 0.5 * np.log(25.0)],
        rtol=1e-5,
    )


def test_cancelling_coefficients_cross_validation_selects_as_independent_folds():
    """Independently minimized training folds select lambda = 1e-11 (CV
    deviances 667.438 and 667.747); the cancellation above selected 0."""
    X, time, event = _factorial_cohort([18] * 8, [18, 1, 16, 0, 15, 0, 13, 1], 1e-5, 0.02)
    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[1e-11, 0.0], cv=3, cv_random_state=8, n_jobs=1
    ).fit(X, time, event)
    assert m.lambda_ == 1e-11


@pytest.mark.parametrize(
    "kind, lambdas, h",
    [("ridge", [0.0], 2.0**-26), ("ridge", [1e-17], 2.0**-26), ("lasso", [0.05, 0.0], 2.0**-25)],
)
def test_a_joint_check_that_cannot_be_made_is_not_convergence(kind, lambdas, h):
    """With the pair x, x + h z this close, the joint curvature at lambda = 0
    (or a ridge part of 1e-17) is not positive definite in float64, so the
    joint step cannot check the fit. It used to return as if it had: the fit
    was reported converged at deviance 25.39 to 25.80 (minimum 23.87), with
    no warning, where 0.11.0 warned. Now it is not converged, and says why."""
    X, time, event = _collinear_pair()
    z = (X[:, 1] - X[:, 0]) * 2.0**16
    X = np.column_stack([X[:, 0], X[:, 0] + h * z])
    if kind == "ridge" and lambdas[-1] > 0:
        # The positive ridge now has a joint solve. The resulting predictions
        # still suffer too much cancellation in double precision.
        with pytest.warns(ConvergenceWarning, match="resolve the differences"):
            m = PenalizedFineGrayRegression(penalty=kind, lambdas=lambdas).fit(X, time, event)
        assert not m.converged_
        assert np.isnan(m.bic_path_).all() and np.isnan(m.se_).all()
        return
    with pytest.warns(ConvergenceWarning, match="joint check"):
        m = PenalizedFineGrayRegression(penalty=kind, lambdas=lambdas).fit(X, time, event)
    assert not m.converged_path_[-1]
    assert m.deviance_path_[-1] > 23.870992081962665 + 0.1


def test_a_duplicated_column_is_not_reported_converged_at_lambda_zero():
    """A duplicated column: the coefficients are not identified at lambda = 0,
    and the joint curvature is singular. The fit stopped at deviance 25.80
    (the identified minimum is 23.87) and was reported converged."""
    X, time, event = _collinear_pair()
    X = np.column_stack([X[:, 0], X])
    with pytest.warns(ConvergenceWarning):
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.05, 0.0]).fit(X, time, event)
    assert not m.converged_path_[1]


@pytest.mark.parametrize("h, singular", [(2.0**-26, True), (2.0**-20, True), (2.0**-16, False)])
def test_standard_errors_at_the_rank_cutoff(h, singular):
    """Two columns agreeing to h at lambda = 0: the information along their
    difference is about h**2 on a unit diagonal. The pseudo-inverse dropped
    that direction and reported standard errors of 0.20 where the information
    gives 1 / (h sqrt(8)) = 2.4e7 (h = 2**-26). Within FineGrayRegression's
    rank cutoff (h = 2**-26, 2**-20) they are NaN, with a warning; above it
    (h = 2**-16) they are accurate."""
    x = np.repeat([1.0, 1.0, -1.0, -1.0], 4)
    z = np.repeat([1.0, -1.0, 1.0, -1.0], 4)
    event = np.isin(np.arange(16), [0, 1, 2, 4, 5, 6, 8, 12]).astype(int)
    X = np.column_stack([x, x + h * z])
    model = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0])
    if singular:
        with pytest.warns(UserWarning, match="standard errors are NaN"):
            m = model.fit(X, 2.0 - event, event)
        assert np.all(np.isnan(m.se_))
    else:
        m = model.fit(X, 2.0 - event, event)
        np.testing.assert_allclose(m.se_[1], 1.0 / (h * np.sqrt(8.0)), rtol=1e-4)


def _balanced_signs(k):
    """All sign patterns, four subjects per cell and one common risk set."""
    signs = np.indices((2,) * k).reshape(k, -1)
    x = np.repeat(2.0 * signs - 1.0, 4, axis=1)
    i = np.arange(x.shape[1])
    event = np.where((i % 4 == 0) | (i >= i.size - 4), 1, 2)
    return x, np.ones(i.size), event


@pytest.mark.parametrize("h", [2.0**-20, 2.0**-24])
def test_lasso_can_cross_zero_in_a_joint_move(h):
    """The optimum has signs (-,+,+). A step confined to the current
    signs used to stop with a gap of 0.51 on the deviance scale."""
    (u, v, w), time, event = _balanced_signs(3)
    a = 0.0013
    x = np.column_stack([u, w + a * u, u + h * v])
    lam = h / 100
    # In coordinates u,w,v the likelihood separates. The score for
    # coordinate t is 3 - 11*tanh(t). Include the L1 slope in that basis.
    effects = np.arctanh((3 + 32 * lam * np.array([1, -1 - a, -2 / h])) / 11)
    b = np.linalg.solve(np.array([[1, a, 1], [0, 1, 0], [0, 0, h]]), effects)
    assert np.array_equal(np.sign(b), [-1, 1, 1])
    eta = effects @ np.array([u, w, v])
    expected = 2 * (
        11 * np.logaddexp.reduce(eta) - eta[event == 1].sum() + 32 * lam * np.abs(b).sum()
    )
    m = PenalizedFineGrayRegression(penalty="lasso", lambdas=[lam], standardize=False).fit(
        x, time, event
    )
    assert m.converged_
    assert np.array_equal(np.sign(m.coef_), np.sign(b))
    actual = m.deviance_path_[0] + 64 * lam * np.abs(m.coef_).sum()
    assert actual == pytest.approx(expected, abs=1e-5)


def test_lasso_path_and_cold_start_agree_on_the_penalized_objective():
    rng = np.random.default_rng(11)
    x, z, w = rng.standard_normal((3, 40))
    eta = np.array([0.15, 0.6, 0.3]) @ np.stack([x, z, w])
    event = np.where(rng.random(40) < 1 / (1 + np.exp(-eta)), 1, 2)
    time = rng.permutation(np.arange(1, 41)) + rng.random(40) * 0.5
    design = np.column_stack([x, x + 1e-5 * z, w])
    path = PenalizedFineGrayRegression(
        penalty="lasso", n_lambda=12, lambda_min_ratio=1e-7, standardize=False
    ).fit(design, time, event)
    lam = path.lambdas_[9]
    cold = PenalizedFineGrayRegression(penalty="lasso", lambdas=[lam], standardize=False).fit(
        design, time, event
    )
    for m, j in [(path, 9), (cold, 0)]:
        assert m.converged_path_[j]
        objective = m.deviance_path_[j] + 80 * lam * np.abs(m.coef_path_[:, j]).sum()
        assert objective == pytest.approx(149.61382174, abs=1e-5)


def test_unresolved_joint_direction_is_excluded_from_bic():
    (u, v), time, event = _balanced_signs(2)
    x = np.column_stack([u, u + 2.0**-48 * v])
    with pytest.warns(ConvergenceWarning, match="joint check"):
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[2.0, 0.0], standardize=False).fit(
            x, time, event
        )
    np.testing.assert_array_equal(m.converged_path_, [True, False])
    assert m.lambda_ == 2.0


@pytest.mark.parametrize("scale,lam", [(3.0, 1e-10), (5.0, 1e-10), (5.0, 1e-9)])
def test_rank_one_ridge_standard_errors(scale, lam):
    (u, _), time, event = _balanced_signs(2)
    c = np.array([1.0, scale])
    x = u[:, None] * c
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[lam], standardize=False).fit(
        x, time, event
    )
    # I = q c c.T. The ridge term makes the inverse unique even though
    # the sampling variation is confined to the span of c.
    q = 7 / np.cosh(m.coef_ @ c) ** 2
    expected = np.sqrt(q) * c / (q * (c @ c) + len(u) * lam)
    np.testing.assert_allclose(m.se_, expected, rtol=1e-5)


@pytest.mark.parametrize("scale", [1.0, 2.0**32])
def test_ridge_standard_errors_preserve_a_small_independent_component(scale):
    (u, v), time, event = _balanced_signs(2)
    h = 2.0**-30
    lam = 1e-10
    x = np.column_stack([u, scale * (u + h * v)])
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[lam]).fit(x, time, event)
    b = m.coef_ * [1, scale]
    # In this balanced design u and v are independent even after
    # weighting. Evaluate the two contributions before squaring them.
    q = 7 / np.cosh(b.sum()) ** 2
    z = 7 / np.cosh(h * b[1]) ** 2
    r = len(u) * lam
    det = q * z * h * h + r * (2 * q + h * h * z + r)
    expected = (
        np.hypot(np.sqrt(q) * np.array([r + z * h * h, r]), np.sqrt(z) * h * np.array([-q, q + r]))
        / det
    )
    np.testing.assert_allclose(m.se_ * [1, scale], expected, rtol=1e-5)


def test_information_factor_with_ties_and_stratified_censoring():
    """Check the factor against a direct sum of centered risk-set rows."""
    from comprisk.penalized_fine_gray import _information_root

    rng = np.random.default_rng(42)
    time = rng.integers(1, 24, 112).astype(float)
    event = rng.integers(0, 3, len(time))
    x = rng.normal(size=(len(time), 3))
    beta = np.array([0.2, -0.4, 0.3])
    cg, et, ge, gs = ipcw(time, event, rng.integers(0, 3, len(time)))
    root = _information_root(x, beta, risk_sets(time, event, cg, et, ge, gs))
    expected = np.zeros((3, 3))
    for j, t in enumerate(et):
        w = (time >= t).astype(float)
        comp = (time < t) & (event == 2) & (gs > 0)
        w[comp] = ge[j, cg[comp]] / gs[comp]
        w *= np.exp(x @ beta)
        w /= w.sum()
        diff = x - w @ x
        expected += np.sum((time == t) & (event == 1)) * (diff.T * w) @ diff
    np.testing.assert_allclose(root.T @ root, expected, rtol=1e-12, atol=1e-12)


def test_duplicate_lasso_column_preserves_cv_candidates():
    """Adding a copy of x does not change the minimum L1 cost for its effect."""
    rng = np.random.default_rng(0)
    x, z = rng.standard_normal((2, 40))
    time = rng.exponential(1 / np.exp(0.9 * x + 0.5 * z))
    event = np.where(rng.random(40) < 0.6, 1, 2)
    opts = dict(penalty="lasso", standardize=False, cv=3, cv_random_state=0, n_jobs=1)
    base = PenalizedFineGrayRegression(n_lambda=10, **opts).fit(np.c_[x, z], time, event)
    dup = PenalizedFineGrayRegression(lambdas=base.lambdas_, **opts).fit(
        np.c_[x, x, z], time, event
    )
    assert np.all(dup.converged_path_)
    assert np.all(np.isfinite(dup.cv_deviance_))
    assert dup.lambda_min_ == base.lambda_min_
    np.testing.assert_allclose(dup.cv_deviance_, base.cv_deviance_, rtol=1e-4)


def test_wide_lasso_matches_exact_optimum():
    """With more columns than rows, the L1 minimum can still be identified.

    The L1 cost for the two identifiable effects is the sum of their
    magnitudes. Both gradients are 7*tanh(effect) - 3 before the penalty.
    """
    from decimal import Decimal, localcontext

    (u, v), time, event = _balanced_signs(2)
    x = np.tile(np.c_[u, v], (1, 12))
    lam = 1e-4
    m = PenalizedFineGrayRegression(penalty="lasso", lambdas=[lam], standardize=False).fit(
        x, time, event
    )
    with localcontext() as ctx:
        ctx.prec = 70
        target = (3 - len(x) * Decimal(lam)) / 7
        b = ((1 + target) / (1 - target)).ln() / 2
        cosh = (b.exp() + (-b).exp()) / 2
        minimum = 2 * (7 * (len(x) * cosh**2).ln() - 6 * b + 2 * len(x) * Decimal(lam) * b)
    assert m.converged_
    obj = m.deviance_path_[0] + 2 * len(x) * lam * np.abs(m.coef_).sum()
    assert abs(obj - float(minimum)) < 1e-5


@pytest.mark.parametrize("cv", [None, 2])
@pytest.mark.parametrize("power,unit", [(52, 0), (300, 0), (300, 300)])
def test_rounded_zero_score_cannot_certify_ridge(cv, power, unit):
    """A feasible contrast improves the loss, even if a float sum is zero."""
    from decimal import Decimal, localcontext

    h = 2.0**-power
    u = np.repeat([-1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0], 2)
    if power > 52:
        # Keep the contrast in the input floats even when an 80-digit
        # subtraction from a nonzero reference cannot resolve it.
        u[8:10] = u[14:16] = 0.0
    v = np.zeros(16)
    v[8:10] = [1, -1]
    x = np.ldexp(np.c_[u, u + h * v], unit)
    h = np.ldexp(h, unit)
    np.testing.assert_array_equal(x @ np.array([-1 / h, 1 / h]), v)
    event = np.tile([1, 2], 8)
    idx = np.arange(16)
    if cv:
        folds = np.arange(32) % 2
        np.random.default_rng(3).shuffle(folds)
        idx = np.empty(32, int)
        for k in (0, 1):
            idx[folds == k] = np.arange(16)
    lam = h * h / 100
    # At (-1/h, 1/h) the predictor is v exactly. Compare with zero on the
    # deviance scale, using the input floats as exact numbers.
    with localcontext() as ctx:
        ctx.prec = 80
        contrast = sum(Decimal(int(d)).exp() for d in v)
        gain = 2 * (1 - 8 * (contrast / 16).ln() - 16 * Decimal(lam) / Decimal(h) ** 2)
        assert gain > Decimal("0.62")
    with pytest.warns(ConvergenceWarning):
        m = PenalizedFineGrayRegression(
            penalty="ridge",
            lambdas=[lam, 0.0],
            standardize=False,
            cv=cv,
            cv_random_state=3,
            n_jobs=1,
        ).fit(x[idx], np.ones(len(idx)), event[idx])
    assert not m.converged_path_[0]
    if cv:
        assert not np.isfinite(m.cv_deviance_[0])


@pytest.mark.parametrize("power", [90, 108, 120, 250])
def test_ridge_tiny_data_component(power):
    """The early censor contributes to scaling, but not to the sole risk set."""
    s = 2.0**-power
    x = np.array([-s, -s, s, s, 2.5])[:, None]
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[s / 5]).fit(
        x, [1, 1, 1, 1, 0.5], [2, 2, 1, 2, 0]
    )
    a = s / np.cosh(s * m.coef_[0])
    assert m.se_[0] == pytest.approx(a / (a * a + s), rel=1e-8)


@pytest.mark.parametrize("scale", [32.0, 1e3, 1e4, 1e6])
def test_ridge_unequal_component_precision(scale):
    """The small component must be accurate relative to its own magnitude."""
    from decimal import Decimal, localcontext

    (u, _), time, event = _balanced_signs(2)
    lam = 1e-10
    m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[lam], standardize=False).fit(
        np.outer(u, [1.0, scale]), time, event
    )
    with localcontext() as ctx:
        ctx.prec = 80
        k = Decimal(scale)
        b = Decimal(float(m.coef_[0])) + k * Decimal(float(m.coef_[1]))
        q = Decimal(28) / (b.exp() + (-b).exp()) ** 2
        sd = q.sqrt() / (q * (1 + k * k) + len(u) * Decimal(lam))
    np.testing.assert_allclose(m.se_, float(sd) * np.array([1.0, scale]), rtol=1e-7, atol=0.0)


def test_tied_stratified_checks_against_explicit_risk_sets():
    """Enumerate every probability in the dual and the sandwich separately."""
    from comprisk import _penalized_precision
    from comprisk.penalized_fine_gray import _lasso_gap, _stable_risk_sets

    rng = np.random.default_rng(522)
    time = rng.integers(1, 12, 66).astype(float)
    event = rng.integers(0, 3, len(time))
    raw = rng.normal(size=(len(time), 3))
    scale = np.array([1.0, 2.0, 0.25])
    x = raw / scale
    beta = np.array([0.2, -0.4, 0.3])
    cg, et, ge, gs = ipcw(time, event, rng.integers(0, 3, len(time)))
    ctx = risk_sets(time, event, cg, et, ge, gs)
    eta = x @ beta
    stats = _stable_risk_sets(eta, x, ctx)
    info = np.zeros((3, 3))
    score = np.zeros(3)
    rows = []
    for j, t in enumerate(et):
        w = (time >= t).astype(float)
        past = (time < t) & (event == 2) & (gs > 0)
        w[past] = ge[j, cg[past]] / gs[past]
        w *= np.exp(eta)
        w /= w.sum()
        failures = (time == t) & (event == 1)
        d = failures.sum()
        score += (failures - d * w) @ x
        diff = x - w @ x
        info += d * (diff.T * w) @ diff
        rows.append((w, failures / d, d))
    a = 0.7
    lam = a * np.max(np.abs(score))
    expected = lam * np.abs(beta).sum() - a * (score @ beta)
    for q, observed, d in rows:
        mixed = a * q + (1 - a) * observed
        ix = q > 0
        expected += d * (mixed[ix] @ np.log(mixed[ix] / q[ix]))
    gap = _lasso_gap(ctx, stats, eta, beta, score, np.zeros(3), lam)
    assert gap == pytest.approx(expected, rel=1e-12)
    gradient, error, mass = _penalized_precision.gradient(
        raw, scale, beta, ctx, 0.0, failure_masses=True
    )
    high = -gradient
    np.testing.assert_allclose(high, score, rtol=1e-12)
    truth = np.concatenate([np.log(d * q[observed > 0]) for q, observed, d in rows])
    np.testing.assert_allclose(mass, truth, rtol=1e-12, atol=1e-14)
    checked = _lasso_gap(ctx, stats, eta, beta, high, error, lam, log_mass=mass)
    assert checked == pytest.approx(expected, rel=1e-12)
    correction = np.array([1.0, 0.2, 3.0])
    inverse = np.linalg.inv(info + np.diag(correction))
    sd = _penalized_precision.sandwich_sd(raw, scale, beta, ctx, correction)
    np.testing.assert_allclose(sd, np.sqrt(np.diag(inverse @ info @ inverse)), rtol=1e-12)


def test_balanced_zero_score_with_tiny_ridge_is_verified():
    """The score really is zero. A small penalty alone is no reason to reject."""
    (u, v), time, _ = _balanced_signs(2)
    x = np.c_[u, u + 2.0**-52 * v]
    event = np.tile([1, 2], 8)
    model = PenalizedFineGrayRegression(penalty="ridge", lambdas=[1e-34], standardize=False).fit(
        x, time, event
    )
    # At zero the information is 8 * [[1,1],[1,1+h*h]].
    h, r = 2.0**-52, 16e-34
    den = 64 * h * h + 8 * r * (2 + h * h) + r * r
    expected = np.sqrt(8) * np.hypot([8 * h * h + r, r], [-8 * h, (8 + r) * h]) / den
    np.testing.assert_allclose(model.se_, expected, rtol=1e-12)
    assert model.converged_
    np.testing.assert_array_equal(model.coef_, np.zeros(2))


@pytest.mark.parametrize("penalty", ["ridge", "elasticnet", "lasso"])
def test_joint_check_keeps_gradient_uncertainty_after_recomputation(monkeypatch, penalty):
    """Even a full-rank Newton check needs the recomputed gradient's error."""
    from comprisk import _penalized_precision

    (u, v), time, _ = _balanced_signs(2)
    x = np.c_[u, v]
    event = np.tile([1, 2], 8)
    lam = 1e-14 if penalty == "lasso" else 1e-34
    opts = dict(penalty=penalty, l1_ratio=0.5, lambdas=[lam], standardize=False)
    assert PenalizedFineGrayRegression(**opts).fit(x, time, event).converged_
    recompute = _penalized_precision.gradient

    def unresolved(*args, **kwargs):
        g, error, logs = recompute(*args, **kwargs)
        return g, np.ones_like(error), logs

    if penalty == "ridge":
        from decimal import Decimal

        from comprisk import _joint_ridge

        monkeypatch.setattr(_joint_ridge, "_residual_bound", lambda *args: Decimal(1))
    else:
        monkeypatch.setattr(_penalized_precision, "gradient", unresolved)
    with pytest.warns(ConvergenceWarning):
        fit = PenalizedFineGrayRegression(**opts).fit(x, time, event)
    assert not fit.converged_


def test_small_ridge_contrast_cannot_enter_cv_under_narrow_decimal_range():
    """The feasible coefficients (-1/h, 1/h) improve each fold's deviance."""
    from decimal import localcontext

    a, h = 2.0**-350, 2.0**-420
    x = np.array([[-a, -a], [a, a], [0, h], [0, -h]])
    event = np.array([1, 1, 1, 2])
    idx = [0, 1, 0, 2, 1, 3, 2, 3]
    # Each fold contains all four observations. The contrast changes the
    # predictors from all zeros to (0, 0, 1, -1), at penalty cost 0.04.
    assert 2 * (1 - 3 * np.log((1 + np.cosh(1)) / 2) - 0.04) > 0.47
    with localcontext() as dc, pytest.warns(ConvergenceWarning):
        dc.Emin = -20
        m = PenalizedFineGrayRegression(
            penalty="ridge",
            lambdas=[h * h / 100],
            standardize=False,
            cv=2,
            cv_random_state=0,
            n_jobs=1,
        ).fit(x[idx], np.ones(8), event[idx])
        assert dc.Emin == -20
    assert not m.converged_
    assert np.isnan(m.cv_deviance_[0]) and m.lambda_min_ is None


@pytest.mark.parametrize("trap", [False, True])
def test_sandwich_ignores_caller_decimal_context(trap):
    """Two tied events on orthogonal columns give information diag(2, 2*s**2)."""
    from decimal import ROUND_UP, Inexact, localcontext

    s = 2.0**-300
    lam = 2.0**-545
    x = np.array([[1, s], [-1, s], [1, -s], [-1, -s]])
    with localcontext() as dc:
        dc.Emin = -95
        if trap:
            dc.rounding = ROUND_UP
            dc.traps[Inexact] = True
        rounding = dc.rounding
        dc.clear_flags()
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[lam], standardize=False).fit(
            x, np.ones(4), [1, 2, 2, 1]
        )
        assert dc.Emin == -95 and dc.rounding == rounding and dc.traps[Inexact] == trap
        assert not any(dc.flags.values())
    assert m.converged_
    assert m.se_[1] == pytest.approx(np.sqrt(2) * s / (2 * s * s + 4 * lam), rel=1e-10)


@pytest.mark.parametrize("offset", [0.0, 2.0**38, -(2.0**48)])
def test_translation_preserves_ridge_cv_at_exact_minimum(offset):
    """All subjects fail together. The zero score and the ridge optimum are exact."""
    v = np.array([-1.0, -1.0, 1.0, 1.0]) + offset
    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[1e-100], cv=2, cv_random_state=1, n_jobs=1
    ).fit(np.c_[v, v], np.ones(4), np.ones(4, int))
    np.testing.assert_allclose(m.se_, [0.25, 0.25], rtol=1e-12)
    assert m.converged_ and m.lambda_min_ == 1e-100
    assert m.cv_deviance_[0] == pytest.approx(24 * np.log(2))


@pytest.mark.parametrize("shift", [0, 1, -1])
def test_sandwich_preserves_small_contrasts_in_any_row_order(shift):
    """Two remote rows have negligible mass. The others form a factorial design."""
    from itertools import product

    s = 1e-90
    x = np.array([[-4000, -1e100, 0], [-4000, -3000, -1], *product([1, -1], [1, -1], [s, -s])])
    event = np.array([2, 2, 1, 1, 1, 2, 1, 2, 2, 2])
    order = np.roll(np.arange(10), shift)
    m = PenalizedFineGrayRegression(
        penalty="mcp", l1_ratio=0.1, lambdas=[s], standardize=False
    ).fit(x[order], np.ones(10), event[order])
    assert m.converged_
    eta = x @ m.coef_
    assert eta[:2].max() < eta[2:].max() - 1000
    # In the flat part of MCP only the ridge correction 10 * 0.9 * s remains.
    info = 4 * (s / np.cosh(s * m.coef_[2])) ** 2
    assert m.se_[2] == pytest.approx(np.sqrt(info) / (info + 9 * s), rel=1e-9)


@pytest.mark.parametrize("slope", [1000.0, 1e7])
def test_sandwich_rejects_lost_information_in_a_varying_column(slope):
    """The final float or the Decimal risk weight can underflow."""
    from comprisk import _penalized_precision

    time = np.ones(4)
    event = np.array([1, 2, 2, 1])
    ctx = risk_sets(time, event, *ipcw(time, event))
    raw = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        _penalized_precision.sandwich_sd(raw, np.ones(2), np.array([slope, 0.0]), ctx, np.ones(2))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "k,h,lam", [(1e4, 0.0, 1e-10), (1e6, 2.0**-20, 1e-8), (1e6, 0.0, 2.5e5), (1e6, 0.0625, 0.01)]
)
def test_ridge_allocation_in_a_weak_direction(k, h, lam, reverse):
    """Resolve the two slopes even if only their sum matters to the loss."""
    (u, v), time, _ = _balanced_signs(2)
    event = np.where(np.arange(16) % 4 < np.where(u > 0, 3, 1), 1, 2)
    x = np.c_[u, k * u + h * v]
    order = [1, 0] if reverse else [0, 1]
    m = PenalizedFineGrayRegression(penalty="ridge", standardize=False, lambdas=[lam]).fit(
        x[::-1, order], time, event[::-1]
    )
    assert m.converged_
    a, b = m.coef_[order]
    # Conditional optimum at fixed s = a + k*b, from the two score equations.
    s = a + k * b
    expected = (s + k * h * np.tanh(h * b) / (2 * lam)) / (1 + k * k)
    assert 8 * np.tanh(s) - 4 + 16 * lam * a == pytest.approx(0, abs=1e-6)
    assert a == pytest.approx(expected, rel=1e-6, abs=0)
    assert m.bic_path_[0] == pytest.approx(m.deviance_path_[0] + 2 * np.log(16))
    # On a new row that lacks the second covariate, prediction uses a alone.
    assert m.predict(np.eye(2)[:, order])[0] == pytest.approx(expected, rel=1e-6, abs=0)


def test_ridge_allocation_across_three_columns_and_cv():
    """Exact allocation in the span of three columns, for every positive lambda."""
    (u, _), time, event = _balanced_signs(2)
    k = np.array([1.0, 1e4, -7.0])
    x = np.outer(u, k)
    m = PenalizedFineGrayRegression(
        penalty="ridge", standardize=False, lambdas=[1e-6, 1e-10], cv=2, cv_random_state=9, n_jobs=1
    ).fit(x, time, event)
    assert m.converged_path_.all() and np.isfinite(m.cv_deviance_).all()
    s = k @ m.coef_path_
    np.testing.assert_allclose(m.coef_path_, np.outer(k, s) / (k @ k), rtol=1e-6, atol=0)


def test_ridge_allocation_failure_excludes_selection_and_inference(monkeypatch):
    from comprisk import _joint_ridge

    def fail(*args):
        raise ArithmeticError

    monkeypatch.setattr(_joint_ridge.Ridge, "precise", fail)
    (u, _), time, event = _balanced_signs(2)
    with pytest.warns(ConvergenceWarning, match="joint check"):
        m = PenalizedFineGrayRegression(penalty="ridge", standardize=False, lambdas=[1e-10]).fit(
            np.c_[u, 1e4 * u], time, event
        )
    assert not m.converged_
    assert np.isnan(m.se_).all() and np.isnan(m.bic_path_).all()


def test_ridge_allocation_cv_changes_the_direction_seen_on_held_out_rows():
    """Within either fold s = a + k*b, but on the other fold it is k*a + b."""
    k = 1e6
    folds = np.arange(32) % 2
    np.random.default_rng(11).shuffle(folds)
    x = np.empty((32, 2))
    time = np.empty(32)
    event = np.empty(32, int)
    for j in (0, 1):
        x[folds == j] = np.outer(np.repeat([-1.0, 1.0], 8), [1, k] if j == 0 else [k, 1])
        time[folds == j] = np.tile([1, 2, 3, 4], 4)
        event[folds == j] = [1, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 1, 2, 1, 1, 1]
    m = PenalizedFineGrayRegression(
        penalty="ridge", standardize=False, lambdas=[1e-10], cv=2, cv_random_state=11, n_jobs=1
    ).fit(x, time, event)
    # Solve the univariate score with penalty lambda/(1+k^2), then sum
    # the full minus training log partial likelihood with held-out effect
    # 2*k*s/(1+k^2). Competing events stay at risk with unit weight.
    assert m.cv_deviance_[0] == pytest.approx(126.57566941827, abs=1e-8)


@pytest.mark.parametrize("reverse", [False, True])
def test_ridge_allocation_from_a_larger_penalty(reverse):
    """Both starts must recover the same allocation in a weak direction."""
    (u, v), time, _ = _balanced_signs(2)
    event = np.where(np.arange(16) % 4 < np.where(u > 0, 3, 1), 1, 2)
    x = np.c_[u, 1e4 * u + 0.0625 * v]
    if reverse:
        x = x[:, ::-1]
    cold = PenalizedFineGrayRegression(penalty="ridge", standardize=False, lambdas=[1e-10]).fit(
        x, time, event
    )
    warm = PenalizedFineGrayRegression(
        penalty="ridge", standardize=False, lambdas=[1e-4, 1e-10]
    ).fit(x, time, event)
    assert cold.converged_ and warm.converged_path_.all()
    assert warm.lambda_ == cold.lambda_
    np.testing.assert_allclose(warm.coef_, cold.coef_, rtol=1e-4, atol=0)


@pytest.mark.parametrize(
    "k,h,lam,reverse", [(1e4, 0, 1e-6, True), (1e4, 0, 1e-12, False), (1e6, 0.0625, 1e-6, True)]
)
def test_ridge_allocation_at_tight_tolerance(k, h, lam, reverse):
    """Rounding in a coordinate sweep can move a small, accurate slope."""
    (u, v), time, _ = _balanced_signs(2)
    event = np.where(np.arange(16) % 4 < np.where(u > 0, 3, 1), 1, 2)
    x = np.c_[u, k * u + h * v]
    order = [1, 0] if reverse else [0, 1]
    m = PenalizedFineGrayRegression(
        penalty="ridge", standardize=False, lambdas=[lam], tol=1e-8
    ).fit(x[:, order], time, event)
    assert m.converged_
    a, b = m.coef_[order]
    s = a + k * b
    assert s == pytest.approx(np.arctanh(0.5), rel=1e-8)
    expected = (s + k * h * np.tanh(h * b) / (2 * lam)) / (1 + k * k)
    assert a == pytest.approx(expected, rel=1e-6, abs=0)


@pytest.mark.parametrize("standardize", [False, True])
def test_ridge_allocation_small_change_in_se_units(standardize):
    """An error small relative to the SE can exceed the relative tolerance."""
    (u, v), time, _ = _balanced_signs(2)
    event = np.where(np.arange(16) % 4 < np.where(u > 0, 3, 1), 1, 2)
    x = np.c_[10 * u + v / 16, u]
    m = PenalizedFineGrayRegression(
        penalty="ridge", standardize=standardize, lambdas=[1e-8], tol=1e-8
    ).fit(x, time, event)
    assert m.converged_
    b, a = m.coef_
    # Solve the two score equations in the coordinates s = a + 10*b and b.
    assert 8 * np.tanh(a + 10 * b) - 4 + 16e-8 * a == pytest.approx(0, abs=1e-12)
    scale2 = 100 + 1 / 256 if standardize else 1
    assert 0.5 * np.tanh(b / 16) + 16e-8 * (scale2 * b - 10 * a) == pytest.approx(0, abs=1e-12)
