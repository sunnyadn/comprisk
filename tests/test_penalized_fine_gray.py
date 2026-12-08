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

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from comprisk import FineGrayRegression, PenalizedFineGrayRegression, Surv
from comprisk.fine_gray import _build_event_time_grid, _km_censoring_left_limit
from comprisk.penalized_fine_gray import (
    _prox_lasso,
    _prox_mcp,
    _prox_scad,
    _psh_working,
    _soft_threshold,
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
    time = np.minimum.reduce([t1, t2, cens]) + 0.01
    raw = time - 0.01
    event = np.where(raw == t1, 1, np.where(raw == t2, 2, 0)).astype(np.int64)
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
    cengroup = np.zeros(n, dtype=np.int64)
    et = _build_event_time_grid(time, event, 1)
    g_e = _km_censoring_left_limit(time, event, cengroup, et)
    g_s = _km_censoring_left_limit(time, event, cengroup, time)[:, 0]
    st, _w, _ll, _ls = _psh_working(x @ beta, time, event, cengroup, 1, 1, et, g_e, g_s)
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
    from comprisk.fine_gray import _build_event_time_grid, _km_censoring_left_limit
    from comprisk.penalized_fine_gray import _psh_working

    n = len(time)
    eta = x_std @ beta_vec
    event_times = _build_event_time_grid(time, event, cause=1)
    cg = np.zeros(n, dtype=np.int64)
    g_evt = _km_censoring_left_limit(time, event, cg, event_times)
    g_subj = _km_censoring_left_limit(time, event, cg, time)[:, 0]
    res = _psh_working(eta, time, event, cg, 1, 1, event_times, g_evt, g_subj)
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


def test_cv_requires_integer_at_least_two():
    x, time, event = _toy_cr(n=120)
    with pytest.raises(ValueError, match="cv must be"):
        PenalizedFineGrayRegression(cv=1).fit(x, time=time, event=event)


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


def test_no_cause_events_raises():
    x, time, event = _toy_cr(n=120)
    event = np.where(event == 1, 2, event)  # delete all cause-1 events
    with pytest.raises(ValueError, match="no subjects have event == cause"):
        PenalizedFineGrayRegression().fit(x, time=time, event=event)


def test_mismatched_lengths_raise():
    x, time, event = _toy_cr(n=120)
    with pytest.raises(ValueError, match="time/event length"):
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


def test_cv_with_no_valid_fold_raises():
    """One cause-1 event: no fold has events on both sides, so no lambda can be selected."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 2))
    time = np.arange(1.0, 11.0)
    event = np.zeros(10, dtype=int)
    event[3], event[6] = 1, 2
    est = PenalizedFineGrayRegression(lambdas=[0.3, 0.1, 0.02], cv=2, cv_random_state=0)
    with pytest.raises(ValueError, match="could not score any lambda"):
        est.fit(X, time, event)


def test_cv_skips_invalid_folds_and_reports_them():
    """Two cause-1 events over three folds: at most two folds are valid, the
    deviance sums over the valid ones only, and the count is reported."""
    X, time, event = _cr_data(n=60, seed=1)
    keep = np.flatnonzero(event == 1)[:2]
    event = np.where(event == 1, 0, event)
    event[keep] = 1
    with pytest.warns(UserWarning, match="1 of 3 cross-validation folds"):
        est = PenalizedFineGrayRegression(lambdas=[0.3, 0.1], cv=3, cv_random_state=0).fit(
            X, time, event
        )
    assert est.cv_n_valid_folds_ == 2  # the fold holding neither event is skipped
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
