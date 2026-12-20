"""Tests for ``comprisk.FineGrayRegression``.

The cmprsk-parity tests load reference fits from ``tests/fixtures/`` that
were produced by ``tests/cross_check_cmprsk.R``. Re-generate via::

    Rscript tests/cross_check_cmprsk.R
"""

from __future__ import annotations

import json
import pickle
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from comprisk import CauseSpecificCox, FineGrayRegression, PenalizedFineGrayRegression, Surv, load
from tests._fg_data import (
    TWO_GROUP_CIF,
    dominant_subject_data,
    far_apart_data,
    fg_and_ridge,
    ipcw,
    oracle_loglik,
    risk_sets,
    two_group_data,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_fixture(name: str, cov_cols: list[str], event_col: str = "event"):
    df = pd.read_csv(FIXTURES_DIR / f"cmprsk_{name}_data.csv")
    fit_df = pd.read_csv(FIXTURES_DIR / f"cmprsk_{name}_fit.csv")
    coef_df = fit_df[~fit_df.feature.str.startswith("__")].set_index("feature")
    time = df["time"].to_numpy(dtype=float)
    event = df[event_col].to_numpy(dtype=int)
    X = df[cov_cols].to_numpy(dtype=float)
    cmprsk_ll = float(fit_df.loc[fit_df.feature == "__loglik__", "coef"].iloc[0])
    return X, time, event, coef_df, cmprsk_ll


@pytest.mark.parametrize(
    ("name", "cov_cols", "event_col"),
    [
        ("synth", ["x1", "x2", "x3"], "event"),
        ("pbc", ["age", "edema", "bili", "albumin", "protime", "stage"], "event"),
        ("follic", ["age", "hgb", "clinstg", "ch"], "status"),
    ],
)
def test_coef_matches_cmprsk_to_1e_6(name, cov_cols, event_col):
    """β̂ must match cmprsk to 1e-3 (SUN-45 acceptance); we observe 1e-6."""
    X, time, event, coef_df, cmprsk_ll = _load_fixture(name, cov_cols, event_col)
    fg = FineGrayRegression().fit(X, time=time, event=event)
    cmprsk_coef = np.asarray([coef_df.loc[c, "coef"] for c in cov_cols])
    assert np.allclose(fg.coef_, cmprsk_coef, atol=1e-6), (
        f"{name}: cmprsk={cmprsk_coef}, comprisk={fg.coef_}"
    )
    # Log-likelihood agreement is also bit-identical in practice.
    assert abs(fg.log_likelihood_ - cmprsk_ll) < 1e-6


@pytest.mark.parametrize(
    ("name", "cov_cols", "event_col"),
    [
        ("synth", ["x1", "x2", "x3"], "event"),
        ("pbc", ["age", "edema", "bili", "albumin", "protime", "stage"], "event"),
        ("follic", ["age", "hgb", "clinstg", "ch"], "status"),
    ],
)
def test_robust_se_matches_cmprsk(name, cov_cols, event_col):
    """The robust SE is Fine & Gray's (1999) sandwich, the one cmprsk::crr reports,
    including the term for the estimated censoring weights. 0.11.0 left that term
    out (the coxph-on-finegray variance) and agreed only to about 1e-3."""
    X, time, event, coef_df, _ = _load_fixture(name, cov_cols, event_col)
    fg = FineGrayRegression(robust_se=True).fit(X, time=time, event=event)
    cmprsk_se = np.asarray([coef_df.loc[c, "se"] for c in cov_cols])
    np.testing.assert_allclose(fg.se_, cmprsk_se, rtol=1e-9)


# pyOpenSci #340, round 3: ten subjects, three censored. cmprsk 2.2-12:
#   d <- read.csv("fixture.csv")  # the rows below
#   fit <- crr(d$time, d$event, as.matrix(d[c("x1", "x2")]), gtol = 1e-10, maxiter = 100)
#   sqrt(diag(fit$var)); fit$var[1, 2]
# The control changes the censored subjects (code 0) into competing events.
_TEN = np.array(
    [
        [1, 1, 2, 0],
        [2, 2, -1, 2],
        [3, 0, 0, -1],
        [4, 1, 1, -1],
        [5, 0, -2, 0],
        [6, 1, 0, 1],
        [7, 2, 2, -2],
        [8, 1, -1, 1],
        [9, 0, 0, 2],
        [10, 1, 1, 0],
    ],
    dtype=float,
)


@pytest.mark.parametrize(
    ("no_censoring", "se", "cov12"),
    [
        (False, [0.727307472059292, 0.546093576733037], 0.32863174449513),
        (True, [0.567046109810876, 0.418157814155864], 0.165429200862862),
    ],
)
def test_robust_se_matches_cmprsk_with_and_without_censoring(no_censoring, se, cov12):
    time, event, X = _TEN[:, 0], _TEN[:, 1].astype(int), _TEN[:, 2:]
    if no_censoring:
        event = np.where(event == 0, 2, event)
    fg = FineGrayRegression(robust_se=True, gtol=1e-10, max_iter=100).fit(X, time, event)
    np.testing.assert_allclose(fg.se_, se, rtol=1e-10)
    assert fg.var_[0, 1] == pytest.approx(cov12, rel=1e-10)


def _weighted_fg_score(eps, X, time, event, cg, beta):
    """Fine-Gray score with subject weights ``eps``, the censoring survival of each
    stratum taken as exp(-weighted Nelson-Aalen), by direct risk-set sums."""

    def g_before(k, t):
        m = cg == k
        lam = 0.0
        for u in np.unique(time[m & (event == 0)]):
            if u < t:
                lam += eps[m & (time == u) & (event == 0)].sum() / eps[m & (time >= u)].sum()
        return np.exp(-lam)

    r = np.exp(X @ beta)
    score = np.zeros(X.shape[1])
    for i in np.flatnonzero(event == 1):
        w = (time >= time[i]).astype(float)
        for j in np.flatnonzero((time < time[i]) & (event == 2)):
            w[j] = g_before(cg[j], time[i]) / g_before(cg[j], time[j])
        w *= eps * r
        score += eps[i] * (X[i] - w @ X / w.sum())
    return score


def test_score_residuals_are_the_derivative_of_the_score():
    """Each subject's score residual (eta_i + psi_i) is the derivative of the
    weighted score with respect to that subject's weight, through the risk sets
    and through the estimated censoring survival, with two censoring strata.
    crr's psi sums over the events of the subject's stratum only, which differs
    from this derivative when there are several strata. (Where a censoring time
    ties with an event time, psi follows crr's convention instead of the exact
    derivative, so the times here are distinct.)"""
    from comprisk.fine_gray import _score_residuals

    rng = np.random.default_rng(5)
    n = 18
    X = rng.normal(size=(n, 2))
    time = rng.permutation(np.arange(1.0, n + 1))
    event = rng.integers(0, 3, n)
    event[:3] = [1, 0, 2]
    cg = rng.integers(0, 2, n)
    beta = np.array([0.4, -0.3])
    event_times = np.unique(time[event == 1])
    ones = np.ones(n)

    def g_na(k, t):
        m = cg == k
        lam = sum(
            np.sum(m & (time == u) & (event == 0)) / np.sum(m & (time >= u))
            for u in np.unique(time[m & (event == 0)])
            if u < t
        )
        return np.exp(-lam)

    g_e = np.array([[g_na(k, t) for k in (0, 1)] for t in event_times])
    g_s = np.array([g_na(cg[i], time[i]) for i in range(n)])
    U = _score_residuals(beta, X, risk_sets(time, event, cg, event_times, g_e, g_s))

    h = 1e-6
    numeric = np.zeros_like(U)
    for m in range(n):
        up, down = ones.copy(), ones.copy()
        up[m] += h
        down[m] -= h
        numeric[m] = (
            _weighted_fg_score(up, X, time, event, cg, beta)
            - _weighted_fg_score(down, X, time, event, cg, beta)
        ) / (2 * h)
    np.testing.assert_allclose(U, numeric, atol=1e-8)


def test_surv_y_input_equivalent_to_legacy():
    rng = np.random.default_rng(7)
    n = 300
    X = rng.normal(size=(n, 4))
    time = rng.exponential(1.0, size=n) + 0.1
    event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])

    fg_legacy = FineGrayRegression().fit(X, time=time, event=event)
    y = Surv.from_arrays(event=event, time=time)
    fg_y = FineGrayRegression().fit(X, y)
    np.testing.assert_allclose(fg_legacy.coef_, fg_y.coef_, atol=1e-12)


def test_predict_returns_linear_predictor():
    rng = np.random.default_rng(0)
    n = 100
    X = rng.normal(size=(n, 3))
    time = rng.exponential(1.0, size=n) + 0.1
    event = rng.choice([0, 1, 2], size=n, p=[0.4, 0.4, 0.2])
    fg = FineGrayRegression().fit(X, time=time, event=event)
    eta = fg.predict(X)
    np.testing.assert_allclose(eta, X @ fg.coef_, atol=1e-15)


def test_predict_cumulative_incidence_shape_and_bounds():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 3))
    time = rng.exponential(1.0, size=n) + 0.1
    event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
    fg = FineGrayRegression().fit(X, time=time, event=event)

    F_default = fg.predict_cumulative_incidence(X[:5])
    assert F_default.shape == (5, fg._state.baseline_times.shape[0])
    assert np.all((F_default >= 0) & (F_default <= 1))
    assert np.all(np.diff(F_default, axis=1) >= -1e-12), "F(t|x) should be non-decreasing"

    times = np.linspace(0.1, time.max(), 20)
    F_grid = fg.predict_cumulative_incidence(X[:5], times=times)
    assert F_grid.shape == (5, 20)
    assert np.all((F_grid >= 0) & (F_grid <= 1))


def test_no_cause_events_raises():
    rng = np.random.default_rng(0)
    n = 100
    X = rng.normal(size=(n, 2))
    time = rng.exponential(1.0, size=n) + 0.1
    # All censored or competing-cause -- no cause-1 events.
    event = rng.choice([0, 2], size=n, p=[0.6, 0.4])
    with pytest.raises(ValueError, match="cause"):
        FineGrayRegression(cause=1).fit(X, time=time, event=event)


def test_mismatched_lengths_raises():
    X = np.zeros((10, 3))
    with pytest.raises(ValueError, match="length"):
        FineGrayRegression().fit(X, time=np.zeros(11), event=np.zeros(10))


def test_cause_kwarg_selects_other_event():
    """`cause=2` should fit Fine-Gray on the competing event as cause-of-interest."""
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, 2))
    time = rng.exponential(1.0, size=n) + 0.1
    event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.4, 0.3])
    fg1 = FineGrayRegression(cause=1).fit(X, time=time, event=event)
    fg2 = FineGrayRegression(cause=2).fit(X, time=time, event=event)
    # Distinct fits when both causes have events.
    assert not np.allclose(fg1.coef_, fg2.coef_)


def test_n_iter_within_default_cap():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 3))
    time = rng.exponential(1.0, size=n) + 0.1
    event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
    fg = FineGrayRegression(max_iter=10).fit(X, time=time, event=event)
    assert fg.n_iter_ <= 10
    assert fg.converged_


def test_cengroup_path_runs():
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 3))
    time = rng.exponential(1.0, size=n) + 0.1
    event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.5, 0.2])
    cg = rng.choice([0, 1], size=n)
    fg = FineGrayRegression().fit(X, time=time, event=event, cengroup=cg)
    fg_no_cg = FineGrayRegression().fit(X, time=time, event=event)
    # Different cengroup yields different fit (KM-of-censoring per stratum).
    assert not np.allclose(fg.coef_, fg_no_cg.coef_, atol=1e-8)


def _cengroup_data():
    """The crr cengroup cross-check data: (frame, X, time, status)."""
    d = pd.read_csv(FIXTURES_DIR / "crr_cengroup_data.csv")
    return d, d[["x1", "x2", "x3"]].to_numpy(), d["time"].to_numpy(), d["status"].to_numpy()


def test_cengroup_matches_crr_beyond_a_strata_follow_up():
    """Stratified censoring with cause-2 events after another stratum's last
    observed time: the censoring survival there is 0, as in cmprsk::crr
    (pyOpenSci review #340 audit). Reference: tests/cross_check_crr_cengroup.R."""
    d, X, t, e = _cengroup_data()
    ref = pd.read_csv(FIXTURES_DIR / "crr_cengroup_ref.csv")
    fg = FineGrayRegression(cause=2).fit(X, t, e, cengroup=d["cg"].to_numpy())
    # the reference is crr run to gtol = 1e-10, so both stop at the root
    np.testing.assert_allclose(fg.coef_, ref.loc[ref.kind == "coef", "value"], rtol=0, atol=1e-10)
    crr_ll = ref.loc[ref.kind == "loglik", "value"].item()
    assert fg.log_likelihood_ == pytest.approx(crr_ll, abs=1e-9)
    times = ref.loc[ref.kind == "time", "value"].to_numpy()
    cif = fg.predict_cumulative_incidence(X[:5], times=times)
    np.testing.assert_allclose(
        cif, ref.loc[ref.kind == "cif", "value"].to_numpy().reshape(-1, 5).T, rtol=0, atol=1e-10
    )
    # With two censoring strata crr's censoring term covers only the events of
    # the subject's own stratum (see test_score_residuals_are_the_derivative_of_
    # _the_score); comprisk's covers all of them. The robust SEs differ by < 0.1%.
    robust = FineGrayRegression(cause=2, robust_se=True).fit(X, t, e, cengroup=d["cg"].to_numpy())
    crr_se = ref.loc[ref.kind == "se", "value"].to_numpy()
    np.testing.assert_allclose(robust.se_, crr_se, rtol=1e-3)
    assert not np.allclose(robust.se_, crr_se, rtol=1e-6)


def test_cengroup_labels_need_not_be_integers():
    d, X, t, e = _cengroup_data()
    as_int = FineGrayRegression(cause=2).fit(X, t, e, cengroup=d["cg"].to_numpy())
    as_float = FineGrayRegression(cause=2).fit(X, t, e, cengroup=d["cg"].to_numpy() + 0.5)
    as_str = FineGrayRegression(cause=2).fit(X, t, e, cengroup=d["cg"].astype(str).to_numpy())
    np.testing.assert_array_equal(as_float.coef_, as_int.coef_)
    np.testing.assert_array_equal(as_str.coef_, as_int.coef_)


@pytest.mark.parametrize("estimator", ["fg", "pfg"])
def test_cause_coded_zero_with_nonzero_cencode(estimator):
    """Censoring coded 5 and the cause of interest coded 0: the fit equals the
    one on the usual coding (censoring 0, cause 1), and cause == cencode is an
    error (pyOpenSci review #340 audit)."""
    _, X, t, e = _cengroup_data()
    usual = np.where(e == 2, 1, np.where(e == 0, 0, 2))  # cause of interest 1, censoring 0
    recoded = np.where(usual == 1, 0, np.where(usual == 0, 5, 2))  # cause 0, censoring 5
    cls = FineGrayRegression if estimator == "fg" else PenalizedFineGrayRegression
    kw = {} if estimator == "fg" else {"lambdas": [0.05]}
    a = cls(cause=1, **kw).fit(X, t, usual)
    b = cls(cause=0, cencode=5, **kw).fit(X, t, recoded)
    np.testing.assert_allclose(b.coef_, a.coef_, atol=1e-12)
    assert b.score(X, t, recoded) == pytest.approx(a.score(X, t, usual), abs=1e-12)
    with pytest.raises(ValueError, match="must differ"):
        cls(cause=5, cencode=5, **kw).fit(X, t, recoded)


def test_cause_specific_cox_score_honours_cencode():
    d, X, t, e = _cengroup_data()
    recoded = d["status_c9"].to_numpy()  # censoring coded 9
    a = CauseSpecificCox(cause=2).fit(X, t, e)
    b = CauseSpecificCox(cause=2, cencode=9).fit(X, t, recoded)
    np.testing.assert_array_equal(b.coef_, a.coef_)
    assert b.score(X, t, recoded) == pytest.approx(a.score(X, t, e), abs=1e-12)


# ---------------------------------------------------------------------------
# Linear predictors far apart: per-risk-set scaling (pyOpenSci #340 follow-up)
# ---------------------------------------------------------------------------


def _oracle_cif(b, x, time, event, x_new, times):
    from scipy.special import logsumexp

    out = np.zeros((len(x_new), len(times)))
    for k, tv in enumerate(times):
        logs = [
            np.log(np.sum((time == ev) & (event == 1))) - logsumexp(b * x[time >= ev])
            for ev in np.unique(time[event == 1])
            if ev <= tv
        ]
        if logs:
            out[:, k] = -np.expm1(-np.exp(np.minimum(logsumexp(logs) + b * x_new, 700.0)))
    return out


def test_risk_sets_far_apart_do_not_underflow(tmp_path):
    """A single offset for all risk sets made the later sums 0: the log partial
    likelihood was -inf and the fit stopped at 0.359 without converging."""
    from comprisk import load
    from comprisk.fine_gray import _negative_log_pl

    x, time, event = far_apart_data()
    b = np.log(4.0)
    cg = np.zeros(len(time), dtype=np.int64)
    et, ge, gs = np.array([1.0, 2.0]), np.ones((2, 1)), np.ones(len(time))
    nll = _negative_log_pl(np.array([b]), x[:, None], risk_sets(time, event, cg, et, ge, gs))[0]
    assert -nll == pytest.approx(oracle_loglik(b, x, time, event), rel=1e-12)  # -28.029875

    fg = FineGrayRegression(gtol=1e-9, max_iter=300).fit(x[:, None], time, event)
    assert fg.converged_
    np.testing.assert_allclose(fg.coef_, [1.3862943611], atol=1e-8)
    assert fg.log_likelihood_ == pytest.approx(oracle_loglik(fg.coef_[0], x, time, event))
    # Predictions: log baseline hazard and linear predictor are combined before
    # exponentiating, not 0 * inf.
    x_new = np.array([2000.0, 0.0, 1.0])
    cif = fg.predict_cumulative_incidence(x_new[:, None], times=[0.0, 1.0, 2.0])
    expected = _oracle_cif(fg.coef_[0], x, time, event, x_new, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(cif, expected, atol=1e-9)
    np.testing.assert_allclose(cif[0], [0.0, 1 - np.exp(-1.0), 1.0], atol=1e-9)
    assert cif[1, 2] == pytest.approx(1 - np.exp(-0.2), abs=1e-9)
    # The log cumulative hazard is saved with the model.
    fg.save(tmp_path / "fg.crm")
    np.testing.assert_array_equal(
        load(tmp_path / "fg.crm").predict_cumulative_incidence(x_new[:, None], times=[0, 1, 2]),
        cif,
    )


def test_fine_gray_ignores_the_linear_predictor_of_a_subject_outside_every_risk_set():
    from comprisk.fine_gray import _negative_log_pl

    rng = np.random.default_rng(4)
    n = 18
    x = rng.normal(size=(n, 2))
    time = np.arange(1.0, n + 1)
    event = np.array([0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 0, 1, 2, 0, 1, 0, 2])
    cg, et, g_e, g_s = ipcw(time, event)
    beta = np.array([0.3, -0.2])
    ref = _negative_log_pl(beta, x, risk_sets(time, event, cg, et, g_e, g_s))
    x[0, 0] = 1000.0
    out = _negative_log_pl(beta, x, risk_sets(time, event, cg, et, g_e, g_s))
    assert out[0] == pytest.approx(ref[0], rel=1e-12)
    np.testing.assert_allclose(out[1], ref[1], rtol=1e-10)


def test_separation_warns_in_fine_gray_regression():
    """Every target event is in the z = 1 group: the partial likelihood keeps
    increasing as the coefficient grows. crr reports a converged 16.4 without a
    warning; coxph on finegray data warns that beta may be infinite."""

    rng = np.random.default_rng(0)
    n = 60
    z = np.r_[np.ones(30), np.zeros(30)]
    event = np.where(z == 1, rng.choice([1, 0], n, p=[0.6, 0.4]), rng.choice([2, 0], n))
    time = rng.integers(1, 20, n).astype(float)
    X = np.c_[z, rng.normal(size=n)]
    with pytest.warns(ConvergenceWarning, match="may be infinite"):
        FineGrayRegression(max_iter=25).fit(X, time, event)
    # Ordinary data: no warning.
    Xo, to, eo, _, _ = _load_fixture("pbc", ["age", "edema", "bili", "albumin", "protime", "stage"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FineGrayRegression().fit(Xo, to, eo)


def test_models_saved_by_0_11_0_predict_as_in_0_11_0(tmp_path):
    """Archives written by comprisk 0.11.0 have no log baseline. They predict
    bit for bit as 0.11.0's formula does on this machine, also after being
    re-saved: an ordinary model, and one fitted with x near 400, where the
    new clipping of the linear predictor without a log baseline had turned
    0.221 and 0.528 into 2.4e-42. The arrays used for prediction must
    match the archive exactly. Only the comparison with probabilities
    computed on macOS arm64 allows for rounding across platforms."""
    import io

    from comprisk import load

    def archived(path, name):
        with zipfile.ZipFile(path) as zf:
            return np.load(io.BytesIO(zf.read(f"arrays/{name}.npy")))

    def loaded_as_archived(model, path):
        np.testing.assert_array_equal(model.coef_, archived(path, "coef_"))
        for name in ("baseline_times", "baseline_hazard_increments"):
            np.testing.assert_array_equal(
                getattr(model._state, name), archived(path, f"state_{name}")
            )

    def v0_11_0(model, X, times):
        # predict_cumulative_incidence of comprisk 0.11.0, verbatim
        eta = X @ model.coef_
        Lambda0 = np.cumsum(model._state.baseline_hazard_increments)
        if times is None:
            Lambda_at = Lambda0
        else:
            times_arr = np.asarray(times, dtype=np.float64)
            idx = np.searchsorted(model._state.baseline_times, times_arr, side="right") - 1
            Lambda_at = np.where(idx >= 0, Lambda0[np.clip(idx, 0, None)], 0.0)
        return 1.0 - np.exp(-Lambda_at[None, :] * np.exp(eta)[:, None])

    def check(model, X, times, written):
        got = model.predict_cumulative_incidence(X, times=times)
        np.testing.assert_array_equal(got, v0_11_0(model, X, times))
        zero = written == 0.0
        np.testing.assert_array_equal(got[zero], written[zero])
        # In 1 - exp(...), one ulp of exp near 1 can be 64 ulps of a
        # probability near 0.0088. Allow two such steps below 1.
        np.testing.assert_allclose(got[~zero], written[~zero], rtol=0, atol=np.finfo(float).eps)

    ref = np.load(FIXTURES_DIR / "fg_v0_11_0_predictions.npz")
    shifted = load(FIXTURES_DIR / "fg_v0_11_0_shifted.crm")
    loaded_as_archived(shifted, FIXTURES_DIR / "fg_v0_11_0_shifted.crm")
    assert shifted._state.baseline_log_cum_hazard is None
    check(shifted, np.array([[400.0], [401.0]]), [1.0], ref["shifted"])
    rows = np.array([[-3.0], [-1.0], [0.0], [0.5], [1.0], [2.0], [5.0], [30.0], [300.0]])
    ordinary = load(FIXTURES_DIR / "fg_v0_11_0.crm")
    loaded_as_archived(ordinary, FIXTURES_DIR / "fg_v0_11_0.crm")
    ordinary.save(tmp_path / "resaved.crm")
    for model in (ordinary, load(tmp_path / "resaved.crm")):
        check(model, rows, [0.5, 1.0, 4.0, 8.0], ref["ordinary"])
        check(model, rows, None, ref["ordinary_grid"])


def test_0_11_0_models_replay_0_11_0_dot_product_on_cancelling_rows():
    """Models fitted and saved by the real 0.11.0 (native archive and pickles,
    Fine-Gray and ridge) replay 0.11.0's ``X @ coef``, also on a row whose
    terms of order 2**65 cancel, where a model fitted now uses the exact sum.
    That row's float64 dot product depends on the BLAS (0.342 with one, 0 or
    1 with another), so it is compared with 0.11.0's formula evaluated here
    from the archive; the other rows with the probabilities 0.11.0 wrote."""
    import pickle

    from comprisk import load

    ref = np.load(FIXTURES_DIR / "v0_11_0_cancel_predictions.npz")
    times = np.array([0.0, 2.0, 6.0])

    def v0_11_0(model, q, cum_haz):
        # predict_cumulative_incidence of comprisk 0.11.0, verbatim
        eta = q @ model.coef_
        idx = np.searchsorted(model._state.baseline_times, times, side="right") - 1
        lam_at = np.where(idx >= 0, cum_haz[np.clip(idx, 0, None)], 0.0)
        return 1.0 - np.exp(-lam_at[None, :] * np.exp(eta)[:, None])

    fg = [
        load(FIXTURES_DIR / "fg_v0_11_0_cancel.crm"),
        pickle.loads((FIXTURES_DIR / "fg_v0_11_0_cancel.pkl").read_bytes()),
    ]
    ridge = pickle.loads((FIXTURES_DIR / "pfg_ridge_v0_11_0_cancel.pkl").read_bytes())
    cases = [
        (m, ref["fg_q"], ref["fg_cif"], np.cumsum(m._state.baseline_hazard_increments)) for m in fg
    ]
    cases.append((ridge, ref["ridge_q"], ref["ridge_cif"], ridge._state.baseline_cum_hazard))
    for model, q, written, cum_haz in cases:
        assert model._state.prediction == "0.11.0"
        got = model.predict_cumulative_incidence(q, times)
        np.testing.assert_array_equal(got, v0_11_0(model, q, cum_haz))
        np.testing.assert_array_equal(got[1:], written[1:])


def test_archive_version_follows_how_the_model_predicts(tmp_path):
    """A model fitted now predicts from its log baseline, which 0.11.0 would
    ignore, so its archive has a version 0.11.0 refuses (4 now, 2 in 0.12.0)
    even when nothing was centred; a format-1 archive of such a fit loaded in 0.11.0
    and gave NaN. A model loaded from a 0.11.0 archive predicts as 0.11.0 did
    and is re-saved as version 1."""
    from comprisk import load

    def version(path):
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read("meta.json"))["format_version"]

    x = np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)][:, None]
    m = FineGrayRegression().fit(x, np.repeat([1.0, 2.0], 20), np.repeat([1, 2], 20))
    assert not m._state.x_centre.any() and m._state.baseline_log_cum_hazard_offset is None
    m.save(tmp_path / "new.crm")
    assert version(tmp_path / "new.crm") == 4
    assert load(tmp_path / "new.crm")._state.prediction == "log"
    load(FIXTURES_DIR / "fg_v0_11_0.crm").save(tmp_path / "old.crm")
    assert version(tmp_path / "old.crm") == 1
    assert load(tmp_path / "old.crm")._state.prediction == "0.11.0"


def test_version_4_archive_refuses_a_missing_array_it_does_not_declare_absent(tmp_path):
    """A fit keeps its centre even when it centred nothing, and its archive
    lists the optional arrays the model does not have. 0.12.0 kept no centre
    then, so an archive that lost the centre array loaded as a model that
    centred nothing; now every array not listed must be there."""
    from comprisk import load

    x = np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)][:, None]
    time, event = np.repeat([1.0, 2.0], 20), np.repeat([1, 2], 20)
    plain = FineGrayRegression().fit(x, time, event)
    far = FineGrayRegression().fit(x + 1e9, time, event)
    assert not plain._state.x_centre.any() and far._state.x_centre.any()
    q = np.array([[0.0], [0.5], [1.0]])

    # An all-zero centre predicts exactly as no centre did.
    before = plain.predict_cumulative_incidence(q)
    plain._state.x_centre = None
    np.testing.assert_array_equal(plain.predict_cumulative_incidence(q), before)
    plain = FineGrayRegression().fit(x, time, event)

    def rewrite(src, dst, drop=(), meta_edit=None):
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
            meta = json.loads(zin.read("meta.json"))
            if meta_edit is not None:
                meta_edit(meta)
            zout.writestr("meta.json", json.dumps(meta))
            for name in zin.namelist():
                if name != "meta.json" and name not in drop:
                    zout.writestr(name, zin.read(name))
        return meta

    for model, rows in ((plain, q), (far, q + 1e9)):
        path = tmp_path / "m.crm"
        model.save(path)
        meta = rewrite(path, tmp_path / "same.crm")
        assert meta["format_version"] == 4
        assert "x_centre" not in meta["absent_state"]
        np.testing.assert_array_equal(
            load(tmp_path / "same.crm").predict_cumulative_incidence(rows),
            model.predict_cumulative_incidence(rows),
        )
        rewrite(path, tmp_path / "lost.crm", drop={"arrays/state_x_centre.npy"})
        with pytest.raises(ValueError, match="missing x_centre"):
            load(tmp_path / "lost.crm")
        for bad in (None, ["not_a_field"], "x_centre"):

            def edit(meta, bad=bad):
                meta["absent_state"] = bad

            rewrite(path, tmp_path / "bad.crm", meta_edit=edit)
            with pytest.raises(ValueError, match="absent_state"):
                load(tmp_path / "bad.crm")

    # A model loaded from a 0.12.0 archive without a centre is re-saved as
    # version 4 that declares the centre absent, and loads again.
    path = tmp_path / "v2.crm"
    plain.save(path)
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()

    def as_v2(meta):
        meta["format_version"] = 2
        del meta["absent_state"]

    rewrite(path, tmp_path / "old.crm", drop={"arrays/state_x_centre.npy"}, meta_edit=as_v2)
    old = load(tmp_path / "old.crm")
    assert old._state.x_centre is None and "arrays/state_x_centre.npy" in names
    old.save(tmp_path / "resaved.crm")
    with zipfile.ZipFile(tmp_path / "resaved.crm") as zf:
        assert "x_centre" in json.loads(zf.read("meta.json"))["absent_state"]
    np.testing.assert_array_equal(
        load(tmp_path / "resaved.crm").predict_cumulative_incidence(q),
        plain.predict_cumulative_incidence(q),
    )


@pytest.mark.parametrize(
    ("name", "version", "centred"), [("plain", 2, False), ("centred", 2, True), ("split", 3, False)]
)
def test_0_12_0_archives_load_and_are_resaved_as_version_4(tmp_path, name, version, centred):
    """Archives written by comprisk 0.12.0 (tests/fixtures/make_fg_v0_12_0.py):
    version 2 with and without a centre, and version 3 with the two-part log
    baseline. Each loads, predicts as 0.12.0 did, and is re-saved as version 4
    that lists what the model lacks; 0.12.0 kept no centre when it centred
    nothing, so that archive's centre is listed as absent."""
    from comprisk import load

    rows = {
        "plain": np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)][:, None],
        "split": np.array([2.0**53, 2.0**53, 1, 0, 1, 0, 0, 0, 0, 0])[:, None],
    }
    rows["centred"] = rows["plain"] + 1e9
    path = FIXTURES_DIR / f"fg_v0_12_0_{name}.crm"
    with zipfile.ZipFile(path) as zf:
        assert json.loads(zf.read("meta.json"))["format_version"] == version
    model = load(path)
    assert model._state.prediction == "log"
    assert (model._state.x_centre is not None) == centred
    # Predictions 0.12.0 made where it wrote the fixtures; float64 exp can
    # differ by an ulp between machines, so allow that against them.
    written = np.load(FIXTURES_DIR / "fg_v0_12_0_predictions.npz")[name]
    want = model.predict_cumulative_incidence(rows[name])
    np.testing.assert_allclose(want, written, rtol=0, atol=np.finfo(float).eps)
    model.save(tmp_path / "resaved.crm")
    with zipfile.ZipFile(tmp_path / "resaved.crm") as zf:
        meta = json.loads(zf.read("meta.json"))
    assert meta["format_version"] == 4
    assert ("x_centre" in meta["absent_state"]) != centred
    split_parts = {"baseline_log_cum_hazard_offset", "baseline_offset_x"}
    assert split_parts.isdisjoint(meta["absent_state"]) == (version == 3)
    again = load(tmp_path / "resaved.crm")
    np.testing.assert_array_equal(again.predict_cumulative_incidence(rows[name]), want)


@pytest.mark.parametrize("name", ["plain", "centred", "split"])
def test_version_4_archive_refuses_each_missing_optional_array(tmp_path, name):
    """Every optional array a version 4 file has, centre, two-part baseline and
    variance parts alike, is required unless the file lists it as absent; an
    array both listed and present is refused too."""
    from comprisk import load
    from comprisk._serialize import _FG_STATE_OPTIONAL

    load(FIXTURES_DIR / f"fg_v0_12_0_{name}.crm").save(tmp_path / "v4.crm")
    with zipfile.ZipFile(tmp_path / "v4.crm") as zf:
        meta = json.loads(zf.read("meta.json"))
        entries = {n: zf.read(n) for n in zf.namelist() if n != "meta.json"}
    present = [f for f in _FG_STATE_OPTIONAL if f"arrays/state_{f}.npy" in entries]
    assert set(present) | set(meta["absent_state"]) == set(_FG_STATE_OPTIONAL)
    assert ("x_centre" in present) == (name == "centred")

    def write(dst, meta, drop=None):
        with zipfile.ZipFile(dst, "w") as zf:
            zf.writestr("meta.json", json.dumps(meta))
            for n, blob in entries.items():
                if n != drop:
                    zf.writestr(n, blob)

    for field in present:
        write(tmp_path / "lost.crm", meta, drop=f"arrays/state_{field}.npy")
        with pytest.raises(ValueError, match=f"missing {field}"):
            load(tmp_path / "lost.crm")
        write(tmp_path / "both.crm", {**meta, "absent_state": [*meta["absent_state"], field]})
        with pytest.raises(ValueError, match="absent_state"):
            load(tmp_path / "both.crm")


# The constructor parameters of comprisk 0.11.0's FineGrayRegression, the only
# ones its loader accepts (it passes meta["params"] to the constructor).
_FG_PARAMS_0_11_0 = {"cause", "cencode", "gtol", "max_iter", "robust_se"}


@pytest.mark.parametrize(
    "source", ["fg_v0_11_0.crm", "fg_v0_11_0_cancel.crm", "fg_v0_11_0_shifted.crm", "pickle"]
)
def test_resaved_0_11_0_model_writes_only_0_11_0_params(tmp_path, source):
    """A model loaded from a 0.11.0 archive (or a 0.11.0 pickle) is re-saved as
    format version 1, which 0.11.0 reads, so its parameters must be ones
    0.11.0's constructor takes. The re-saved file carried ``separation_check``
    (added in 0.12.0), and 0.11.0 failed to load it with "unexpected keyword
    argument 'separation_check'". The model still loads here with the default
    ``separation_check`` and predicts as before."""
    if source == "pickle":
        model = pickle.loads((FIXTURES_DIR / "fg_v0_11_0_cancel.pkl").read_bytes())
    else:
        model = load(FIXTURES_DIR / source)
    assert model._state.prediction == "0.11.0"
    model.save(tmp_path / "resaved.crm")
    with zipfile.ZipFile(tmp_path / "resaved.crm") as zf:
        meta = json.loads(zf.read("meta.json"))
    assert meta["format_version"] == 1
    assert set(meta["params"]) <= _FG_PARAMS_0_11_0
    assert {k: v for k, v in model.get_params().items() if k in _FG_PARAMS_0_11_0} == meta["params"]
    again = load(tmp_path / "resaved.crm")
    assert again.separation_check == "basic"
    assert again._state.prediction == "0.11.0"
    rows = np.repeat(np.array([[-1.0], [0.0], [0.5], [2.0]]), model.n_features_in_, axis=1)
    np.testing.assert_array_equal(
        again.predict_cumulative_incidence(rows), model.predict_cumulative_incidence(rows)
    )


def test_model_fitted_now_keeps_separation_check_in_its_archive(tmp_path):
    """Archives of version 2 and later, which 0.11.0 refuses anyway, keep every parameter."""
    x, time, event = two_group_data()
    m = FineGrayRegression(separation_check="thorough").fit(x[:, None], time, event)
    m.save(tmp_path / "new.crm")
    with zipfile.ZipFile(tmp_path / "new.crm") as zf:
        meta = json.loads(zf.read("meta.json"))
    assert meta["format_version"] >= 2
    assert meta["params"]["separation_check"] == "thorough"


def test_baseline_when_the_risk_set_sum_overflows():
    """44,000 subjects with a covariate shifted by 636: exp(eta_max) is finite
    (eta_max = 699.8) but the risk-set sum S0 exp(eta_max) is not (log 710), so
    the direct baseline overflowed. The CIF matches the unshifted fit."""
    reps = 1100
    x, time, event = (np.repeat(a, reps) for a in two_group_data())
    x = x[:, None]
    for shift in (0.0, 636.0):
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            m = FineGrayRegression(gtol=1e-8).fit(x + shift, time, event)
            cif = m.predict_cumulative_incidence(np.array([[shift], [shift + 1.0]]), times=[1.0])
        np.testing.assert_allclose(cif.ravel(), TWO_GROUP_CIF, atol=1e-7, rtol=0)


def test_baseline_with_a_zero_weight_stratum_and_a_large_offset():
    """A second censoring stratum whose competing event has zero weight at the
    target event times (its last subject is censored first) carries the
    largest linear predictor. Shifted by 620, exp(eta_max) overflowed although
    the risk-set sums and increments are representable; the increments are now
    built from their logs only."""
    x0, t0, e0 = two_group_data()
    x = np.r_[x0, 45.0, 0.0][:, None]
    time = np.r_[t0 + 2.0, 1.0, 2.0]
    event = np.r_[e0, 2, 0]
    cg = np.repeat([0, 1], [40, 2])
    for shift in (0.0, 620.0):
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            m = FineGrayRegression(gtol=1e-8).fit(x + shift, time, event, cengroup=cg)
            ridge = PenalizedFineGrayRegression(
                penalty="ridge", lambdas=[1e-4], standardize=False, tol=1e-9
            ).fit(x + shift, time, event, cengroup=cg)
            rows = np.array([[shift], [shift + 1.0]])
            cif = m.predict_cumulative_incidence(rows, times=[3.0])
            ridge_cif = ridge.predict_cumulative_incidence(rows, times=[3.0])
        np.testing.assert_allclose(m.coef_, [np.log(3.0)], atol=1e-8)
        np.testing.assert_allclose(cif.ravel(), TWO_GROUP_CIF, atol=1e-7, rtol=0)
        np.testing.assert_allclose(ridge_cif.ravel(), TWO_GROUP_CIF, atol=2e-3)


@pytest.mark.parametrize("model", fg_and_ridge(), ids=["fg", "ridge"])
def test_predict_on_an_empty_time_grid(model):
    x, time, event = two_group_data()
    model.fit(x[:, None], time, event)
    for X in (x[:3, None], x[:0, None]):
        cif = model.predict_cumulative_incidence(X, times=[])
        assert cif.shape == (X.shape[0], 0)


@pytest.mark.parametrize("model", fg_and_ridge(), ids=["fg", "ridge"])
def test_unpickled_state_without_prediction_mode(model):
    """A model pickled before the state recorded its prediction mode: with a log
    baseline it was fitted by this version and predicts from the logs (at a
    shift of 700 the 0.11.0 formula gives NaN), without one it is a 0.11.0 model."""
    x, time, event = two_group_data()
    model.fit(x[:, None] + 700.0, time, event)
    rows = np.array([[700.0], [701.0]])
    expected = model.predict_cumulative_incidence(rows, times=[1.0])
    np.testing.assert_allclose(expected.ravel(), TWO_GROUP_CIF, atol=2e-3)

    del model._state.prediction
    assert "prediction" not in vars(model._state)
    restored = pickle.loads(pickle.dumps(model))
    assert restored._state.prediction == "log"
    np.testing.assert_array_equal(
        restored.predict_cumulative_incidence(rows, times=[1.0]), expected
    )

    model._state.baseline_log_cum_hazard = None
    assert pickle.loads(pickle.dumps(model))._state.prediction == "0.11.0"


def test_information_with_a_subject_that_dominates_its_risk_set():
    """The 21-subject case of test_cause_specific_cox: with no competing events
    and censoring only after the last event Fine-Gray is the Cox model, and its
    shared risk-set code gave information 1.403 and -2.76 for x = 1e5 and 3e5."""
    from comprisk.cause_specific_cox import _unit_context
    from comprisk.fine_gray import _negative_log_pl

    for big in (1e5, 3e5):
        x, time, event = dominant_subject_data(big)
        _, score, info = _negative_log_pl(
            np.array([np.log(4.0)]), x, _unit_context(time, event, None)
        )
        assert abs(score[0]) < 1e-9 and info[0, 0] == pytest.approx(1.6, rel=1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fg = FineGrayRegression().fit(x, time, event)
        cs = CauseSpecificCox().fit(x, time, event)
        assert fg.converged_ and fg.se_[0] == pytest.approx(0.79056942, rel=1e-7)
        np.testing.assert_allclose(fg.coef_, cs.coef_, rtol=1e-8)
        np.testing.assert_allclose(fg.se_, cs.se_, rtol=1e-8)


def _shift_data():
    # An example (102 subjects, one covariate, competing events).
    rng = np.random.default_rng(49192)
    n = 102
    x = rng.uniform(-2.0, 2.0, size=(n, 1))
    target = rng.exponential(np.exp(-1.1 * x[:, 0]))
    competing = rng.exponential(2.1, n)
    censor = rng.exponential(4.4, n)
    a = np.array([censor, target, competing])
    return x, 0.25 + np.floor(a.min(axis=0) * 4) / 4, np.argmin(a, axis=0)


@pytest.mark.parametrize("shift", [1e5, 1e7, 4e7])
def test_standard_error_does_not_depend_on_a_covariate_shift(shift):
    """An example: the model-based SE moved from 0.14267 to 0.17678
    under a shift of 4e7 (converged_ True), as the information was formed as a
    second moment minus a squared mean. The partial likelihood does not depend
    on a shift of a covariate, and now neither do the estimates, nor the
    robust SE (two censoring strata)."""
    x, time, event = _shift_data()
    g = np.arange(len(time)) % 2
    for robust in (False, True):
        est = dict(max_iter=100, robust_se=robust)
        ref = FineGrayRegression(**est).fit(x, time, event, cengroup=g)
        m = FineGrayRegression(**est).fit(x + shift, time, event, cengroup=g)
        assert m.converged_
        np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-8)
        np.testing.assert_allclose(m.se_, ref.se_, rtol=1e-8)


def test_robust_standard_error_with_a_dominant_subject():
    """The robust (sandwich) SE in the 21-subject example: at log 4 the score
    residuals are 0.04 and -0.64 for the target events at t = 2 (x = 1, 0),
    -0.16 and 0.16 for the censored (x = 1, 0) and 0 for subject 0, so the SE
    is sqrt(1.088) / 1.6 whatever subject 0's covariate. With all covariates
    shifted by 1e6 the residuals cancelled to 1.6e-9 of the SE (now 1e-10)."""

    for big, shift, rel in ((1e5, 0.0, 1e-9), (3e5, 0.0, 1e-9), (1e5, 1e6, 5e-10)):
        x, time, event = dominant_subject_data(big)
        m = FineGrayRegression(robust_se=True).fit(x + shift, time, event)
        assert m.converged_
        assert m.se_[0] == pytest.approx(np.sqrt(1.088) / 1.6, rel=rel)


def test_centred_information_matches_the_one_offset_sums(monkeypatch):
    """On ordinary data (pbc, two censoring strata, competing events) the
    centred per-risk-set moments give the same score and information as the
    one-offset sums, off-diagonal terms included."""
    import comprisk._risk_sets as risk_set_module
    from comprisk.fine_gray import _negative_log_pl

    df = pd.read_csv(FIXTURES_DIR / "cmprsk_pbc_data.csv")
    X = df[["age", "edema", "bili", "albumin", "protime", "stage"]].to_numpy(dtype=float)
    time = df["time"].to_numpy(dtype=float)
    event = df["event"].to_numpy(dtype=int)
    g = np.arange(len(time)) % 2
    _, et, ge, gs = ipcw(time, event, g)
    fit = FineGrayRegression().fit(X, time, event, cengroup=g)
    for beta in (np.zeros(X.shape[1]), fit.coef_, 0.5 * fit.coef_):
        args = (beta, X, risk_sets(time, event, g, et, ge, gs))
        nll, score, info = _negative_log_pl(*args)
        with monkeypatch.context() as m:
            m.setattr(risk_set_module, "_CANCELLATION", 0.0)  # always centred
            nll_c, score_c, info_c = _negative_log_pl(*args)
        assert nll_c == nll
        np.testing.assert_allclose(score_c, score, rtol=0, atol=1e-11 * np.sqrt(info.max()))
        np.testing.assert_allclose(info_c, info, rtol=0, atol=1e-12 * np.abs(info).max())


def test_a_far_dominant_subject():
    """A subject with x = 1e9 has the first target event and all of the weight
    in that risk set, so it adds nothing to the likelihood, the score
    residuals or the information: the fit equals the fit without it. On the
    log scale a term keeps about eps * |eta| (1e-7 at eta around 1e9) of
    absolute precision. The robust SE came out 2.90 instead of 0.406 with no
    warning, and the fit did not converge, as the log likelihood summed the
    linear predictors and the log S0 separately (two totals of about 1e9)."""
    rng = np.random.default_rng(2026)
    n = 16
    x = np.r_[1e9, rng.normal(size=n - 1)]
    time = np.r_[0.5, np.round(rng.uniform(1.0, 10.0, n - 1), 1)]
    event = np.r_[1, rng.choice([0, 1, 1, 2], size=n - 1)]
    g = np.arange(n) % 2
    est = dict(robust_se=True, max_iter=100)
    ref = FineGrayRegression(**est).fit(x[1:, None], time[1:], event[1:], cengroup=g[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = FineGrayRegression(**est).fit(x[:, None], time, event, cengroup=g)
    assert m.converged_
    np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-10)
    np.testing.assert_allclose(m.se_, ref.se_, rtol=1e-10)


def test_many_far_apart_dominant_subjects():
    """Twelve early target events, each with all of the weight in its own risk
    set and a covariate a multiple of about 1e9, add nothing to the score
    residuals. Each residual is computed with the linear predictor shifted
    near its own, and frames were capped at eight: from the eighth such
    subject on the robust SE was 50.6 and more instead of 0.651920, with
    no warning."""
    x, time, event = dominant_subject_data(1e5)
    x, time, event = x[1:], time[1:], event[1:]
    ref = FineGrayRegression(robust_se=True, gtol=1e-8).fit(x, time, event)
    k = 12
    giants = (1e9 + 127.25) * np.arange(k, 0, -1)
    xx = np.r_[giants[:, None], x]
    tt = np.r_[np.linspace(0.1, 0.9, k), time]
    ee = np.r_[np.ones(k, dtype=int), event]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = FineGrayRegression(robust_se=True, gtol=1e-8, max_iter=100).fit(xx, tt, ee)
    assert m.converged_
    np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-9)
    np.testing.assert_allclose(m.se_, ref.se_, rtol=1e-8)

    # One such subject with a covariate of 1e15: its residual was a difference
    # of two terms of about 1e15 and the robust SE 0.958846. Each frame now
    # also subtracts the covariates of its first subject.
    x15, time15, event15 = dominant_subject_data(1e15)
    m = FineGrayRegression(robust_se=True, gtol=1e-8, max_iter=100).fit(x15, time15, event15)
    assert m.converged_
    np.testing.assert_allclose(m.se_, ref.se_, rtol=1e-12)


def test_censoring_weights_do_not_depend_on_the_time_origin():
    """The IPCW weight is the censoring KM just before a time, G(t-). It was
    evaluated at t * (1 - 100 eps), as cmprsk::crr does, which at t = 0 is 0
    itself: with a censoring and a competing event at time 0, adding 10 to
    every time moved the coefficient from -0.81896 to -0.81921."""
    rng = np.random.default_rng(4)
    n = 20
    x = rng.normal(size=(n, 1))
    time = np.round(rng.uniform(0.5, 10.0, n), 1)
    event = rng.choice([0, 1, 1, 2], n)
    time[:2], event[:2] = 0.0, (2, 0)
    fits = [FineGrayRegression(robust_se=True).fit(x, time + shift, event) for shift in (0.0, 10.0)]
    np.testing.assert_allclose(fits[0].coef_, fits[1].coef_, rtol=1e-12)
    np.testing.assert_allclose(fits[0].se_, fits[1].se_, rtol=1e-10)
    times = np.array([0.0, 1.0, 5.0])
    np.testing.assert_allclose(
        fits[0].predict_cumulative_incidence(x, times),
        fits[1].predict_cumulative_incidence(x, times + 10.0),
        rtol=1e-10,
        atol=1e-14,
    )


@pytest.mark.parametrize("shift", [1e7, 1e9])
def test_fits_and_predictions_do_not_depend_on_a_large_covariate_shift(shift):
    """With every covariate of the 21-subject example shifted by 1e7 the fit
    did not converge (coefficient off by 2e-5): the linear predictors were of
    that size and the log likelihood kept too little precision for the line
    search. Columns far from zero are now centred before fitting, and
    predictions use X minus the centre."""
    x, time, event = dominant_subject_data(1e5)
    for est, se in (
        (FineGrayRegression(robust_se=True), np.sqrt(1.088) / 1.6),
        (CauseSpecificCox(), 0.79056942),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = est.fit(x + shift, time, event)
        assert m.converged_
        assert m.coef_[0] == pytest.approx(np.log(4.0), rel=1e-9)
        assert m.se_[0] == pytest.approx(se, rel=1e-7)
    rng = np.random.default_rng(0)
    n = 80
    X = rng.normal(size=(n, 2))
    t = np.round(rng.exponential(1.0, n), 2) + 0.01
    e = rng.choice([0, 1, 2], n)
    ref = FineGrayRegression().fit(X, t, e)
    m = FineGrayRegression().fit(X + shift, t, e)
    tol = 1e-15 * shift  # X + shift itself is rounded to about eps * shift
    np.testing.assert_allclose(m.coef_, ref.coef_, rtol=tol)
    np.testing.assert_allclose(
        m.predict_cumulative_incidence(X + shift, [0.5, 1.0, 2.0]),
        ref.predict_cumulative_incidence(X, [0.5, 1.0, 2.0]),
        atol=tol,
    )


def test_cumulative_incidence_keeps_its_precision_on_centred_columns(tmp_path):
    """Two groups 2**-20 apart, then shifted by 1e9 (both exact in floating
    point). The fit centres the column, but the baseline was moved back to
    X = 0, so the CIF of the lower group came from a linear predictor of about
    1e9 * coef_ and was 0.249117 instead of 0.221199. The model now keeps the
    centre and predicts from X minus it, also after save and load."""
    h = 2.0**-20
    x = np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)][:, None] * h
    time = np.repeat([1.0, 2.0], 20)
    event = np.repeat([1, 2], 20)
    q = np.array([[0.0], [0.5], [1.0]]) * h
    ref = FineGrayRegression(gtol=1e-12).fit(x, time, event)
    m = FineGrayRegression(gtol=1e-12).fit(x + 1e9, time, event)
    assert m.coef_[0] * h == pytest.approx(np.log(3.0), rel=1e-12)
    want = ref.predict_cumulative_incidence(q, [1.0])
    np.testing.assert_allclose(m.predict_cumulative_incidence(q + 1e9, [1.0]), want, rtol=1e-12)
    path = tmp_path / "centred.crm"
    m.save(path)
    with zipfile.ZipFile(path) as zf:
        assert json.loads(zf.read("meta.json"))["format_version"] == 4
    np.testing.assert_allclose(
        load(path).predict_cumulative_incidence(q + 1e9, [1.0]), want, rtol=1e-12
    )


def test_zero_weight_competing_events_do_not_move_the_robust_se():
    """Competing events in a stratum that ends before the first target event
    have zero weight in every risk set. The partial likelihood and the score
    residuals took their reference from them anyway (strata and G were not
    passed), so their covariate at 0, -2**57 or 2**57 changed the robust SE
    from 0.408 to 0 or 635.5 with the same converged
    coefficient."""
    main = np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)]
    n = 50_000  # enough that they decide the reference and its spread
    t = np.r_[np.zeros(n), 1.0, np.repeat([2.0, 3.0], 20)]
    e = np.r_[np.repeat(2, n), 0, np.repeat([1, 2], 20)]
    g = np.r_[np.ones(n + 1, int), np.zeros(40, int)]
    fits = []
    for far in (0.0, -(2.0**57), 2.0**57):
        x = np.r_[np.full(n, far), 0.0, main][:, None]
        m = FineGrayRegression(robust_se=True, gtol=1e-9, max_iter=100).fit(x, t, e, cengroup=g)
        assert m.converged_
        fits.append((m.coef_, m.se_))
    for coef, se in fits[1:]:
        np.testing.assert_allclose(coef, fits[0][0], rtol=1e-10)
        np.testing.assert_allclose(se, fits[0][1], rtol=1e-8)


def _two_time_cohort(n=50_000):
    """A cohort with a closed-form estimate: a binary covariate
    positive in 1/8 of n subjects; at time 1 one target event in each group
    and the other positives censored; at time 2 only negatives remain, all
    events, which carry no information on the coefficient. The partial
    likelihood is maximal at exp(beta) = n0 / n1 = 7."""
    n1 = n // 8
    n0 = n - n1
    x = np.r_[np.zeros(n0), np.ones(n1)][:, None]
    t = np.r_[1.0, np.full(n0 - 1, 2.0), np.ones(n1)]
    e = np.r_[np.ones(n0 + 1, int), np.zeros(n1 - 1, int)]
    return x, t, e


@pytest.mark.parametrize("power", [0, 40, -40])
@pytest.mark.parametrize("estimator", [FineGrayRegression, CauseSpecificCox])
def test_newton_stops_at_the_closed_form_estimate_in_any_unit(estimator, power):
    """cmprsk's stopping rule stopped the Fine-Gray fit at 1.339762, 0.43
    standard errors from log(7) = 1.945910, at default tolerance, and with
    the covariate times 2**40 it never passed. The Newton decrement reaches
    log(7) and reports convergence in every unit."""
    x, t, e = _two_time_cohort()
    m = estimator().fit(np.ldexp(x, power), t, e)
    assert m.converged_
    assert np.ldexp(m.coef_[0], power) == pytest.approx(np.log(7.0), abs=1e-6)


@pytest.mark.parametrize("power", [0, -520, -536, 40, 512, 575])
@pytest.mark.parametrize("estimator", [FineGrayRegression, CauseSpecificCox])
def test_newton_works_in_a_unit_where_the_information_is_finite(estimator, power):
    """A constructed case: six subjects at one time, x = [-1, -1, -1, 1, 1, 1]
    times 2**power, events [1, 0, 0, 1, 1, 0]: the hazard ratio between the
    groups is 2, so the coefficient is log(2) / 2 and its standard error
    sqrt(3 / 8) in the unit power = 0. At 2**512 the information in the unit
    of X overflowed to inf, the solve gave a zero step, and the fit returned
    coefficient 0 as converged. The solver works in a unit of its own; the
    standard error comes from it (at 2**-520 its square overflows)."""
    x = np.ldexp(np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]), power)[:, None]
    with np.errstate(all="ignore"):
        m = estimator().fit(x, np.ones(6), np.array([1, 0, 0, 1, 1, 0]))
    assert m.converged_
    assert np.ldexp(m.coef_[0], power) == pytest.approx(np.log(2.0) / 2, abs=1e-6)
    assert np.ldexp(m.se_[0], power) == pytest.approx(np.sqrt(3.0 / 8.0), rel=1e-6)


@pytest.mark.parametrize("estimator", [FineGrayRegression, CauseSpecificCox])
def test_newton_at_the_float_limit_recovers_every_reported_quantity(estimator):
    """The same six subjects at x = +-(19/16) * 2**511 (an
    acceptance case): the coefficient, standard error, variance and (for
    Fine-Gray) information are all representable, and each matches its
    closed form."""
    c = 19 / 16 * 2.0**511
    x = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])[:, None] * c
    with np.errstate(all="ignore"):
        m = estimator().fit(x, np.ones(6), np.array([1, 0, 0, 1, 1, 0]))
    assert m.converged_
    assert m.coef_[0] * c == pytest.approx(np.log(2.0) / 2, rel=1e-8)
    assert m.se_[0] * c == pytest.approx(np.sqrt(3.0 / 8.0), rel=1e-8)
    assert m.var_[0, 0] == pytest.approx(3.0 / 8.0 / c**2, rel=1e-8)
    if estimator is FineGrayRegression:
        assert m.information_[0, 0] == pytest.approx(8.0 / 3.0 * c * c, rel=1e-8)


@pytest.mark.parametrize("big", [0.0, 2.0**1023, -(2.0**1023)])
@pytest.mark.parametrize(
    ("events", "se"),
    [([1, 0, 0, 1, 0, 0, 0], 18.475208614068), ([1, 0, 0, 1, 1, 0, 0], 14.605934852099)],
)
def test_robust_se_ignores_a_subject_outside_every_risk_set(big, events, se):
    """A constructed case: six subjects at x = +-1/32 (three each) and time 2,
    a seventh censored at time 1 with x = big. The seventh is in no risk
    set, so the robust standard error does not depend on big; the sandwich
    took the whole X into the solver's unit, and at 2**1023 it was NaN."""
    x = np.r_[[-(2.0**-5)] * 3, [2.0**-5] * 3, big][:, None]
    t = np.array([2.0, 2, 2, 2, 2, 2, 1])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = FineGrayRegression(robust_se=True).fit(x, t, np.array(events))
    assert m.converged_
    assert m.se_[0] == pytest.approx(se, rel=1e-9)


@pytest.mark.parametrize("k", [0, 1021, 1022, 1023])
@pytest.mark.parametrize("estimator", [FineGrayRegression, CauseSpecificCox])
def test_covariance_back_in_the_unit_of_x_keeps_representable_entries(estimator, k):
    """A constructed case: 28 subjects, all events at one time, two columns
    multiplied by 2**-k and 2**k. Their product is 1, so the off-diagonal
    information (22) and covariance (-2.75) are as at k = 0; scaling rows
    and then columns overflowed in between ([22, inf], [-inf, -2.75])."""
    base = np.array([[-1, -1], [-1, -1], [0, 0], [1, 1], [1, 1], [-1, -0.75], [1, 0.75]])
    z = np.tile(base, (4, 1))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = estimator().fit(np.ldexp(z, [-k, k]), np.ones(28), np.ones(28, int))
    assert m.converged_
    np.testing.assert_allclose(m.var_[[0, 1], [1, 0]], [-2.75, -2.75], rtol=1e-9)
    if estimator is FineGrayRegression:
        np.testing.assert_allclose(m.information_[[0, 1], [1, 0]], [22.0, 22.0], rtol=1e-9)


def _cohort(seed, n=250):
    rng = np.random.default_rng(seed)
    age = rng.normal(60.0, 10.0, n)
    group = rng.integers(0, 3, n)
    other = rng.normal(size=n)
    t = rng.exponential(5.0, n)
    e = rng.integers(0, 3, n)
    return age, group, other, t, e


_FITS = [
    FineGrayRegression,
    lambda: FineGrayRegression(robust_se=True),
    lambda: CauseSpecificCox(max_iter=200),
]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("make", _FITS, ids=["fg", "fg-robust", "cox"])
def test_rank_deficient_designs_raise_before_the_fit(make, seed):
    """A full set of dummy columns, age in years and in months, a column of
    ones, or a column that equals another plus a small exact multiple of a
    third (a null direction with a loading of 2**-16) leave coefficients that
    are not identified. The information at the fit gave a standard error of 0
    or about 1e6 depending on the sign of the round-off, with converged_ True
    for Fine-Gray, and a constant column raised only some of the time. The
    design is now checked among the subjects in the risk sets before the
    fit, and the fit raises, as cmprsk::crr does, naming the columns."""
    age, group, other, t, e = _cohort(seed)
    x8 = np.round(other * 8) / 8
    designs = [
        (np.c_[age, np.eye(3)[group]], "1, 2, 3"),
        (np.c_[age, 12.0 * age, other], "0, 1"),
        (np.c_[age, np.ones_like(age)], "1"),
        (np.c_[x8, age, age + 2.0**-16 * x8], "0, 1, 2"),
    ]
    for X, columns in designs:
        with pytest.raises(ValueError, match=rf"rank-deficient.*column\(s\) {columns} are"):
            make().fit(X, t, e)
        # the decision does not depend on the order of the columns
        with pytest.raises(ValueError, match="rank-deficient"):
            make().fit(X[:, ::-1], t, e)


@pytest.mark.parametrize("make", _FITS, ids=["fg", "fg-robust", "cox"])
def test_a_column_constant_only_among_the_risk_set_members_raises(make):
    """Subjects censored before the first target event enter no risk set; a
    column that varies only among them carries no information."""
    age, _, _, t, e = _cohort(0)
    t = t + 1.0
    e = e.copy()
    t[:5], e[:5] = 0.5, 0  # censored before every event
    flag = np.r_[np.arange(5.0), np.zeros(len(t) - 5)]
    with pytest.raises(ValueError, match="rank-deficient"):
        make().fit(np.c_[age, flag], t, e)


@pytest.mark.parametrize("make", _FITS, ids=["fg", "fg-robust", "cox"])
def test_nearly_collinear_identified_columns_fit_with_the_right_standard_errors(make):
    """[x, x + 1e-5 z, w] is full rank. Its fit gives the coefficients and
    standard errors of the equivalent design [x, 1e-5 z, w] mapped back,
    with no warning."""
    rng = np.random.default_rng(712)
    n = 420
    x, z, w = rng.normal(size=(3, n))
    latent = np.array([rng.exponential(np.exp(-0.42 * x)), rng.exponential(1.75, n),
                       rng.exponential(2.6, n)])  # fmt: skip
    e = np.array([1, 2, 0])[latent.argmin(0)]
    t = latent.min(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = make().fit(np.c_[x, x + 1e-5 * z, w], t, e)
        ref = make().fit(np.c_[x, 1e-5 * z, w], t, e)
    A = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    se = np.sqrt(np.diag(A @ ref.var_ @ A.T))
    assert m.converged_
    np.testing.assert_allclose(m.se_, se, rtol=1e-4)
    np.testing.assert_allclose(m.coef_, A @ ref.coef_, atol=1e-6 * se.max())


def test_separation_along_two_columns_is_not_reported_as_dependence():
    """Separation along x0 - x1 (30 subjects) is full rank: the fit runs."""
    z = np.array([-2, 0, 1, 1, 2, 3, 4, -4, -3, -2, -1, 0, 1, 2,
                  -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 0, 1, -1, 2, -2.0])  # fmt: skip
    g = np.arange(z.size) < 14
    X = np.c_[z + g, z]
    t = np.where(np.arange(z.size) < 7, 1.0, 4.0)
    e = np.where(t == 1, 1, np.resize([2, 0], len(t)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for make in _FITS:
            make().fit(X, t, e)


def test_robust_covariance_of_nearly_collinear_columns_maps_to_the_equivalent_design():
    """[u, u + v + 1e-5 w, v] is the design [u, v, w] in another basis. The
    sandwich is formed as B'B, so the robust covariance mapped back is
    positive definite and equals the fit on [u, v, w]; formed as
    I^-1 (U'U) I^-1 a contrast's variance came out negative near the cutoff."""
    rng = np.random.default_rng(5)
    n = 192
    u, v, w = rng.normal(size=(3, n))
    latent = np.array([rng.exponential(np.exp(-0.4 * u + 0.3 * v)), rng.exponential(2.0, n),
                       rng.exponential(2.5, n)])  # fmt: skip
    e = np.array([1, 2, 0])[latent.argmin(0)]
    t = latent.min(0)
    delta = 1e-5
    A = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, delta, 0.0]])  # beta_uvw = A @ beta
    ref = FineGrayRegression(robust_se=True).fit(np.c_[u, v, w], t, e)
    m = FineGrayRegression(robust_se=True).fit(np.c_[u, u + v + delta * w, v], t, e)
    mapped = A @ m.var_ @ A.T
    assert np.all(np.linalg.eigvalsh(0.5 * (mapped + mapped.T)) > 0.0)
    np.testing.assert_allclose(mapped, ref.var_, rtol=0, atol=1e-4 * np.abs(ref.var_).max())


@pytest.mark.parametrize("make", _FITS, ids=["fg", "fg-robust", "cox"])
def test_singular_information_at_the_stopping_point_warns_with_nan_se(make):
    """Every target event's subject received one of two treatments: the
    likelihood keeps increasing as both coefficients grow together. Iterated
    far enough, the information is singular where the iterations stop; the
    fit warns, reports converged_ False and NaN standard errors (it used to
    raise RuntimeError). Joint separation at the default gtol is a known issue."""
    X = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 1], [1, 0], [1, 0], [0, 1],
                  [0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [1, 0]], dtype=float)  # fmt: skip
    t = np.arange(1.0, 15.0)
    e = np.r_[np.ones(8, int), np.zeros(6, int)]
    with pytest.warns(ConvergenceWarning, match="information matrix is singular"):
        m = make().set_params(gtol=1e-9, max_iter=200).fit(X, t, e)
    assert not m.converged_
    assert np.all(np.isnan(m.se_))


@pytest.mark.parametrize("make", _FITS, ids=["fg", "fg-robust", "cox"])
def test_separation_warning_names_the_column_that_separates_on_its_own(make):
    """Every target event before the last carrier's is a carrier's, so the
    binary column separates on its own while the fitted predictor does not:
    the warning names the column instead of the fitted predictor."""
    X = np.array([[1, -1], [1, 1], [1, 0], [0, 5], [0, -2], [0, 1], [0, 2], [0, 0]], dtype=float)
    t = np.array([1, 2, 4, 5, 5, 6, 7, 8], dtype=float)
    e = np.array([1, 1, 1, 1, 0, 1, 0, 0])
    with pytest.warns(ConvergenceWarning, match=r"coefficient 0 \(each on its own\)"):
        make().fit(X, t, e)


@pytest.mark.parametrize("make", _FITS, ids=["fg", "fg-robust", "cox"])
def test_design_with_as_many_columns_as_subjects_raises_without_a_decomposition(make):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(6, 8))
    t = np.arange(1.0, 7.0)
    e = np.array([1, 2, 1, 0, 1, 0])
    with pytest.raises(ValueError, match="it has 8 columns and"):
        make().fit(X, t, e)


@pytest.mark.parametrize("make", _FITS, ids=["fg", "fg-robust", "cox"])
def test_rank_check_centred_year_powers_fit_and_names_only_the_dependence(make):
    """Uncentred calendar-year cubics raise (as in crr); centred, they fit.
    With an approximate duplicate next to unrelated columns, only the
    duplicate pair is named."""
    rng = np.random.default_rng(0)
    n = 500
    year, age = rng.uniform(2001, 2021, n), rng.normal(60, 10, n)
    t, e = rng.exponential(1, n), rng.choice([0, 1, 2], n, p=[0.3, 0.5, 0.2])
    with pytest.raises(ValueError, match="centr"):
        make().fit(np.c_[year, year**2, year**3, age], t, e)
    yc = year - 2011
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make().fit(np.c_[yc, yc**2, yc**3, age], t, e)
    m = 400
    sex, age = rng.integers(0, 2, m).astype(float), rng.normal(60, 10, m)
    X = np.c_[
        sex,
        age,
        rng.normal(27, 4, m),
        age * (1 + 1e-7 * rng.normal(size=m)),
        rng.normal(130, 15, m),
    ]
    t, e = rng.exponential(1, m), rng.choice([0, 1, 2], m)
    with pytest.raises(ValueError, match=r"column\(s\) 1, 3 are"):
        make().fit(X, t, e)


def test_line_search_takes_the_full_step_when_the_predicted_decrease_is_rounding():
    """Near the maximum the predicted decrease of a Newton step can be below
    the rounding of the objective; the sufficient-decrease test then passes
    a halved step that leaves the objective unchanged, and the iterations
    crawled at the maximum. The full step is taken when it is within rounding."""
    from comprisk._risk_sets import _armijo_step

    nll = 1234.5
    step = np.array([1e-9])
    score = np.array([-1e-8])  # predicted decrease 1e-17, below 1e-12 * nll

    def evaluate(b):  # the full step lands one ulp up, every halved one exactly on nll
        return (np.nextafter(nll, np.inf) if b[0] == step[0] else nll), score, np.eye(1)

    beta, *_ = _armijo_step(evaluate, np.zeros(1), nll, score, step)
    assert beta[0] == step[0]


def test_cox_on_a_rare_binary_converges_at_the_optimum():
    """A binary covariate present in 3 of 200 subjects (one a target event):
    the fit used to crawl at the maximum on round-off and report converged_
    False after 25 iterations, with the coefficients already at coxph's."""
    d = pd.read_csv(FIXTURES_DIR / "csc_round_off_stall.csv")
    X = d.drop(columns=["time", "status"]).to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = CauseSpecificCox().fit(X, d.time.to_numpy(), d.status.to_numpy())
    assert m.converged_ and m.n_iter_ <= 6
    # survival::coxph(ties = "breslow")
    coef = [0.681619088688337, -0.669126185745893, 0.366217175942569, -0.273421635937442]
    se = [0.121294773465106, 0.228176379559355, 0.207398439809179, 1.01050595015667]
    np.testing.assert_allclose(m.coef_, coef, rtol=0, atol=1e-8)
    np.testing.assert_allclose(m.se_, se, rtol=1e-7)


# ---------------------------------------------------------------------------
# contrast_var: a contrast's variance without the stored matrix
# ---------------------------------------------------------------------------


def _near_dependent_contrast_case(n=500, scale=3.0, delta=0.00014):
    """A constructed cohort: columns ``u`` and ``scale*u + delta*v``; the
    contrast ``[1, scale]`` is the ``u`` effect of the equivalent design
    ``[u, v]``, whose robust variance is ``(2/(n-2))**2 / (u @ u)``."""
    rng = np.random.default_rng(1)
    u = np.r_[(rng.uniform(0.5, 1.5, (n - 2) // 2)[:, None] * [-1, 1]).ravel(), 0.0, 0.0]
    v = np.r_[np.zeros(n - 2), -1.0, 1.0]
    t = np.r_[np.ones(n - 2), 2.0, 2.0]
    e = np.r_[np.ones(n - 2, dtype=int), 0, 0]
    return np.c_[u, scale * u + delta * v], t, e, (2 / (n - 2)) ** 2 / (u @ u)


def test_contrast_var_near_dependent_robust():
    X, t, e, ref = _near_dependent_contrast_case()
    m = FineGrayRegression(robust_se=True).fit(X, t, e)
    c = np.array([1.0, 3.0])
    assert m.converged_
    # c @ var_ @ c rounds this direction away (-1.5e-8 on one machine)
    np.testing.assert_allclose(m.contrast_var(c), ref, rtol=1e-6)


@pytest.mark.parametrize("robust", [False, True])
def test_contrast_var_matches_var_on_ordinary_data(robust):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 4))
    t = rng.exponential(size=300)
    e = rng.choice([0, 1, 2], size=300)
    m = FineGrayRegression(robust_se=robust).fit(X, t, e)
    np.testing.assert_allclose(m.contrast_var(np.eye(4)), m.var_, rtol=1e-12, atol=1e-15)
    c = np.array([1.0, -1.0, 0.5, 0.0])
    np.testing.assert_allclose(m.contrast_var(c), c @ m.var_ @ c, rtol=1e-12)
    with pytest.raises(ValueError, match="4 columns"):
        m.contrast_var(np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        m.contrast_var(np.array([1.0, np.nan, 0.0, 0.0]))


def test_contrast_var_survives_save_and_falls_back_without_factors(tmp_path):

    X, t, e, _ = _near_dependent_contrast_case()
    m = FineGrayRegression(robust_se=True).fit(X, t, e)
    path = tmp_path / "m.crm"
    m.save(path)
    m2 = load(path)
    c = np.array([1.0, 3.0])
    assert m2.contrast_var(c) == m.contrast_var(c)
    # a model from an earlier version has no factors: the stored matrix
    m2._state.var_information = None
    assert m2.contrast_var(c) == c @ m2.var_ @ c


# ---------------------------------------------------------------------------
# separation along a combination of columns (a constructed example)
# ---------------------------------------------------------------------------

_JOINT_X = np.array(
    [[1, 0], [0, 1], [1, 0], [1, 0], [0, 1], [1, 0], [1, 0], [0, 1],
     [0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [1, 0]],
    dtype=float,
)  # fmt: skip
_JOINT_T = np.arange(1.0, 15.0)
_JOINT_E = np.r_[np.ones(8, dtype=int), np.zeros(6, dtype=int)]


@pytest.fixture
def joint_check_on(monkeypatch):
    """Build every FineGrayRegression and CauseSpecificCox in the test with
    ``separation_check="thorough"`` (the opt-in linear-program check)."""
    for cls in (FineGrayRegression, CauseSpecificCox):
        defaults = {**cls.__init__.__kwdefaults__, "separation_check": "thorough"}
        monkeypatch.setattr(cls.__init__, "__kwdefaults__", defaults)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("gtol", [1e-6, 1e-9])
@pytest.mark.parametrize(
    "make",
    [
        lambda g: FineGrayRegression(gtol=g, max_iter=100),
        lambda g: FineGrayRegression(gtol=g, max_iter=100, robust_se=True),
        lambda g: CauseSpecificCox(gtol=g, max_iter=100),
    ],
)
def test_joint_separation_warns(make, gtol):
    with pytest.warns(ConvergenceWarning, match="keeps increasing|singular"):
        make(gtol).fit(_JOINT_X, _JOINT_T, _JOINT_E)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("seed", range(5))
def test_joint_separation_with_noise_column_never_silent(seed):
    X = np.c_[_JOINT_X, np.random.default_rng(seed).normal(size=14)]
    for model in (FineGrayRegression(max_iter=100), CauseSpecificCox(max_iter=100)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X, _JOINT_T, _JOINT_E)
        assert any(issubclass(w.category, ConvergenceWarning) for w in caught)


def _fixture(name):
    v = np.loadtxt(Path(__file__).parent / "fixtures" / name, delimiter=",", skiprows=1)
    return v[:, 3:], v[:, 0], v[:, 1].astype(int)


@pytest.mark.usefixtures("joint_check_on")
def test_near_separated_but_finite_fit_does_not_warn():
    """An 11-row example: three non-collinear event rows in one
    risk set rule out separation; the maximum is finite (about 22.33)."""
    X, t, e = _fixture("near_separated_finite.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = FineGrayRegression(max_iter=100).fit(X, t, e)
    assert m.converged_
    np.testing.assert_allclose(m.coef_, 22.328, atol=0.01)


_JOINT = "keeps increasing along a combination of the columns"


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("max_iter", [3, 25, 100])
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_joint_separation_warns_whether_or_not_the_fit_converged(model, max_iter):
    """Two constructed examples (14 people, and 37 people missed by
    the earlier Newton-step check), separated only jointly."""
    X37, t37, e37 = _fixture("joint_separated_37.csv")
    for X, t, e in ((_JOINT_X, _JOINT_T, _JOINT_E), (X37, t37, e37)):
        with pytest.warns(ConvergenceWarning, match=_JOINT):
            model(max_iter=max_iter).fit(X, t, e)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_factor_whose_reference_level_has_no_target_event_warns(model, seed):
    """Two dummies of a three-level factor with no target event at the
    reference level: neither dummy separates on its own, both together do."""
    rng = np.random.default_rng(seed)
    n = 60
    lev = rng.choice(3, n, p=[0.3, 0.35, 0.35])
    age = rng.normal(60, 10, n).round()
    t = rng.integers(1, 12, n).astype(float)
    e = rng.choice([0, 1, 2], n, p=[0.3, 0.4, 0.3])
    e[(lev == 0) & (e == 1)] = 2
    X = np.c_[lev == 1, lev == 2, age].astype(float)
    with pytest.warns(ConvergenceWarning, match="keeps increasing"):
        model(max_iter=100).fit(X, t, e)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("seed", [0, 12, 24])
def test_joint_separation_with_censoring_strata_warns(seed):
    """Three censoring strata, one censored last so its G reaches 0: the
    competing-event part of each risk set is checked per stratum."""
    rng = np.random.default_rng(seed)
    n = 60
    g = rng.integers(0, 3, n)
    t = rng.integers(1, 10, n).astype(float)
    e = rng.choice([0, 1, 2], n, p=[0.35, 0.35, 0.3])
    last = np.flatnonzero(g == 0)[np.argmax(t[g == 0])]
    t[last], e[last] = t.max() + 1, 0
    lev = rng.choice(3, n)
    e[(lev == 0) & (e == 1)] = 2
    X = np.c_[lev == 1, lev == 2, rng.normal(size=n)].astype(float)
    with pytest.warns(ConvergenceWarning, match="keeps increasing"):
        FineGrayRegression(max_iter=100).fit(X, t, e, cengroup=g)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_sentinel_value_in_a_finite_fit_does_not_warn_of_separation(model):
    """A lab value coded 999999999 for two censored subjects, in a fit with a
    finite maximum (the Newton-step check warned on such sentinel values)."""
    rng = np.random.default_rng(1)
    n = 40
    lab = rng.normal(1.0, 0.3, n).round(2)
    k = rng.integers(0, n, 2)
    lab[k] = 999999999.0
    X = np.c_[lab, rng.binomial(1, 0.3, n), rng.normal(60, 10, n).round()]
    t = rng.integers(1, 8, n).astype(float)
    e = rng.choice([0, 1, 2], n, p=[0.4, 0.35, 0.25])
    t[k], e[k] = 8.0, 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(max_iter=100).fit(X, t, e)
    assert not any("keeps increasing" in str(w.message) for w in caught)


@pytest.mark.usefixtures("joint_check_on")
def test_separation_program_scales_beyond_pairs(monkeypatch):
    """n = 4000 with a jointly separated factor: the program has O(n) rows,
    not one per event and risk-set member (millions of pairs here)."""
    import comprisk._separation as sep

    seen = []
    program = sep._program

    def spy(Z, rs):
        out = program(Z, rs)
        seen.append((out[1].shape[0], out[2]))
        return out

    monkeypatch.setattr(sep, "_program", spy)
    rng = np.random.default_rng(1)
    n = 4000
    lev = rng.choice(3, n)
    t = rng.exponential(5, n).round(2) + 0.01
    e = rng.choice([0, 1, 2], n, p=[0.4, 0.35, 0.25])
    e[(lev == 0) & (e == 1)] = 2
    X = np.c_[lev == 1, lev == 2].astype(float)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        FineGrayRegression(max_iter=100).fit(X, t, e)
    ((rows, npairs),) = seen
    assert npairs > 1e6 and rows < 3 * n


def _early_censored_reference(rng, n, ref=0.0):
    """Every target event has a + b = 1; the one subject at the reference
    level (a + b = ``ref``) is censored at time 2, so it is in one risk set."""
    time = np.r_[1, 2, rng.integers(3, 60, n - 2)]
    event = np.r_[1, 0, rng.choice([0, 1, 2], n - 2, p=[0.13, 0.65, 0.22])]
    age = rng.integers(20, 85, n)
    level = np.r_[1, 0, rng.choice([1, 2], n - 2)]
    X = np.c_[level == 1, level == 2, age].astype(float)
    X[1, 0] = ref
    return X, time, event


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_one_strict_comparison_among_many_pairs_warns(model):
    """An example: 17,000 subjects, about 1e8 event and risk-set
    pairs, and (1, 1, 0) separates through one comparison only (the mean gap
    per pair, 2e-8, was compared to a cutoff of 1e-7 and the warning lost)."""
    rng = np.random.default_rng(506711)
    rng.choice(4)  # an unused draw, kept so that the data stay the same
    n = 17000
    X, t, e = _early_censored_reference(rng, n)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        model(max_iter=100).fit(X, t, e)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize(
    "model",
    [lambda: FineGrayRegression(max_iter=100, robust_se=True), CauseSpecificCox],
    ids=["FineGrayRegression", "CauseSpecificCox"],
)
def test_one_strict_pair_at_n_20000_warns(model):
    """An example: the only reference-level subject is
    censored just after the first target event (fit converged, no warning)."""
    rng = np.random.default_rng(3)
    n = 20000
    lev = rng.choice([1, 2], n)
    t = rng.exponential(5, n) + 0.01
    e = rng.choice([0, 1, 2], n, p=[0.4, 0.35, 0.25])
    ref = rng.choice(np.flatnonzero(e != 1))
    lev[ref], e[ref] = 0, 0
    t[ref] = np.sort(t[e == 1])[0] + 1e-6
    X = np.c_[lev == 1, lev == 2, rng.normal(size=n)].astype(float)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        model().fit(X, t, e)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_one_small_strict_comparison_warns(model):
    """The same with 2,000 subjects and the reference subject at a + b = 0.99:
    one gap of 0.01 among about 1.6e6 pairs."""
    X, t, e = _early_censored_reference(np.random.default_rng(1), 2000, ref=0.99)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        model(max_iter=100).fit(X, t, e)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_columns_differing_for_one_early_censored_subject_warn(model):
    """A 301-person example: two columns differ by 1 only for a
    subject censored at time 2, so (1, -1) separates through the two events at
    time 1 alone (the fit stopped at +-13, standard errors 8192, no warning)."""
    j = np.arange(1, 150)
    tail = np.where(j % 13 == 0, 2, np.where(j % 5 == 0, 0, 1))
    t = np.r_[1, 1, 2, np.repeat((j + 2) // 2 + 2, 2)]
    e = np.r_[1, 1, 0, np.repeat(tail, 2)]
    age = 55 + np.r_[0, 0, 0, np.repeat(12 * (j % 11 == 0) + 2 * (tail == 1) + j % 7, 2)]
    amount = 10000 + 100 * (age % 19)
    adjusted = amount + (np.arange(t.size) == 2)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        model(gtol=1e-4).fit(np.c_[amount, adjusted], t, e)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("offset", [1e-8, 1e-9])
def test_finite_fit_near_a_separating_direction_does_not_stall(monkeypatch, offset):
    """A finite example: two early controls on either side of
    total - a - b, one by ``offset``, so the optimum is 0 within tolerance; the
    refinement solve stalled (22 s to over 10 min) before solves had limits."""
    import time

    import comprisk._separation as sep

    calls = []
    linprog = sep.linprog

    def spy(*args, options, **kwargs):
        calls.append(options)
        return linprog(*args, options=options, **kwargs)

    monkeypatch.setattr(sep, "linprog", spy)
    X, t, e = _near_total(offset)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CauseSpecificCox(gtol=1e-4, max_iter=100).fit(X, t, e)
    assert time.perf_counter() - start < 10.0
    assert not any(_JOINT in str(w.message) or _UNFINISHED in str(w.message) for w in caught)
    assert calls and all("maxiter" in o and "time_limit" in o for o in calls)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.slow
@pytest.mark.parametrize("eps", [1e-9, 1e-10])
def test_finite_fit_near_a_separating_factor_does_not_stall(eps):
    """A finite 20,000-person example (one late target event at
    (0, 1 - eps)): the first solve stalled (over 60 s); now about 1 s."""
    import time

    n = 20000
    rng = np.random.default_rng(900 + n % 997)
    t = rng.weibull(1.3, n) * 6 + 0.01
    e = rng.choice([0, 1, 2], n, p=[0.45, 0.33, 0.22])
    cl = rng.choice([0, 1], n)
    j = rng.choice(np.flatnonzero(e != 1))
    e[j] = 0
    t[j] = np.sort(t[e == 1])[0] + 1e-7
    a = (cl == 0).astype(float)
    b = (cl == 1).astype(float)
    a[j] = b[j] = 0.0
    events = np.flatnonzero(e == 1)
    i = events[np.argsort(t[events])[int(0.9 * events.size)]]
    a[i], b[i] = 0.0, 1.0 - eps
    X = np.c_[a, b, rng.normal(60, 10, n).round()]
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FineGrayRegression(robust_se=True).fit(X, t, e)
    assert time.perf_counter() - start < 30.0
    assert not any(_JOINT in str(w.message) for w in caught)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.slow
def test_finite_compositional_fit_near_a_separating_direction_does_not_stall():
    """A finite 20,000-person example (three shares summing to 1,
    one early control 1e-9 above that, 12 censoring strata): the tight solves
    ran to their own limits, 23.5 s each, 50 s in all; now one check deadline."""
    import time

    n = 20_000
    rng = np.random.default_rng(1199)
    X = rng.normal(size=(n, 8))
    t = 10 + rng.lognormal(2.9, 0.65, n)
    e = rng.choice(3, n, p=[0.38, 0.39, 0.23])
    site = rng.integers(0, 12, n)
    rng.dirichlet([2, 3, 5], size=n)  # an unused draw, kept so that the data stay the same
    X[:, :3] = rng.multinomial(16, [0.23, 0.35, 0.42], size=n) / 16
    t[:3], e[:3] = [5, 6, 7], [1, 0, 0]
    X[1, :3] *= 0.75
    X[2, :3] *= 1 + 1e-9
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FineGrayRegression(robust_se=True).fit(X, t, e, cengroup=site)
    assert time.perf_counter() - start < 20.0
    assert not any(_JOINT in str(w.message) or _UNFINISHED in str(w.message) for w in caught)


_UNFINISHED = "did not finish"


def _limit_solves(monkeypatch, which):
    """Make the separation program's solves for which ``which(options, b_ub)``
    holds stop at a limit (status 1) without running; record every solve."""
    from scipy.optimize import OptimizeResult

    import comprisk._separation as sep

    calls = []
    linprog = sep.linprog

    def fake(c, *, A_ub, b_ub, bounds, method, options):
        tight = "primal_feasibility_tolerance" in options
        refine = bool(np.any(b_ub))
        calls.append((method + ("" if options.get("presolve", True) else "-nopre"), tight, refine))
        if which(options, b_ub):
            return OptimizeResult(status=1, x=None, nit=0, message="limit (test)")
        return linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method=method, options=options)

    monkeypatch.setattr(sep, "linprog", fake)
    return calls


def _tight(options, b_ub):
    return "primal_feasibility_tolerance" in options


def _near_total(offset, n=2000):
    """A 2,000-person design: two early controls on either side of
    total - a - b, one by ``offset`` (finite for ``offset`` > 0)."""
    rng = np.random.default_rng(7211)
    t = np.r_[5.0, 6.0, 8.0, rng.integers(10, 130, n - 3)]
    e = np.r_[1, 0, 0, rng.choice([0, 1, 2], n - 3, p=[0.27, 0.46, 0.27])]
    a = rng.integers(50, 150, n).astype(float)
    b = rng.integers(20, 80, n).astype(float)
    total = a + b
    total[1] -= 1.0
    total[2] += offset
    return np.c_[a, b, total], t, e


def _one_strict_pair_20000():
    """The data of :func:`test_one_strict_pair_at_n_20000_warns`."""
    rng = np.random.default_rng(3)
    n = 20000
    lev = rng.choice([1, 2], n)
    t = rng.exponential(5, n) + 0.01
    e = rng.choice([0, 1, 2], n, p=[0.4, 0.35, 0.25])
    ref = rng.choice(np.flatnonzero(e != 1))
    lev[ref], e[ref] = 0, 0
    t[ref] = np.sort(t[e == 1])[0] + 1e-6
    return np.c_[lev == 1, lev == 2, rng.normal(size=n)].astype(float), t, e


_SEPARATED = {
    "joint 14": lambda: (_JOINT_X, _JOINT_T, _JOINT_E),
    "joint 37": lambda: _fixture("joint_separated_37.csv"),
    "one small strict 2000": lambda: _early_censored_reference(
        np.random.default_rng(1), 2000, ref=0.99
    ),
    "one strict pair 20000": _one_strict_pair_20000,
    "exact total 2000": lambda: _near_total(0.0),
}


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("data", list(_SEPARATED), ids=list(_SEPARATED))
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_separation_warns_when_the_tight_solver_stops_at_its_limit(monkeypatch, model, data):
    """Tight solver at its limit: the direction of highs-ds without presolve,
    refined at the default tolerance, is checked and warns."""
    calls = _limit_solves(monkeypatch, _tight)
    X, t, e = _SEPARATED[data]()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(max_iter=100).fit(X, t, e)
    assert any(_JOINT in str(w.message) for w in caught)
    assert not any(_UNFINISHED in str(w.message) for w in caught)
    assert calls[:2] == [("highs-ds", True, False), ("highs-ds-nopre", False, False)]
    assert ("highs-ds", False, True) in calls  # refined at the default tolerance
    assert all(r and not tight for _, tight, r in calls[2:])


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_separation_warns_when_the_refinement_stops_at_its_limit(monkeypatch, model):
    """Refinement at its limit: the unrefined direction is checked."""
    calls = _limit_solves(monkeypatch, lambda options, b_ub: bool(np.any(b_ub)))
    X, t, e = _early_censored_reference(np.random.default_rng(1), 2000, ref=0.99)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        model(max_iter=100).fit(X, t, e)
    assert calls == [("highs-ds", True, False), ("highs-ds", True, True)]


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("offset", [1e-8, 1e-9, 1e-10])
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_finite_fit_stays_silent_when_the_tight_solver_stops_at_its_limit(
    monkeypatch, model, offset
):
    calls = _limit_solves(monkeypatch, _tight)
    X, t, e = _near_total(offset)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(gtol=1e-4, max_iter=100).fit(X, t, e)
    assert not any(_JOINT in str(w.message) or _UNFINISHED in str(w.message) for w in caught)
    assert ("highs-ds-nopre", False, False) in calls
    assert not any(r and tight for _, tight, r in calls)


@pytest.mark.usefixtures("joint_check_on")
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_check_that_does_not_finish_says_so(monkeypatch, model):
    """Every solver at a limit: a warning that the check did not finish, and
    no separation claimed either way."""
    calls = _limit_solves(monkeypatch, lambda options, b_ub: True)
    X37, t37, e37 = _fixture("joint_separated_37.csv")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(max_iter=100).fit(X37, t37, e37)
    messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert any(_UNFINISHED in m and "was not checked" in m for m in messages)
    assert not any(_JOINT in m for m in messages)
    assert [m for m, _, _ in calls] == ["highs-ds", "highs-ds-nopre", "highs-ds", "highs-ipm"]


@pytest.mark.usefixtures("joint_check_on")
def test_check_deadline_is_shared_by_its_solves(monkeypatch):
    """One deadline per check: the tight solver gets only its share, and once
    the deadline has passed no solver is started and the check says so."""
    import comprisk._separation as sep

    limits, units = [], []
    linprog, unit = sep.linprog, sep._unit

    def spy(*args, options, **kwargs):
        limits.append(options)
        return linprog(*args, options=options, **kwargs)

    def spy_unit(A):
        units.append(unit(A))
        return units[-1]

    monkeypatch.setattr(sep, "linprog", spy)
    monkeypatch.setattr(sep, "_unit", spy_unit)
    X, t, e = _early_censored_reference(np.random.default_rng(1), 2000, ref=0.99)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        FineGrayRegression(max_iter=100).fit(X, t, e)
    (u,) = units
    assert len(limits) == 2  # the first solve and its refinement, both tight
    assert all(o["time_limit"] <= sep._TIGHT[0] + sep._TIGHT[1] * u for o in limits)
    limits.clear()
    monkeypatch.setattr(sep, "_BUDGET", (0.0, 0.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FineGrayRegression(max_iter=100).fit(X, t, e)
    assert not limits
    assert any(_UNFINISHED in str(w.message) for w in caught)
    assert not any(_JOINT in str(w.message) for w in caught)


@pytest.mark.usefixtures("joint_check_on")
def test_solves_share_one_deadline_on_a_fake_clock(monkeypatch):
    """Every solve runs to the time it is granted (a fake clock): the grants
    add up to the check's budget, not to a budget per solve."""
    import types

    from scipy.optimize import OptimizeResult

    import comprisk._separation as sep

    clock = [0.0]
    grants, units = [], []
    unit = sep._unit

    def fake(c, *, A_ub, b_ub, bounds, method, options):
        grants.append(options["time_limit"])
        clock[0] += options["time_limit"]
        return OptimizeResult(status=1, x=None, nit=0, message="limit (test)")

    def spy_unit(A):
        units.append(unit(A))
        return units[-1]

    monkeypatch.setattr(sep, "time", types.SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(sep, "linprog", fake)
    monkeypatch.setattr(sep, "_unit", spy_unit)
    X, t, e = _near_total(1e-9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CauseSpecificCox(gtol=1e-4, max_iter=100).fit(X, t, e)
    (u,) = units
    budget = sep._BUDGET[0] + sep._BUDGET[1] * u
    share = sep._TIGHT[0] + sep._TIGHT[1] * u
    # the tight solver's share, then the rest for highs-ds without presolve
    np.testing.assert_allclose(grants, [share, budget - share])
    assert any(_UNFINISHED in str(w.message) for w in caught)


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("robust", [False, True])
def test_singular_information_leaves_every_variance_undefined(robust, order):
    """Flat along x1 + x2: the information's smallest eigenvalue is rounding
    (-6e-16 or +6e-17 by platform and layout of X), so its sign cannot decide."""
    X, t, e = _fixture("joint_singular.csv")
    X = np.asarray(X, order=order)
    with pytest.warns(ConvergenceWarning, match="information matrix is singular"):
        m = FineGrayRegression(max_iter=200, gtol=1e-12, robust_se=robust).fit(X, t, e)
    assert not m.converged_
    assert np.isnan(m.var_).all() and np.isnan(m.se_).all()
    assert np.isnan(m.contrast_var(np.array([1.0, 0.0, 0.0])))


def test_singular_information_is_decided_on_the_whole_recomputed_block():
    """On a recomputed information (columns at unit curvature,
    _rechecked_information) singular means the smallest eigenvalue of the whole
    block is at most eps, not a small diagonal entry: two directions of
    curvature 1e-13 whose difference has 1e-18 are singular, 1e-14 is not
    (#398). An information that was not recomputed is singular only when it or
    its inverse is not usable."""
    from comprisk.fine_gray import (
        _RECHECK_BELOW,
        _SINGULAR_TOL,
        _inverse_information,
        _unresolved_curvature,
    )

    for gap, singular in [(1e-18, True), (-1e-17, True), (0.0, True), (1e-14, False)]:
        info = np.array([[1e-13, 1e-13 - gap], [1e-13 - gap, 1e-13]])
        assert _unresolved_curvature(info, _inverse_information(info), True) is singular
    # the weak pair next to strong directions (Crux, #398): an eigenvalue of
    # the whole matrix is resolved only to eps times its largest, so it can
    # come out 4.65e-16 or -1.83e-16 by order; the decision may not
    a, x, h = 1e-13, 1.2e-13, 1.05
    b = a - 1e-18
    J = np.array([[a, b, x, x], [b, a, x, x], [x, x, h, 0], [x, x, 0, 4 - h - 2 * a]])
    for order in ([0, 1, 2, 3], [2, 3, 0, 1], [3, 0, 2, 1]):
        Jo = J[np.ix_(order, order)]
        assert _unresolved_curvature(Jo, _inverse_information(Jo), True) is True
    J[0, 1] = J[1, 0] = a - 1e-14
    assert _unresolved_curvature(J, _inverse_information(J), True) is False
    well = np.array([[2.0, 0.5], [0.5, 1.0]])
    assert _unresolved_curvature(well, _inverse_information(well), False) is False
    assert np.finfo(np.float64).eps == _SINGULAR_TOL
    assert np.finfo(np.float64).eps ** 0.5 == _RECHECK_BELOW


@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_joint_separation_check_is_off_by_default(monkeypatch, model):
    """By default the linear-program check never runs: a jointly separated
    design gives neither its warning nor the 'did not finish' warning."""
    import comprisk.fine_gray as fg

    def fail(*args, **kwargs):
        raise AssertionError("jointly_separated ran with the check off")

    monkeypatch.setattr(fg, "jointly_separated", fail)
    assert model().separation_check == "basic"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(max_iter=100).fit(_JOINT_X, _JOINT_T, _JOINT_E)
    assert not any(_JOINT in str(w.message) or _UNFINISHED in str(w.message) for w in caught)


@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_joint_separation_check_on_warns_where_default_is_silent(model):
    """The opt-in check warns on a jointly separated design; the same fit
    with the default checks only does not."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(max_iter=100).fit(_JOINT_X, _JOINT_T, _JOINT_E)
    assert not any(_JOINT in str(w.message) for w in caught)
    with pytest.warns(ConvergenceWarning, match=_JOINT):
        model(max_iter=100, separation_check="thorough").fit(_JOINT_X, _JOINT_T, _JOINT_E)


def test_separation_check_survives_save_and_old_models_load_with_basic(tmp_path):
    x, time, event = two_group_data()
    m = FineGrayRegression(separation_check="thorough").fit(x[:, None], time, event)
    m.save(tmp_path / "on.crm")
    assert load(tmp_path / "on.crm").separation_check == "thorough"
    old = load(FIXTURES_DIR / "fg_v0_11_0.crm")  # saved before the option existed
    assert old.separation_check == "basic"
    assert old.get_params()["separation_check"] == "basic"


@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_separation_check_rejects_unknown_values(model):
    with pytest.raises(ValueError, match="separation_check must be 'basic' or 'thorough'"):
        model(separation_check=True).fit(_JOINT_X, _JOINT_T, _JOINT_E)


@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_iteration_limit_warning_suggests_the_thorough_check(model):
    with pytest.warns(ConvergenceWarning, match="separation_check='thorough'"):
        model(max_iter=2).fit(_JOINT_X, _JOINT_T, _JOINT_E)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model(max_iter=2, separation_check="thorough").fit(_JOINT_X, _JOINT_T, _JOINT_E)
    assert not any("separation_check=" in str(w.message) for w in caught)


def test_model_pickled_by_0_11_0_gets_basic_separation_check(tmp_path):
    """A 0.11.0 pickle has no separation_check: get_params, repr, clone, save and refit work."""
    from sklearn.base import clone

    model = pickle.loads((FIXTURES_DIR / "fg_v0_11_0_cancel.pkl").read_bytes())
    assert model.get_params()["separation_check"] == "basic"
    repr(model)
    assert clone(model).separation_check == "basic"
    model.save(tmp_path / "resaved.crm")
    assert load(tmp_path / "resaved.crm").separation_check == "basic"


# --- the information recomputed on rotated columns (_rechecked_information, #398)


def _competing(n, seed, lp):
    """Cause-1 times with linear predictor ``lp``, competing and censoring times."""
    rng = np.random.default_rng(seed)
    t1 = rng.exponential(1 / np.exp(lp))
    t2 = rng.exponential(1.0, n)
    c = rng.exponential(2.0, n)
    t = np.minimum(np.minimum(t1, t2), c)
    return t, np.where(t == t1, 1, np.where(t == t2, 2, 0))


def _quiet_fit(cls, X, t, e, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return cls(**kw).fit(X, t, e)


@pytest.mark.parametrize("robust", [False, True])
def test_contrast_along_a_near_duplicate_matches_the_reparametrised_fit(robust, tmp_path):
    """[u, 3u + 1e-4 v] is identified but nearly dependent, so the information
    is recomputed on rotated columns; c = [1, 3] is the coefficient of u in the
    fit on [u, v], plain and robust, also after saving and loading."""
    rng = np.random.default_rng(3)
    n = 600
    u, v = rng.normal(size=n), rng.normal(size=n)
    t, e = _competing(n, 4, 0.6 * u - 0.4 * v)
    m = _quiet_fit(
        FineGrayRegression, np.column_stack([u, 3 * u + 1e-4 * v]), t, e, robust_se=robust
    )
    assert m._state.var_basis is not None
    ref = _quiet_fit(FineGrayRegression, np.column_stack([u, v]), t, e, robust_se=robust)
    c = np.array([1.0, 3.0])
    np.testing.assert_allclose(m.contrast_var(c), ref.var_[0, 0], rtol=1e-6)
    m.save(tmp_path / "m.crm")
    assert load(tmp_path / "m.crm").contrast_var(c) == m.contrast_var(c)


@pytest.mark.parametrize("cls", [FineGrayRegression, CauseSpecificCox])
def test_two_near_dependent_pairs_match_the_reparametrised_fit(cls):
    """Two weak directions at once, [u, 3u + 1e-4 v, s, 2s - 3e-4 r]: the
    variances are those of the fit on [u, v, s, r] carried back."""
    rng = np.random.default_rng(5)
    n = 800
    u, v, s, r = rng.normal(size=(4, n))
    t, e = _competing(n, 6, 0.5 * u - 0.3 * v + 0.4 * s + 0.2 * r)
    X = np.column_stack([u, 3 * u + 1e-4 * v, s, 2 * s - 3e-4 * r])
    m = _quiet_fit(cls, X, t, e)
    Z = np.column_stack([u, v, s, r])
    # coefficients on X from those on Z: b_Z = M^-1 ... carried as X = Z @ T
    T = np.array([[1, 3, 0, 0], [0, 1e-4, 0, 0], [0, 0, 1, 2], [0, 0, 0, -3e-4]])
    ref = _quiet_fit(cls, Z, t, e)
    Ti = np.linalg.inv(T)
    want = Ti @ ref.var_ @ Ti.T
    np.testing.assert_allclose(m.var_, want, rtol=1e-6, atol=0)


def _recheck_at(X, t, e, coef, monkeypatch):
    """``(singular, short)`` of the recomputed information at a fixed ``coef``
    (in the unit of ``X``) of a FineGrayRegression on ``(X, t, e)``: whether it
    is singular, and the Newton decrement left there if a stop there counted
    as converged (:func:`~comprisk.fine_gray._stop_short`, None below
    gtol=1e-6). It does not depend on the path the iterations take."""
    import comprisk.fine_gray as fgm

    seen = {}
    newton = fgm._newton_raphson_fg

    def capture(X_fit, ctx, **kw):
        seen.update(X_fit=X_fit, ctx=ctx)
        return newton(X_fit, ctx, **kw)

    monkeypatch.setattr(fgm, "_newton_raphson_fg", capture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        FineGrayRegression(max_iter=1).fit(X, t, e)
    monkeypatch.undo()
    X_fit, ctx = seen["X_fit"], seen["ctx"]
    shift = fgm._working_units(X_fit, ctx.members)
    X_w = np.ldexp(np.where(ctx.members[:, None], X_fit, 0.0), shift)
    beta = np.asarray(coef, dtype=float)
    info = fgm._negative_log_pl(np.ldexp(beta, -shift), X_w, ctx)[2]
    info_r, basis, _, score = fgm._rechecked_information(beta, X_fit, ctx, info, shift)
    inv = fgm._inverse_information(info_r)
    singular = fgm._unresolved_curvature(info_r, inv, basis is not None)
    return singular, (None if singular else fgm._stop_short(True, score, inv, 1e-6))


def _two_flat_data():
    rng = np.random.default_rng(7)
    n = 4096
    z, y = np.ldexp(rng.integers(-(2**20), 2**20, size=(2, n)), -20)
    g = rng.integers(0, 3, n)  # 0 can have the event; 1 and 2 never do
    X = np.column_stack([15 + z, 15 - z - 2 * (g == 1), 5 + y, 5 - y - 2 * (g == 2)])
    t = np.where((g == 0) & (rng.uniform(size=n) < 0.5 + 0.1 * z), 1.0, 2.0)
    return X, t, (t == 1.0).astype(int)


def test_two_flat_directions_are_singular(monkeypatch):
    """Two groups that never have the event, each entering the sum of its own
    pair of columns: flat along both sums. Where one machine's iterations
    stopped, the recomputed information is singular. Where the iterations
    stop depends on rounding (#398), so that point is fixed here."""
    X, t, e = _two_flat_data()
    coef = [16.525756092515444, 16.305744834980736, 32.198457768003564, 32.22718091569952]
    assert _recheck_at(X, t, e, coef, monkeypatch) == (True, None)


@pytest.mark.parametrize("cls", [FineGrayRegression, CauseSpecificCox])
def test_separated_fit_converged_only_with_finite_standard_errors(cls):
    """Whatever path the iterations take on a separated design, a fit that
    reports converged_ has finite standard errors (the singular and the
    rounding-decided stops are not converged)."""
    X, t, e = _two_flat_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = cls(max_iter=200).fit(X, t, e)
    assert not m.converged_ or np.isfinite(m.se_).all()


def test_ordinary_fit_keeps_the_information_of_the_iterations():
    """Far from dependence nothing is recomputed: the variance is the inverse of
    the information the iterations returned, as before the recheck."""
    rng = np.random.default_rng(8)
    n = 400
    X = rng.normal(size=(n, 3))
    t, e = _competing(n, 9, X @ np.array([0.5, -0.2, 0.1]))
    m = _quiet_fit(FineGrayRegression, X, t, e)
    assert m._state.var_basis is None
    shift = m._state.var_shift
    np.testing.assert_array_equal(
        m._state.var_information, np.ldexp(m.information_, shift[:, None] + shift[None, :])
    )


@pytest.mark.parametrize("cls", [FineGrayRegression, CauseSpecificCox])
def test_little_information_off_a_near_duplicate_is_not_singular(cls):
    """x1 and x1 + 1e-4 z differ only in 5 subjects censored just after the first
    event: identified, with a true smallest curvature near 7e-14 (columns at
    unit curvature), which a cutoff on the assembled information took for
    singular. The variances are those of the fit on [x1, z, w] carried back."""
    rng = np.random.default_rng(0)
    n = 1000
    x1 = rng.normal(size=n)
    w = rng.integers(0, 2, n).astype(float)
    t, e = _competing(n, 1, 0.5 * x1 + 0.3 * w)
    first = np.min(t[e == 1])
    idx = rng.choice(n, 5, replace=False)
    t[idx], e[idx] = first + 1e-9, 0
    z = np.zeros(n)
    z[idx] = rng.choice([-1.0, 1.0], 5)
    m = _quiet_fit(cls, np.column_stack([x1, x1 + 1e-4 * z, w]), t, e, max_iter=200)
    ref = _quiet_fit(cls, np.column_stack([x1, z, w]), t, e, max_iter=200)
    M = np.array([[1, -1e4, 0], [0, 1e4, 0], [0, 0, 1]])
    np.testing.assert_allclose(m.var_, M @ ref.var_ @ M.T, rtol=1e-6)


def _separated_8192():
    rng = np.random.default_rng(0)
    n = 8192
    z = np.ldexp(rng.integers(-(2**23), 2**23, n), -23)
    live = rng.uniform(size=n) < 0.8
    X = np.column_stack((15 + z, 15 - z - 2 * ~live))
    t = np.where(live & (rng.uniform(size=n) < 0.5 + 0.15 * z), 1.0, 2.0)
    return X, t, (t == 1.0).astype(int)


def test_separated_fit_stopping_at_the_default_gtol_is_singular(monkeypatch):
    """Separated along x1 + x2 (the subjects that never have the event): where
    one machine's iterations stopped at the default gtol (coefficients near
    27) the curvature along it is about 3e-24 and the recomputed information
    is singular. Exact Newton steps can stop earlier (iteration 34, curvature
    8.4 times the cutoff), with finite standard errors (#398)."""
    X, t, e = _separated_8192()
    coef = [27.207592548597326, 26.884415019947564]
    assert _recheck_at(X, t, e, coef, monkeypatch) == (True, None)


@pytest.mark.parametrize("order", ["C", "F"])
def test_stop_decided_by_rounding_is_not_converged(order, monkeypatch):
    """joint_singular repeated 1000 times, at the point where the F-order fit
    stopped on one machine (iteration 31): the assembled score gave a Newton
    decrement of 2.8e-7, the recomputed one is 1.946e-5 (1.9461e-5 in 80
    digits), so a fit stopping there is not converged. End to end the fit is
    not converged in either order, whatever path it takes (#398)."""
    X, t, e = _fixture("joint_singular.csv")
    X = np.asarray(np.tile(X, (1000, 1)), order=order)
    t, e = np.tile(t, 1000), np.tile(e, 1000)
    coef = [31.4924835342351, 31.706668650297757, 0.3364271934782253]
    singular, short = _recheck_at(X, t, e, coef, monkeypatch)
    assert not singular and short == pytest.approx(1.946e-5, rel=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = FineGrayRegression(max_iter=200).fit(X, t, e)
    assert not m.converged_


def _stopping_at(monkeypatch, coef, n_iter=29):
    """Make the Newton iterations of both models stop at ``coef`` (in the unit
    of X) as converged, so what the fit reports there does not depend on the
    path the iterations take."""
    import comprisk.cause_specific_cox as cscm
    import comprisk.fine_gray as fgm

    def stop(X_fit, ctx, **kw):
        shift = fgm._working_units(X_fit, ctx.members)
        X_w = np.ldexp(np.where(ctx.members[:, None], X_fit, 0.0), shift)
        beta = np.asarray(coef, dtype=float)
        nll, score, info = fgm._negative_log_pl(np.ldexp(beta, -shift), X_w, ctx)
        return beta, score, info, nll, n_iter, True, shift

    monkeypatch.setattr(fgm, "_newton_raphson_fg", stop)
    monkeypatch.setattr(cscm, "_newton_raphson_fg", stop)


@pytest.mark.parametrize("order", ["C", "F"])
def test_separated_stop_with_resolved_curvature_is_converged(order, monkeypatch):
    """joint_singular at the point where the Fine-Gray iterations stop at the
    default gtol (iteration 29 on one machine): the recomputed decrement is
    9.73e-7 (80 digits) and the smallest eigenvalue of the unit-diagonal
    information, 1.8e-13, is resolved, so the fit is converged with finite
    standard errors and no warning; only the thorough check sees the
    separation (#398)."""
    X, t, e = _fixture("joint_singular.csv")
    X = np.asarray(X, order=order)
    _stopping_at(monkeypatch, [30.576089195438897, 30.790274311501452, 0.33642719347828715])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = FineGrayRegression(max_iter=200).fit(X, t, e)
    assert m.converged_ and np.isfinite(m.se_).all()
    with pytest.warns(ConvergenceWarning, match="keeps increasing"):
        FineGrayRegression(max_iter=200, separation_check="thorough").fit(X, t, e)


@pytest.mark.parametrize("cls", [FineGrayRegression, CauseSpecificCox])
def test_stop_the_recomputed_decrement_does_not_confirm_warns(cls, monkeypatch):
    """Both models, made to stop as converged at the point where the F-order
    iterations on joint_singular repeated 1000 times stopped on one machine:
    the recomputed decrement does not meet gtol, so the fit warns, is not
    converged, and keeps the standard errors of where it stopped (#398)."""
    X, t, e = _fixture("joint_singular.csv")
    X = np.asarray(np.tile(X, (1000, 1)), order="F")
    t, e = np.tile(t, 1000), np.tile(e, 1000)
    _stopping_at(monkeypatch, [31.4924835342351, 31.706668650297757, 0.3364271934782253], 31)
    with pytest.warns(ConvergenceWarning, match="does not meet gtol"):
        m = cls(max_iter=200).fit(X, t, e)
    assert not m.converged_ and np.isfinite(m.se_).all()


def _near_duplicate_low_weight(seed, d=3e-5):
    """A second copy of a column that differs by d only for five subjects
    censored just after the first cause-1 event: the model is identified,
    but the difference carries almost no information (#398)."""
    rng = np.random.default_rng(seed)
    n = 1000
    x1, w = rng.normal(size=n), rng.integers(0, 2, n).astype(float)
    t1 = rng.exponential(1 / np.exp(0.5 * x1 + 0.3 * w))
    t2, c = rng.exponential(1.0, n), rng.exponential(2.0, n)
    t = np.minimum(np.minimum(t1, t2), c)
    e = np.where(t == t1, 1, np.where(t == t2, 2, 0))
    idx = rng.choice(n, 5, replace=False)
    t[idx], e[idx] = np.min(t[e == 1]) + 1e-9, 0
    z = np.zeros(n)
    z[idx] = rng.choice([-1.0, 1.0], 5)
    return np.column_stack([x1, x1 + d * z, w]), t, e


def test_identified_stop_near_singular_is_converged(monkeypatch):
    """Where the iterations on an identified, nearly duplicated column stop
    (decrement 8.30e-10 at 80 digits, gtol 1e-9), the recomputed decrement
    agrees, so the fit is converged with no warning. With the rotation as a
    plain product it came out 1.39e-9 and the fit warned (#398)."""
    X, t, e = _near_duplicate_low_weight(2)
    _stopping_at(monkeypatch, [-16173.371169794738, 16173.912206477451, 0.3458762627049253], 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        m = CauseSpecificCox().fit(X, t, e)
    assert m.converged_ and np.isfinite(m.se_).all()


def test_rotation_keeps_the_digits_a_plain_product_cancels():
    """The rotation onto the eigenvectors of a near-singular information is
    a difference of nearly equal columns; it is computed as if in twice the
    working precision, so the one exact result below survives where a plain
    product rounds it to zero (#398)."""
    from comprisk.fine_gray import _rotate

    u = 2.0**-27
    X, basis = np.array([[1 + u, 1.0]]), np.array([[1 - u], [-1.0]])
    assert (X @ basis)[0, 0] == 0.0
    assert _rotate(X, basis)[0, 0] == -(2.0**-54)
