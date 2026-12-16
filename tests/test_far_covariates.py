"""Covariates far larger than their differences: two tied subjects at ``far``
hold the first risk set, the rest are at 0 or 1, and the fit is exact
(``beta = log 3``; the first risk set contributes ``-log 2``)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

import comprisk.penalized_fine_gray as pfg
from comprisk import CauseSpecificCox, FineGrayRegression, PenalizedFineGrayRegression, load
from comprisk._risk_sets import RiskSetContext, _median_ref, _psh_working, _shift_centre
from comprisk.fine_gray import (
    _build_event_time_grid,
    _km_censoring_left_limit,
    _negative_log_pl,
    _relative_linear,
)
from tests._fg_data import separation_data

TIME = np.array([0, 0, 1, 1, 2, 2, 2, 2, 2, 2], dtype=float)
EVENT = np.array([1, 0, 1, 1, 2, 0, 0, 2, 0, 0])
GROUP = np.array(["a", "a", "a", "a", "b", "a", "b", "a", "b", "a"])

BETA = np.log(3.0)
LOGLIK = -np.log(2.0) + BETA - 2.0 * np.log(12.0)
CIF0 = -np.expm1(-0.5)
MODEL_SE = np.sqrt(2.0)
ROBUST_SE = np.sqrt(4.0 / 3.0)
FARS = [2.0**12, 2.0**40, 2.0**43, 2.0**50, 2.0**54]


def cohort(far: float) -> np.ndarray:
    return np.array([far, far, 1, 0, 1, 0, 0, 0, 0, 0], dtype=float)[:, None]


def loglik_at(b: float, x: np.ndarray) -> float:
    """The log partial likelihood at ``b`` by hand: at time 0 two subjects at
    ``far``, two at 1 and six at 0; at time 1 two at 1 and six at 0."""
    far = x[0, 0]
    early = np.logaddexp.reduce([np.log(2.0), np.log(2.0) + (1 - far) * b, np.log(6.0) - far * b])
    late = b - 2.0 * np.logaddexp(np.log(2.0) + b, np.log(6.0))
    return float(late - early)


def cohort_context(x):
    cg = np.searchsorted(np.unique(GROUP), GROUP)
    et = _build_event_time_grid(TIME, EVENT, 1)
    g_e = _km_censoring_left_limit(TIME, EVENT, GROUP, et)
    g_s = np.array(
        [_km_censoring_left_limit(TIME, EVENT, GROUP, TIME[i : i + 1])[0, cg[i]] for i in range(10)]
    )
    return RiskSetContext.build(TIME, EVENT, cg, 1, et, g_e, g_s, X=x)


ESTIMATORS = {
    "fine-gray robust": (
        lambda: FineGrayRegression(robust_se=True, gtol=1e-8, max_iter=100),
        ROBUST_SE,
    ),
    "fine-gray": (lambda: FineGrayRegression(gtol=1e-8, max_iter=100), MODEL_SE),
    "cox": (lambda: CauseSpecificCox(gtol=1e-8, max_iter=100), MODEL_SE),
    "ridge": (
        lambda: PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.0], standardize=False, max_iter=3000, tol=1e-10
        ),
        MODEL_SE,
    ),
    "ridge standardized": (
        lambda: PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0], max_iter=3000),
        MODEL_SE,
    ),
}


def fit_quietly(model, x, time=TIME, event=EVENT, group=GROUP):
    """Fit, failing on any warning (none is expected on these data)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if isinstance(model, CauseSpecificCox):
            return model.fit(x, time, event)
        return model.fit(x, time, event, cengroup=group)


@pytest.mark.parametrize("name", list(ESTIMATORS))
@pytest.mark.parametrize("far", FARS, ids=lambda f: f"2^{int(np.log2(f))}")
def test_dominant_tied_pair_far_from_the_rest(far, name):
    factory, se = ESTIMATORS[name]
    x = cohort(far)
    m = fit_quietly(factory(), x)
    b = float(m.coef_[0])
    assert m.converged_
    assert b == pytest.approx(BETA, rel=1e-7)
    assert float(m.se_[0]) == pytest.approx(se, rel=1e-6)
    # the reported log likelihood is the one at the returned coefficient...
    assert m.log_likelihood_ == pytest.approx(loglik_at(b, x), abs=1e-10)
    # ... and the maximum
    assert m.log_likelihood_ == pytest.approx(LOGLIK, abs=1e-9)
    if hasattr(m, "predict_cumulative_incidence"):
        cif = m.predict_cumulative_incidence(x[:2], [0.0])
        np.testing.assert_allclose(cif, CIF0, rtol=0, atol=1e-8)
        # later the far subjects have all of the cumulative incidence
        np.testing.assert_allclose(m.predict_cumulative_incidence(x[:2], [1.0]), 1.0)


@pytest.mark.parametrize("far", FARS[1:], ids=lambda f: f"2^{int(np.log2(f))}")
def test_far_pair_saved_and_loaded(far, tmp_path):
    """The baseline kept as offset and remainder survives save and load."""
    x = cohort(far)
    m = fit_quietly(FineGrayRegression(gtol=1e-8, max_iter=100), x)
    path = tmp_path / "fg.comprisk"
    m.save(path)
    restored = load(path)
    np.testing.assert_array_equal(
        restored.predict_cumulative_incidence(x[:2], [0.0]),
        m.predict_cumulative_incidence(x[:2], [0.0]),
    )
    np.testing.assert_allclose(restored.predict_cumulative_incidence(x[:2], [0.0]), CIF0, atol=1e-8)


@pytest.mark.parametrize("far", FARS, ids=lambda f: f"2^{int(np.log2(f))}")
@pytest.mark.parametrize("b", [1e-3, 0.5, BETA, 2.0])
def test_working_loglik_at_far_linear_predictors(far, b):
    """The working log likelihood (coordinate descent, CV deviance) at linear
    predictors up to 4e16, and where the bulk still has weight at time 0."""
    x = cohort(far)
    ctx = cohort_context(x)
    for scale in (b, b / far, 40.0 / far):
        assert _psh_working(x[:, 0] * scale, ctx)[2] == pytest.approx(
            loglik_at(scale, x), abs=1e-10
        )


# Scale invariance: a covariate times 2^k (exact in floating point) divides its
# coefficient by 2^k and leaves the likelihood and the CIF alone.

SCALES = [0, -40, -20, 10, 20, 30, 40]


def ordinary_data(seed=7, n=80):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.round(rng.normal(size=n), 3), rng.integers(0, 2, n).astype(float)])
    hazard = np.exp(0.7 * X[:, 0] - 0.5 * X[:, 1])
    time = np.round(rng.exponential(1.0 / hazard), 2) + 0.01
    event = rng.choice([0, 1, 2], size=n, p=[0.3, 0.45, 0.25])
    group = rng.integers(0, 2, n)
    return X, time, event, group


def scaled_fit(factory, X, time, event, group, k):
    """Fit with column 0 times 2^k; a fit may warn instead of converging."""
    Xk = X.copy()
    Xk[:, 0] *= 2.0**k
    m = factory()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        if isinstance(m, CauseSpecificCox):
            m.fit(Xk, time, event)
        else:
            m.fit(Xk, time, event, cengroup=group)
    warned = any(issubclass(w.category, ConvergenceWarning) for w in seen)
    assert m.converged_ != warned  # converged silently, or said it did not
    return m, Xk


@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_covariate_scale_invariance(name):
    factory, _ = ESTIMATORS[name]
    X, time, event, group = ordinary_data()
    base, _ = scaled_fit(factory, X, time, event, group, 0)
    assert base.converged_
    for k in SCALES[1:]:
        m, Xk = scaled_fit(factory, X, time, event, group, k)
        if name.startswith("ridge"):
            assert m.converged_  # its criterion does not depend on the units
        coef = m.coef_.copy()
        coef[0] *= 2.0**k
        np.testing.assert_allclose(coef, base.coef_, rtol=1e-7, atol=1e-9)
        assert m.log_likelihood_ == pytest.approx(base.log_likelihood_, abs=1e-8)
        if hasattr(m, "predict_cumulative_incidence"):
            np.testing.assert_allclose(
                m.predict_cumulative_incidence(Xk[:10]),
                base.predict_cumulative_incidence(X[:10]),
                rtol=0,
                atol=1e-8,
            )


@pytest.mark.parametrize("name", list(ESTIMATORS))
@pytest.mark.parametrize("k", SCALES[1:])  # the pair at 2^(12 + k), the ones at 2^k
def test_far_cohort_scale_invariance(name, k):
    """The tied pair at 2^12 with the covariate multiplied by 2^k: the pair at
    2^(12 + k), the ones at 2^k."""
    factory, se = ESTIMATORS[name]
    x = cohort(2.0**12) * 2.0**k
    m = fit_quietly(factory(), x)
    assert m.converged_
    assert float(m.coef_[0]) * 2.0**k == pytest.approx(BETA, rel=1e-7)
    assert float(m.se_[0]) * 2.0**k == pytest.approx(se, rel=1e-6)
    assert m.log_likelihood_ == pytest.approx(LOGLIK, abs=1e-9)
    if hasattr(m, "predict_cumulative_incidence"):
        np.testing.assert_allclose(m.predict_cumulative_incidence(x[:2], [0.0]), CIF0, atol=1e-8)


def test_cv_deviance_scale_invariance():
    """The cross-validation deviances do not depend on the units of a covariate."""
    X, time, event, group = ordinary_data(seed=3, n=120)
    kw = dict(penalty="ridge", standardize=False, lambdas=[0.0], cv=3, cv_random_state=0,
              max_iter=3000, tol=1e-10)  # fmt: skip
    base = fit_quietly(PenalizedFineGrayRegression(**kw), X, time, event, group)
    for k in (20, 40):
        Xk = X.copy()
        Xk[:, 0] *= 2.0**k
        m = fit_quietly(PenalizedFineGrayRegression(**kw), Xk, time, event, group)
        np.testing.assert_allclose(m.cv_deviance_, base.cv_deviance_, rtol=1e-7)


@pytest.mark.parametrize("far", [2.0, *FARS], ids=lambda f: f"2^{int(np.log2(f))}")
@pytest.mark.parametrize("shift", [2.0**20, 2.0**40])
def test_shifted_linear_predictors_keep_the_log_likelihood(far, shift):
    """A constant added to every linear predictor changes no risk set: the
    one-offset sums, whose offset is then the constant, must not round it in."""
    x = cohort(far)
    ctx = cohort_context(x)
    for b in (0.5, 1.125):  # dyadic: the shifted linear predictors are exact
        eta = x[:, 0] * b
        assert _psh_working(eta + shift, ctx)[2] == pytest.approx(loglik_at(b, x), abs=1e-9)
        loss = ctx.along(eta + shift, x[:, 0])[0]
        assert loss * 10 == pytest.approx(-loglik_at(b, x), abs=1e-9)


def band_quantities(far, s):
    """At ``b = s / far`` (the far pair's linear predictor ``s``): the score and
    each subject's score residual ``delta_i - sum_e d_e exp(eta_i) / S0_e``."""
    b = s / far
    lead = 2.0 + 2.0 * np.exp(b - s) + 6.0 * np.exp(-s)  # S0 at time 0 over exp(s)
    s1 = 2.0 * np.exp(b) + 6.0  # S0 at time 1
    score = (2.0 * (far - 1.0) * np.exp(b) + 6.0 * far) * np.exp(-s) / lead
    score += 1.0 - 2.0 * (2.0 * np.exp(b)) / s1
    xs = cohort(far)[:, 0]
    rel = np.where(xs == far, 1.0, np.exp(b * xs - s))  # exp(eta_i) / exp(s)
    late = np.exp(np.where(TIME >= 1.0, b * xs, 0.0))  # the far pair has left by time 1
    drag = rel / lead + np.where(TIME >= 1.0, 2.0 * late / s1, 0.0)
    return b, score, (EVENT == 1) - drag


@pytest.mark.parametrize("far", FARS, ids=lambda f: f"2^{int(np.log2(f))}")
@pytest.mark.parametrize("s", [5.0, 30.0, 38.0, "optimum"])
def test_score_where_the_far_pair_nearly_holds_the_risk_set(far, s):
    """The score, its value along the coordinate, and the working residuals
    where the rest still have weight at time 0: the risk-set mean is within
    O(1) of ``far``, which on the absolute scale is rounded to its spacing."""
    x = cohort(far)
    ctx = cohort_context(x)
    b, score, resid = band_quantities(far, far * BETA if s == "optimum" else s)
    eta = x[:, 0] * b
    score = pytest.approx(score, rel=1e-9, abs=1e-12)
    assert -_negative_log_pl(np.array([b]), x, ctx)[1][0] == score
    assert -ctx.along(eta, x[:, 0])[1] * 10 == score
    np.testing.assert_allclose(_psh_working(eta, ctx)[0], resid, rtol=1e-9, atol=1e-15)


PAIR_BETA = np.log((3.0 + np.sqrt(33.0)) / 2.0)  # root of y^2 - 3y - 6 = 0, y = exp(beta)


def distinct_pair(far: float) -> np.ndarray:
    """The tied pair made distinct: the event subject at ``far + 1``."""
    return np.array([far + 1.0, far, 1, 0, 1, 0, 0, 0, 0, 0], dtype=float)[:, None]


@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_distinct_pair_resolved(name):
    """At 2^12 the pair's linear predictors differ by ``beta`` exactly enough."""
    m = fit_quietly(ESTIMATORS[name][0](), distinct_pair(2.0**12))
    assert m.converged_ and float(m.coef_[0]) == pytest.approx(PAIR_BETA, rel=1e-7)


@pytest.mark.parametrize("name", list(ESTIMATORS))
@pytest.mark.parametrize("far", [2.0**40, 2.0**50], ids=lambda f: f"2^{int(np.log2(f))}")
def test_distinct_pair_too_far_to_resolve_says_so(name, far):
    """``far + 1`` and ``far`` times beta are rounded to ``eps * far`` (about
    0.3 at 2^50), which moved the coefficient by 0.5% with ``converged_`` True."""
    m = ESTIMATORS[name][0]()
    kw = {} if isinstance(m, CauseSpecificCox) else {"cengroup": GROUP}
    with pytest.warns(ConvergenceWarning, match="too large for float64 to resolve"):
        m.fit(distinct_pair(far), TIME, EVENT, **kw)
    assert not m.converged_


def test_per_risk_set_sums_match_the_one_offset_sums(monkeypatch):
    """Forced everywhere, the per-risk-set sums (competing-event parts in two
    censoring strata, several columns, residuals of the robust SE) give the
    ordinary fits to rounding."""
    import comprisk._risk_sets as risk_sets
    import comprisk.fine_gray as fine_gray

    rng = np.random.default_rng(11)
    X, time, event, group = ordinary_data(seed=5, n=150)
    X = np.column_stack([X, np.round(rng.normal(2.0, 0.5, X.shape[0]), 2)])
    factories = [
        lambda: FineGrayRegression(robust_se=True),
        lambda: CauseSpecificCox(),
        lambda: PenalizedFineGrayRegression(penalty="lasso", n_lambda=4),
        lambda: PenalizedFineGrayRegression(penalty="ridge", n_lambda=4, standardize=False),
    ]
    reference = [fit_quietly(f(), X, time, event, group) for f in factories]
    monkeypatch.setattr(risk_sets, "_safe_sums", lambda s0: False)
    monkeypatch.setattr(fine_gray, "_safe_sums", lambda s0: False)
    for f, ref in zip(factories, reference, strict=True):
        m = fit_quietly(f(), X, time, event, group)
        np.testing.assert_allclose(m.coef_, ref.coef_, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(m.se_, ref.se_, rtol=1e-9)
        assert m.log_likelihood_ == pytest.approx(ref.log_likelihood_, rel=1e-12)
        if hasattr(m, "predict_cumulative_incidence"):
            np.testing.assert_allclose(
                m.predict_cumulative_incidence(X[:20]),
                ref.predict_cumulative_incidence(X[:20]),
                rtol=1e-9,
                atol=1e-14,
            )


Z_TIED = np.array([0.3, 0.3, 0.1, 0.2, 0.5, 0.0, 0.4, -0.1, 0.2, 0.1])  # the far pair tied
Z_SPLIT = np.array([0.3, -0.4, 0.1, -0.2, 0.5, 0.0, 0.4, -0.1, 0.2, 0.1])  # the far pair not


def with_z(far: float, z: np.ndarray) -> np.ndarray:
    return np.column_stack([cohort(far)[:, 0], z])


@pytest.mark.parametrize("name", list(ESTIMATORS))
@pytest.mark.parametrize("far", [2.0**12, 2.0**40, 2.0**54], ids=lambda f: f"2^{int(np.log2(f))}")
def test_second_covariate_with_the_far_pair_tied(name, far):
    """A second, ordinary covariate: the far pair is still tied, so the fit is
    the one at a small ``far`` (where the rest are already negligible at time
    0). The coordinate search along the far covariate used to stop 1e8 units
    of the far subjects' linear predictor out, short of the minimizer."""
    reference = fit_quietly(FineGrayRegression(gtol=1e-10, max_iter=100), with_z(2.0**6, Z_TIED))
    m = fit_quietly(ESTIMATORS[name][0](), with_z(far, Z_TIED))
    assert m.converged_
    rtol = 1e-5 if name == "ridge standardized" else 1e-7  # its default tol is 1e-4
    np.testing.assert_allclose(m.coef_, reference.coef_, rtol=rtol)
    assert m.log_likelihood_ == pytest.approx(reference.log_likelihood_, abs=1e-9)


@pytest.mark.parametrize("name", list(ESTIMATORS))
@pytest.mark.parametrize("far", [2.0**40, 2.0**50, 2.0**54], ids=lambda f: f"2^{int(np.log2(f))}")
def test_second_covariate_splitting_the_far_pair_says_so(name, far):
    """The pair differs only through the second covariate, a difference that
    ``X @ beta`` rounds away (at 2^54 to equal linear predictors)."""
    m = ESTIMATORS[name][0]()
    kw = {} if isinstance(m, CauseSpecificCox) else {"cengroup": GROUP}
    with pytest.warns(ConvergenceWarning, match="too large for float64 to resolve"):
        m.fit(with_z(far, Z_SPLIT), TIME, EVENT, **kw)
    assert not m.converged_


@pytest.mark.parametrize(("standardize", "big"), [(False, 1e6), (True, 1e3)])
def test_path_entries_too_far_to_resolve_are_not_converged(standardize, big):
    """On the split far pair only the unpenalized end of the path is
    unresolved: it has converged_path_ False and is not selected, with a
    warning, while a penalized lambda that is resolved is selected."""
    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[big, 0.0], standardize=standardize, max_iter=3000
    )
    with pytest.warns(ConvergenceWarning, match="too large for float64 to resolve"):
        m.fit(with_z(2.0**40, Z_SPLIT), TIME, EVENT, cengroup=GROUP)
    assert m.converged_path_.tolist() == [True, False]
    assert m.lambda_ == big and m.converged_


def cif_by_hand(xq: np.ndarray, far: float, b: float, t0: bool = True) -> np.ndarray:
    """``F(0 | x)`` from the fitted ``b``: the time-0 risk set is the far pair,
    two at 1 and six at 0, one event, so ``Λ_0(0) exp(x b)`` is
    ``exp((x - far) b) / (2 + 2 exp((1 - far) b) + 6 exp(-far b))``."""
    denom = 2 + 2 * np.exp((1.0 - far) * b) + 6 * np.exp(-far * b)
    return -np.expm1(-np.exp((xq - far) * b) / denom)


@pytest.mark.parametrize("name", ["fine-gray", "ridge"])
@pytest.mark.parametrize("far", FARS, ids=lambda f: f"2^{int(np.log2(f))}")
def test_new_rows_near_the_far_pair(far, name):
    """A new row a few units from the far pair is predicted from its distance
    to the pair, which ``x @ coef`` alone rounds (at 2^50, ``far + 1`` gave
    0.7431 instead of 0.7769)."""
    m = fit_quietly(ESTIMATORS[name][0](), cohort(far))
    gap = max(np.spacing(far), 1.0)
    xq = far + np.arange(-2, 3)[:, None] * gap
    got = m.predict_cumulative_incidence(xq, [0.0])[:, 0]
    want = cif_by_hand(xq[:, 0], far, float(m.coef_[0]))
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-15)


def test_new_rows_near_the_far_pair_after_save_and_load(tmp_path):
    far = 2.0**50
    m = fit_quietly(FineGrayRegression(gtol=1e-8, max_iter=100), cohort(far))
    path = tmp_path / "fg.comprisk"
    m.save(path)
    xq = np.array([[far + 1.0], [far - 2.0]])
    np.testing.assert_array_equal(
        load(path).predict_cumulative_incidence(xq, [0.0]),
        m.predict_cumulative_incidence(xq, [0.0]),
    )


@pytest.mark.parametrize("k", [-30, 27, 40])
def test_penalized_se_does_not_depend_on_column_units(k):
    """With standardize=False the sandwich SE inverted ``I + nP`` in the
    columns' own units, and the pseudo-inverse's relative cutoff dropped the
    small-scale direction: one column times 2^27 gave the other an SE of 3e-19."""
    rng = np.random.default_rng(750)
    x = rng.normal(size=(120, 2))
    t = rng.integers(1, 20, len(x)).astype(float)
    e = rng.permutation(np.resize([1, 1, 0, 2], len(x)))
    sc = np.array([2.0**k, 1.0])
    ref = FineGrayRegression().fit(x, t, e)
    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[0.0], standardize=False, tol=1e-10, max_iter=3000
    ).fit(x * sc, t, e)
    np.testing.assert_allclose(m.se_ * sc, ref.se_, rtol=1e-6)


@pytest.mark.parametrize("far", [2.0**12, 2.0**40, 2.0**50], ids=lambda f: f"2^{int(np.log2(f))}")
def test_a_column_with_a_zero_coefficient_does_not_split_the_far_pair(far):
    """Each row twice, with a new column at -1 and +1: by symmetry its LASSO
    coefficient is exactly 0, so the fit and the selected lambda are those
    without it. The resolution check counted that column as splitting the
    far pair and rejected every lambda."""
    t, e, g = np.repeat(TIME, 2), np.repeat(EVENT, 2), np.repeat(GROUP, 2)
    first = np.repeat(cohort(far)[:, 0], 2)
    z = np.tile([-1.0, 1.0], 10)

    def fit(x):
        return fit_quietly(
            PenalizedFineGrayRegression(
                penalty="lasso", lambdas=[0.01, 0.001], standardize=False, max_iter=3000, tol=1e-10
            ),
            x, t, e, g,
        )  # fmt: skip

    one = fit(first[:, None])
    two = fit(np.column_stack([first, z]))
    assert two.coef_[1] == 0.0
    assert two.converged_path_.all() and one.converged_path_.all()
    assert two.lambda_ == one.lambda_ == 0.001
    assert two.coef_[0] == pytest.approx(one.coef_[0], rel=1e-12)


@pytest.mark.parametrize("name", ["fine-gray", "ridge"])
@pytest.mark.parametrize("far", [2.0**12, 2.0**50, 2.0**54], ids=lambda f: f"2^{int(np.log2(f))}")
@pytest.mark.parametrize("delta", [0.0, 0.25])
def test_prediction_offset_subject_does_not_depend_on_row_order(far, delta, name):
    """A subject censored at time 0 (in no risk set) has the same rounded
    linear predictor as the far subjects that hold the risk set but another
    second covariate. Looked up among all rows, it was taken as the offset
    subject when it came first, and the prediction moved from 0.3935 to 0.5749."""
    t = np.array([0, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3], dtype=float)
    e = np.array([0, 1, 0, 1, 1, 2, 0, 0, 2, 0, 0])
    x = np.column_stack(
        (
            [far, far, far, 1, 0, 1, 0, 0, 0, 0, 0],
            [0.3 + delta, 0.3, 0.3, 0.1, 0.2, 0.5, 0, 0.4, -0.1, 0.2, 0.1],
        )
    )
    preds = []
    for order in (np.arange(11), np.roll(np.arange(11), -1)):
        m = fit_quietly(ESTIMATORS[name][0](), x[order], t[order], e[order], np.zeros(11))
        got = m.predict_cumulative_incidence(x[1:2], [1.0]).item()
        den = np.exp((x[t >= 1] - x[1]) @ m.coef_).sum()
        assert got == pytest.approx(-np.expm1(-1.0 / den), rel=1e-12)
        preds.append(got)
    assert preds[0] == pytest.approx(preds[1], rel=1e-12)


@pytest.mark.parametrize("name", ["fine-gray", "ridge"])
@pytest.mark.parametrize("far", [2.0**12, 2.0**54], ids=lambda f: f"2^{int(np.log2(f))}")
def test_prediction_offset_subject_is_in_the_offsets_risk_set(far, name):
    """The look-alike (censored at time 1, same rounded linear predictor as
    the subject that holds the time-2 risk set) is in the first risk set but
    not in the one the time-2 baseline is relative to."""
    t = np.array([1.0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4])
    e = np.array([0, 1, 0, 1, 0, 1, 1, 2, 0, 0, 2, 0, 0])
    x = np.column_stack(
        (
            [far, 4 * far, 4 * far, far, far, 1.0, 0, 1, 0, 0, 0, 0, 0],
            [0.55, 0.3, 0.3, 0.3, 0.3, 0.1, 0.2, 0.5, 0, 0.4, -0.1, 0.2, 0.1],
        )
    )
    for order in (np.arange(13), np.roll(np.arange(13), -1)):
        m = fit_quietly(ESTIMATORS[name][0](), x[order], t[order], e[order], np.zeros(13))
        got = m.predict_cumulative_incidence(x[3:4], [1.0, 2.0])[0]
        inc = []
        for at, ref in [(1.0, 1), (2.0, 3)]:
            den = np.sum(np.exp((x[t >= at] - x[ref]) @ m.coef_))
            inc.append(np.exp((x[3] - x[ref]) @ m.coef_) / den)
        np.testing.assert_allclose(got, -np.expm1(-np.cumsum(inc)), rtol=1e-10, atol=1e-15)


def _cv_resolution_cohort():
    """65 subjects in three censoring strata (a constructed case): two
    target events at time 0 share a first covariate of 2**60 and differ in the
    second, which the full-data fit leaves at 0 but one training fold uses."""
    rng = np.random.default_rng(17283)
    t = np.repeat(np.arange(1, 13), 5)
    e = np.tile([1, 1, 2, 0, 2], 12)
    x = rng.integers(-8, 9, size=(60, 2)).astype(float) / 4
    x[e == 1] += np.array([2, 1])
    g = np.tile([0, 1, 1, 0, 0], 12)
    g[t > 7] = 0
    t = np.r_[[0, 0, 0, 6, 12], t].astype(float)
    e = np.r_[[1, 2, 0, 2, 0], e]
    g = np.r_[[0, 0, 0, 2, 2], g]
    x = np.vstack(([[2.0**32, 0.75], [1, 1.75], [-0.25, -1.25], [-1.5, 3], [-(2.0**26), 0]], x))
    e[(t == 7) & (g == 1)] = 2
    x[:2] = [[2.0**60, 32.375], [2.0**60, -31.625]]
    e[:2] = 1
    return x, t, e, g


def test_cv_score_on_all_the_data_too_far_to_resolve_is_not_used():
    """A fold's training fit resolves its own risk sets, but scored on all the
    data its coefficients must tell apart two subjects whose linear predictors
    round to the same value: that score lost 4 log cosh(32 b) and selected
    lambda 0.165 instead of 0.175. Such a lambda now gets no CV deviance and a
    warning that names the cause, like an unresolved fit."""
    x, t, e, g = _cv_resolution_cohort()
    grid = [0.19, 0.18, 0.175, 0.17, 0.165]
    m = PenalizedFineGrayRegression(
        penalty="lasso", lambdas=grid, standardize=False, max_iter=1000, tol=1e-10,
        cv=2, cv_random_state=0,
    )  # fmt: skip
    with pytest.warns(ConvergenceWarning, match="scored on all the data, were too large"):
        m.fit(x, t, e, cengroup=g)
    assert m.converged_path_.all()
    assert np.isnan(m.cv_deviance_[2:]).all() and np.isfinite(m.cv_deviance_[:2]).all()
    assert m.lambda_min_ not in (0.165, 0.17, 0.175)


@pytest.mark.parametrize("grid", [[0.175, 0.17, 0.165], [0.165]])
def test_cv_fold_unresolved_on_all_the_data_is_kept(grid):
    """The fold whose scores cannot be resolved has converged training fits,
    so it stays valid and those lambdas stay unscored. Dropping it let a grid
    of only these lambdas be ranked on the other fold alone (selecting 0.165
    where the exact deviances select 0.175); now nothing can be scored, and
    fit raises as for any CV that scores no lambda."""
    x, t, e, g = _cv_resolution_cohort()
    m = PenalizedFineGrayRegression(
        penalty="lasso", lambdas=grid, standardize=False, max_iter=1000, tol=1e-10,
        cv=2, cv_random_state=0,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="could not score any lambda"):
            m.fit(x, t, e, cengroup=g)


def _grid_invariance_cases():
    rng = np.random.default_rng(3)
    n = 60
    x = rng.normal(size=(n, 2))
    t = rng.integers(1, 15, n).astype(float)
    e = rng.choice([0, 1, 1, 2], size=n)
    ordinary = (x, t, e, None, "lasso", [0.2, 0.1, 0.05, 0.02, 0.01])
    far = (*_cv_resolution_cohort(), "lasso", [0.19, 0.18, 0.175, 0.17, 0.165])
    # x = 1 only for two target events: separated, so lambda = 0 has no
    # finite minimizer in every fold; ridge keeps every other lambda finite.
    xs = np.zeros((40, 1))
    xs[[0, -1]] = 1.0
    ts = np.arange(1.0, 41.0)
    es = np.array([1, 1] + [2, 0] * 19)
    separated = (xs, ts, es, None, "ridge", [0.5, 0.1, 0.02, 0.0])
    return {"ordinary": ordinary, "far": far, "separated": separated}


@pytest.mark.parametrize("case", ["ordinary", "far", "separated"])
def test_cv_deviance_of_a_lambda_does_not_depend_on_the_other_lambdas(case):
    """Which folds score a lambda, and whether it is scored at all, must not
    depend on the rest of the grid (it did when a fold that scored no lambda
    of the grid was dropped). Convex penalties, so warm starts only move the
    deviances within the solver tolerance."""
    x, t, e, g, penalty, grid = _grid_invariance_cases()[case]

    def cv(lams):
        m = PenalizedFineGrayRegression(
            penalty=penalty, lambdas=lams, standardize=False, max_iter=3000, tol=1e-12,
            cv=3, cv_random_state=0,
        )  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m.fit(x, t, e, **({} if g is None else {"cengroup": g}))
            except ValueError:
                return None, np.full(len(lams), np.nan)
        return m.cv_n_valid_folds_, m.cv_deviance_

    n_full, dev_full = cv(grid)
    rng = np.random.default_rng(0)
    for _ in range(6):
        sub = np.sort(rng.choice(len(grid), size=rng.integers(1, len(grid)), replace=False))
        n_sub, dev_sub = cv([grid[i] for i in sub])
        if n_sub is not None and n_full is not None:
            assert n_sub == n_full
        np.testing.assert_allclose(dev_sub, dev_full[sub], rtol=1e-7, equal_nan=True)


def _stall_cohort():
    """48 subjects (a constructed case); the two earliest target events
    have x1 = 3 * 2**50 and differ only in x2."""
    rng = np.random.default_rng(404)
    n = 48
    t = rng.integers(2, 12, n).astype(float)
    e = rng.choice([0, 1, 2], n, p=[0.3, 0.45, 0.25])
    x = np.column_stack([rng.integers(-6, 7, n) / 3, rng.integers(-6, 7, n) / 2])
    x[e == 1, 0] += 1
    t[:2] = 1.0
    e[:2] = 1
    x[:2] = [[3 * 2.0**50, 5.5], [3 * 2.0**50, -4.5]]
    return x, t, e


def test_a_fit_that_cannot_move_beyond_rounding_stalls_and_is_not_dropped():
    """In one 4-fold training part one far subject holds the first risk set
    alone; at lambda 0.3 and 0.25 its score residual 1 - p is about 1e-14,
    the coordinate update moves only with its rounding, and the fit reached
    max_iter (also at 20000), so the advice to increase it did not help. Such
    a fit now stops as stalled. The fold stays valid, so the grids [0.3, 0.25]
    and [0.3, 0.25, 0.2] give the same outcome (the first selected 0.25 from
    three folds while the second raised), and the error names the cause."""
    x, t, e = _stall_cohort()
    rng = np.random.default_rng(2)
    fold = np.tile(np.arange(4), 13)[:48]
    rng.shuffle(fold)
    train = fold != 0
    with pytest.warns(ConvergenceWarning, match="stalled"):
        m = PenalizedFineGrayRegression(
            penalty="lasso", lambdas=[0.3, 0.25, 0.2], standardize=False, max_iter=20000,
            tol=1e-10,
        ).fit(x[train], t[train], e[train])  # fmt: skip
    assert m.n_iter_path_[:2].max() < 20000
    for grid in ([0.3, 0.25], [0.3, 0.25, 0.2]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            with pytest.raises(ValueError, match="too far apart for float64") as err:
                PenalizedFineGrayRegression(
                    penalty="lasso", lambdas=grid, standardize=False, max_iter=2000,
                    tol=1e-10, cv=4, cv_random_state=2,
                ).fit(x, t, e)  # fmt: skip
        assert "max_iter" not in str(err.value)


def _selection_cohort():
    """80 subjects in two censoring strata (a constructed case): the 40
    at time 1 have a first covariate of 2**28, the rest are near 0."""
    x = np.random.default_rng(738124).integers(-12, 13, (80, 2)) / 4
    t = np.r_[np.ones(40), np.repeat(np.arange(2.0, 12.0), 4)]
    e = np.r_[np.tile([1, 1, 0, 1, 2], 8), np.tile([2, 0, 1, 1], 10)]
    x[e == 1] += [1.5, 1.0]
    x[:40, 0] = 2.0**28
    return x, t, e, np.where(t == 1, 2, 5)


def _origin_cohort():
    """80 subjects (a constructed case): the ten at time 1 have a first
    covariate of 65536. Subtracting 12 from that column moved its mean across
    the point where the solver switched from the mean to the median as its
    centre, so with a small max_iter the two fits took different paths."""
    rng = np.random.default_rng(9017)
    x = rng.integers(-12, 13, (80, 2)).astype(float) / 4
    t = np.r_[np.ones(10), 2 + np.arange(70) // 4]
    e = np.r_[np.resize([1, 1, 0, 1, 2], 10), np.resize([2, 0, 1, 1], 70)]
    x[e == 1] += [1.5, 1.0]
    x[:10, 0] = 65536
    return x, t, e, np.where(t == 1, 2, 5)


def _fit_cases():
    """Penalized fits on the far cohorts of this file, each (X, time, event,
    cengroup, keyword arguments)."""
    ridge = dict(penalty="ridge", standardize=False, max_iter=3000, tol=1e-10)
    x, t, e, g = _selection_cohort()
    xs, ts, es = _stall_cohort()
    xc, tc, ec, gc = _cv_resolution_cohort()
    sel = dict(penalty="ridge", standardize=False, lambdas=[0.22, 0.08, 0.012], max_iter=200)
    return {
        "split pair": (with_z(2.0**40, Z_SPLIT), TIME, EVENT, GROUP, {**ridge, "lambdas": [1e6, 0]}),
        "tied pair": (with_z(2.0**54, Z_TIED), TIME, EVENT, GROUP, {**ridge, "lambdas": [1e3, 0]}),
        "selection": (x, t, e, g, {**sel, "tol": 1e-8}),
        "selection shifted": (x + np.array([2.0**40, -(2.0**36)]), t, e, g, {**sel, "tol": 1e-8}),
        "stall": (xs, ts, es, None, dict(penalty="lasso", lambdas=[0.3, 0.25, 0.2],
                                         standardize=False, max_iter=2000, tol=1e-10)),
        "cv resolution": (xc, tc, ec, gc, dict(penalty="lasso", max_iter=2000, n_lambda=8)),
        "origin": (*_origin_cohort(), {**sel, "standardize": True, "tol": 1e-8, "max_iter": 18}),
    }  # fmt: skip


@pytest.mark.parametrize("case", list(_fit_cases()))
def test_converged_is_the_path_flag_at_the_selected_lambda(case):
    """Every check that can make a lambda unconverged runs before selection,
    so the selected fit's converged_ is its entry in converged_path_, and a
    lambda that converged is selected whenever there is one."""
    x, t, e, g, kw = _fit_cases()[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = PenalizedFineGrayRegression(**kw).fit(x, t, e, cengroup=g)
    assert m.converged_ == m.converged_path_[m.lambda_index_]
    assert m.converged_ == m.converged_path_.any()


SHIFTS = [np.array([2.0**40, -(2.0**36)]), np.array([-(2.0**30), 2.0**20]), np.array([-12.0, 3.0])]


def _fit_or_error(x, t, e, g, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        try:
            return PenalizedFineGrayRegression(**kw).fit(x, t, e, cengroup=g)
        except ValueError as err:
            return str(err)


@pytest.mark.parametrize(
    "case", ["selection", "split pair", "tied pair", "cv resolution", "origin"]
)
@pytest.mark.parametrize("cv", [None, 2])
@pytest.mark.parametrize("shift", range(len(SHIFTS)))
def test_exact_shift_changes_no_convergence_flag_or_selection(case, cv, shift):
    """An exact shift of the columns (x + s - s == x) leaves every difference
    between subjects unchanged, so it must not change which lambdas pass the
    float64 resolution check or which is selected: the solver's design is the
    same to the last bit, so the whole path is. On a constructed cohort the
    check ran in a design that centres a column only when it is far from
    zero, so the unshifted data passed only lambda 0.22 and the shifted data
    all three, and BIC selected 0.22 or 0.012; on another, the solver's
    centre switched between mean and median with a shift of 12."""
    x, t, e, g, kw = _fit_cases()[case]
    s = SHIFTS[shift]
    # shift only the columns where the shift is exact
    s = np.array([sj if np.all((x[:, j] + sj) - x[:, j] == sj)
                  and np.array_equal(x[:, j] + sj - sj, x[:, j]) else 0.0
                  for j, sj in enumerate(s)])  # fmt: skip
    assert s.any()
    kw = {**kw, "cv": cv, "cv_random_state": 11}
    a, b = _fit_or_error(x, t, e, g, kw), _fit_or_error(x + s, t, e, g, kw)
    if isinstance(a, str) or isinstance(b, str):
        assert a == b
        return
    assert a.converged_path_.tolist() == b.converged_path_.tolist()
    assert a.lambda_ == b.lambda_ and a.converged_ == b.converged_
    assert a.lambda_min_ == b.lambda_min_
    for attr in ("coef_path_", "n_iter_path_", "deviance_path_", "lambdas_"):
        np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
    if cv:
        np.testing.assert_array_equal(a.cv_deviance_, b.cv_deviance_)


def test_constructed_cohort_selects_the_same_lambda_shifted_or_not():
    """A constructed cohort, where 40 subjects share a first covariate of
    2**28 and differ only in the second: BIC selected 0.22 or 0.012 depending
    on the origin. Now both positions give the same flags (the two smaller
    lambdas, whose linear predictors are larger, are not resolved: the bound
    is conservative there) and select 0.22, as each lambda is flagged when
    fitted alone. Two-fold CV raises in both, because a training fold cannot
    resolve its risk sets."""
    x, t, e, g = _selection_cohort()
    kw = dict(penalty="ridge", standardize=False, max_iter=200, tol=1e-8)
    flags = []
    for xs in (x, x + SHIFTS[0]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = PenalizedFineGrayRegression(lambdas=[0.22, 0.08, 0.012], **kw).fit(
                xs, t, e, cengroup=g
            )
            for lam, ok in zip(m.lambdas_, m.converged_path_, strict=True):
                alone = PenalizedFineGrayRegression(lambdas=[lam], **kw).fit(xs, t, e, cengroup=g)
                assert alone.converged_ == ok
        assert m.converged_ and m.lambda_ == 0.22
        flags.append(m.converged_path_.tolist())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="too far apart for float64"):
                PenalizedFineGrayRegression(
                    lambdas=[0.22, 0.08, 0.012], cv=2, cv_random_state=11, **kw
                ).fit(xs, t, e, cengroup=g)
    assert flags[0] == flags[1]


def _late_risk_reference(x, t, e, lam):
    """Root of the ridge score from the risk sets after time 0 (the subjects
    at time 0 share one covariate value, so their risk set adds nothing)."""
    from scipy.optimize import brentq

    late = t > 0
    risk = [(x[late & (t >= a), 0], x[late & (t == a) & (e == 1), 0]) for a in np.unique(t[late])]

    def score(b):
        tot = sum((d - np.average(z, weights=np.exp(b * (z - z.max())))).sum() for z, d in risk)
        return tot - len(t) * lam * b

    return brentq(score, 0.0, 8.0)


@pytest.mark.parametrize("shift", [0.0, 4.0])
def test_five_rows_with_the_median_far_from_the_rest(shift):
    """Five constructed rows: three at F = 3 * 2**52 (one event at time 0),
    then 0 and 1, the 1 an event. Centring at the median F made 0 and 1 the
    same float64, the fit stayed at 3e-15 and reported convergence. The
    centring now keeps the 0/1 rows apart (reference 0, no mean, which would
    sit near 0.6 F), and the fit solves the last risk set, logistic(beta)."""
    f = 3 * 2.0**52
    x = np.array([f, f, f, 0.0, 1.0])[:, None]
    t = np.array([0, 0, 0, 1, 1.0])
    e = np.array([1, 0, 0, 0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.1], standardize=False, max_iter=1000, tol=1e-10
        ).fit(x + shift, t, e)
    assert m.converged_
    assert m.coef_[0] == pytest.approx(_late_risk_reference(x, t, e, 0.1), rel=1e-9)


@pytest.mark.parametrize("n_far", [36, 37, 48])
@pytest.mark.parametrize("lam", [0.01, 0.12])
def test_a_cluster_at_the_median_far_from_the_rest(n_far, lam):
    """A constructed case: n_far subjects at 3 * 2**52 at time 0, the
    other 36 at 0 or 1 later. With half or more of the subjects far away the
    median is far from the 0/1 rows, which it merged; the fit must match the
    late risk sets solved directly."""
    t0 = np.arange(1.0, 13.0).repeat(3)
    late = np.resize(np.array([1.0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0]), t0.size)
    e0 = np.where(np.arange(t0.size) % 3 == 0, 1, 0)
    late[e0 == 1] = 1.0
    late[[9, 21, 30]] = 0.0
    t = np.r_[np.zeros(n_far), t0]
    e = np.r_[np.resize([1, 1, 0], n_far), e0]
    x = np.r_[np.full(n_far, 3.0 * 2.0**52), late][:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = PenalizedFineGrayRegression(
            penalty="ridge", standardize=False, lambdas=[lam], tol=1e-10, max_iter=500
        ).fit(x, t, e)
    assert m.converged_
    assert m.coef_[0] == pytest.approx(_late_risk_reference(x, t, e, lam), rel=1e-8)


@pytest.mark.parametrize("n", [5, 199, 200, 500])
def test_two_late_subjects_after_many_far_ones(n):
    """A constructed case: n - 2 subjects at F = 3 * 2**52 end at time
    0 (one an event), and the last risk set holds only a 0 and a 1 (the 1 an
    event). Only the reference 0 keeps those two apart; a tolerance of 1% of
    the members let the centring give up two rows at n = 200, and the fit
    returned 2e-15 with convergence. The fit must match the direct root."""
    from scipy.optimize import brentq
    from scipy.special import expit

    f = 3.0 * 2**52
    k = n - 2
    t = np.r_[np.zeros(k), 1.0, 1.0]
    e = np.zeros(n, int)
    e[[0, -1]] = 1
    x = np.r_[np.full(k, f), 0.0, 1.0][:, None]
    lam = 0.5 / n

    def score(b):
        a, c = np.exp(-f * b), np.exp((1.0 - f) * b)
        return (f * a + (f - 1) * c) / (k + a + c) + expit(-b) - n * lam * b

    for shift in (0.0, 4.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = PenalizedFineGrayRegression(
                penalty="ridge", standardize=False, lambdas=[lam], max_iter=1000, tol=1e-8
            ).fit(x + shift, t, e)
        assert m.converged_
        assert m.coef_[0] == pytest.approx(brentq(score, 0, 8), rel=1e-9)


def _interior_cohort(n, gap):
    """A constructed case: n - 3 subjects at F = 3 * 2**52 and one at
    -F end at time 0 (one F subject an event), and the last risk set holds a
    0 and ``gap`` (the latter an event). Every reference the centring
    considers is at +-F, where 0 and a small ``gap`` round together or apart
    by a wrong amount."""
    f = 3.0 * 2**52
    k = n - 3
    x = np.r_[np.full(k, f), -f, 0.0, float(gap)][:, None]
    t = np.r_[np.zeros(k + 1), 1.0, 1.0]
    e = np.zeros(n, int)
    e[[0, -1]] = 1
    return x, t, e


def _interior_root(n, gap, penalty, lam):
    """The root of the penalized score of :func:`_interior_cohort` (ridge:
    ``n lam b``; lasso: ``n lam`` for a positive coefficient)."""
    from scipy.optimize import brentq
    from scipy.special import expit

    f = 3.0 * 2**52
    k = n - 3

    def score(b):
        if b * f > 700:
            first = 0.0
        else:
            a, v, w = np.exp(-2 * f * b), np.exp(-f * b), np.exp((gap - f) * b)
            first = (2 * f * a + f * v + (f - gap) * w) / (k + a + v + w)
        pen = n * lam * b if penalty == "ridge" else n * lam
        return first + gap * expit(-gap * b) - pen

    return brentq(score, 1e-300, 8.0)


@pytest.mark.parametrize("n", [13, 40])
@pytest.mark.parametrize("gap", [1, 2, 3, 5, 9, 2**28, 2**30, 2**32])
@pytest.mark.parametrize("penalty", ["ridge", "lasso"])
@pytest.mark.parametrize("shift", [0.0, 2.0**20])
def test_values_the_design_rounds_together_do_not_converge_silently(n, gap, penalty, shift):
    """With every reference at +-F, the design rounds 0 and a small gap
    together (or to a wrong gap), and the fit stopped near 0 and reported
    convergence although the last risk set still pulls the coefficient to
    the root. With a gap of 2**28 to 2**32 the design keeps the values apart,
    but the far subjects dominate the curvature and the fit stopped short of
    the root (by a factor of 2 to 15) all the same. Now a fit reports
    convergence only at the root; otherwise converged_ is False with a
    warning, shifted or not."""
    x, t, e = _interior_cohort(n, gap)
    lam = 0.1 if penalty == "ridge" else 0.25 * gap / n
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty=penalty, standardize=False, lambdas=[lam], max_iter=1000, tol=1e-8
        ).fit(x + shift, t, e)
    if m.converged_:
        root = _interior_root(n, gap, penalty, lam)
        assert m.coef_[0] == pytest.approx(root, rel=1e-6)
    else:
        assert any(issubclass(w.category, ConvergenceWarning) for w in seen)


def test_a_stationary_fit_with_unresolved_contrasts_reports_its_reason():
    """The solver reaches the root but float64 risk contrasts are unresolved."""
    x, t, e = _interior_cohort(13, 1)
    with pytest.warns(ConvergenceWarning, match="too large for float64 to resolve"):
        m = PenalizedFineGrayRegression(
            penalty="ridge", standardize=False, lambdas=[0.1], max_iter=1000, tol=1e-8
        ).fit(x, t, e)
    assert m.coef_[0] == pytest.approx(_interior_root(13, 1, "ridge", 0.1), rel=1e-10)
    assert not m.converged_


@pytest.mark.parametrize("tol", [1e-2, 1e-1])
@pytest.mark.parametrize("penalty", ["ridge", "lasso"])
@pytest.mark.parametrize("gap", [1, 2**28])
def test_a_loose_tol_does_not_excuse_a_fit_far_from_stationary(gap, penalty, tol):
    """At a tol of 0.01 or 0.1, ten times tol would allow the whole score; the
    limit is capped at 0.25 of it. Ordinary fits leave under 0.03 there, the
    fits stopped short 0.75 or more: a converged fit is within a few percent
    of the root."""
    x, t, e = _interior_cohort(13, gap)
    lam = 0.1 if penalty == "ridge" else 0.25 * gap / 13
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty=penalty, standardize=False, lambdas=[lam], max_iter=1000, tol=tol
        ).fit(x, t, e)
    if m.converged_:
        root = _interior_root(13, gap, penalty, lam)
        assert m.coef_[0] == pytest.approx(root, rel=0.1)
    else:
        assert any(issubclass(w.category, ConvergenceWarning) for w in seen)


@pytest.mark.parametrize("n", [200, 2000])
def test_values_that_differ_in_the_last_digits_are_not_flagged(n):
    """Computed covariates such as k * 0.1 and k / 10 differ in the last
    digit; centring at a far bulk rounds them together. In the original risk
    sets the fit still satisfies the first-order condition: every lambda
    converges."""
    rng = np.random.default_rng(3)
    k = rng.integers(0, 100, n)
    noisy = np.where(rng.random(n) < 0.5, k * 0.1, k / 10)
    x = np.c_[np.r_[noisy[: n // 3], np.full(n - n // 3, 1e4)], rng.normal(size=n)]
    t = rng.exponential(1, n)
    e = rng.choice([0, 1, 2], n)
    m = PenalizedFineGrayRegression(n_lambda=10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.fit(x, t, e)
    assert m.converged_path_.all()


ONE_EVENT = (
    np.array([[1.0], [0.0], [0.0], [2.0]]),
    np.array([1.0, 2.0, 2.0, 2.0]),
    np.array([1, 0, 0, 0]),
)


@pytest.mark.parametrize("penalty", ["ridge", "lasso", "mcp", "scad"])
def test_a_single_event_inside_its_risk_set_converges(penalty):
    """One event at x = 1 in a risk set of 0, 0, 1, 2: the unpenalized root
    is log(2) / 2, where the score's only residual is not exactly 0. Measured
    against the residuals' own size every such fit failed; the Newton step
    in the original risk sets is about 5e-8 of the coefficient."""
    x, t, e = ONE_EVENT
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        m = PenalizedFineGrayRegression(
            penalty=penalty, standardize=False, lambdas=[0.1, 0.01, 0.0], tol=1e-7, max_iter=1000
        ).fit(x, t, e)
    assert m.converged_path_.all()
    assert m.coef_path_[0, -1] == pytest.approx(np.log(2.0) / 2.0, rel=1e-6)


@pytest.mark.parametrize("standardize", [False, True])
def test_cv_keeps_the_unpenalized_fit_of_single_event_folds(standardize):
    """Ten copies of the single-event cohort per fold: the unpenalized lambda
    has the best CV deviance (201.25334 against 201.25802 at 0.01) and is
    selected."""
    rng = np.random.default_rng(19)
    folds = np.tile(np.arange(2), 40)
    rng.shuffle(folds)
    x, t, e = np.empty(80), np.empty(80), np.empty(80, dtype=int)
    for f in (0, 1):
        x[folds == f] = np.tile([1.0, 0.0, 0.0, 2.0], 10)
        t[folds == f] = np.tile([1.0, 2.0, 2.0, 2.0], 10)
        e[folds == f] = np.tile([1, 0, 0, 0], 10)
    m = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[0.1, 0.01, 0.0], cv=2, cv_random_state=19,
        standardize=standardize, max_iter=1000, tol=1e-7,
    ).fit(x[:, None], t, e)  # fmt: skip
    assert np.all(np.isfinite(m.cv_deviance_))
    assert m.lambda_ == 0.0


@pytest.mark.parametrize(("n", "gap"), [(13, 1), (40, 3), (40, 2**28)])
@pytest.mark.parametrize("penalty", ["ridge", "lasso"])
def test_a_stopped_fit_is_caught_next_to_an_ordinary_column(n, gap, penalty):
    """With an ordinary covariate beside the far one, its effect sets the
    scale the far coefficient's move is measured on; the far coefficient
    stopped near 0 (or short) still fails the check. A fit reported as
    converged is at the root (the joint step takes LASSO at gap 2**28 from
    0.2% short of it to within 1e-6)."""
    x, t, e = _interior_cohort(n, gap)
    other = np.random.default_rng(3).normal(size=n)
    lam = 0.1 if penalty == "ridge" else 0.25 * gap / n
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty=penalty, standardize=False, lambdas=[lam], max_iter=1000, tol=1e-8
        ).fit(np.column_stack([x[:, 0], other]), t, e)
    if m.converged_:
        assert m.coef_[1] == 0.0  # the root below is that of the far column alone
        assert m.coef_[0] == pytest.approx(_interior_root(n, gap, penalty, lam), rel=1e-6)
    else:
        assert any(issubclass(w.category, ConvergenceWarning) for w in seen)


def test_an_ordinary_coefficient_moved_by_a_few_percent_is_caught():
    """Beside a column with a few far values, the check still sees an
    ordinary coefficient moved 1% from the converged fit; the far values of
    subjects with negligible weight do not set the scale."""
    rng = np.random.default_rng(3)
    n = 300
    z = rng.normal(size=n)
    far = rng.normal(size=n)
    far[:5] = 1e9
    t = rng.exponential(1, n) * np.exp(-0.7 * z)
    e = rng.choice([1, 2], n)
    c = rng.exponential(2, n)
    e[c < t] = 0
    t = np.minimum(t, c)
    x = np.column_stack([z, far])
    lam, tol = 0.01, 1e-7
    m = PenalizedFineGrayRegression(penalty="ridge", standardize=False, lambdas=[lam], tol=tol).fit(
        x, t, e
    )
    assert m.converged_
    # Exercise the coordinate diagnostic directly with the joint solution.
    _, ctx = m._prepare(x, t, e, None)
    design, scale, _, _ = pfg._standardize(x, False, ctx)
    units = pfg._line_units(design[ctx.members])
    beta, eta, penalty = m.coef_, design @ m.coef_, m._resolve_penalty()
    real = pfg._descends_in_original
    assert not real(x, scale, beta, eta, ctx, penalty, lam, tol, units)
    moved = beta.copy()
    moved[0] *= 1.01
    assert real(x, scale, moved, x @ (moved / scale), ctx, penalty, lam, tol, units)


def _beside_moderate(far):
    x1 = np.r_[np.full(10, far), -far, 0.0, 1.0]
    z = 1024.0 * np.array([4, -3, -2, -2, -2, 2, 3, 1, -3, -3, -1, 0, 0])
    t = np.r_[np.zeros(11), 1.0, 1.0]
    e = np.zeros(13, int)
    e[[0, -1]] = 1
    return np.column_stack([x1, z]), t, e


def _fit_beside_moderate(far, lam, tol):
    x, t, e = _beside_moderate(far)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty="ridge", standardize=False, lambdas=[lam], tol=tol, max_iter=600
        ).fit(x, t, e)
    # At the solution only the first ten rows contribute to the score
    # of the second coefficient. Subtract their maximum before exp.
    z = x[:10, 1] - x[0, 1]
    weights = np.exp(z * m.coef_[1])
    assert -(weights @ z) / weights.sum() == pytest.approx(13 * lam * m.coef_[1], rel=1e-9)
    return m, any(issubclass(w.category, ConvergenceWarning) for w in seen)


@pytest.mark.parametrize("far", [3.0 * 2.0**52, 3.0 * 2.0**90])
@pytest.mark.parametrize("tol", [1e-7, 1e-4])
def test_a_zero_coefficient_whose_first_step_is_tiny_is_followed(far, tol):
    """The moderate column is zero on the last risk set. At the root,
    all nonmaximal far values in the first set have negligible weight.
    The separate one-column score gives the same first coefficient."""
    m, warned = _fit_beside_moderate(far, 0.1, tol)
    assert m.coef_[0] == pytest.approx(_interior_root(13, 1, "ridge", 0.1), rel=1e-10)
    assert not m.converged_
    assert warned


def test_steps_along_a_smooth_coordinate_cross_zero():
    """Ridge is smooth at zero: a coefficient of -1e-15 whose optimum along
    its column is near 3.15 is not held at zero by the check."""
    m, warned = _fit_beside_moderate(3.0 * 2.0**52, 0.001, 0.01)
    assert m.coef_[0] == pytest.approx(_interior_root(13, 1, "ridge", 0.001), rel=1e-10)
    assert not m.converged_
    assert warned


def test_a_far_value_outside_every_risk_set_does_not_stall_a_cv_fold():
    """A subject censored at time 0 enters no risk set; its far covariate
    (-1.4e17) used to make a training fold count as able to stall, and at
    tol=1e-11 that fold stalled and its lambda lost its CV deviance."""
    x = np.zeros((14, 2))
    x[-1] = [1.0, 2.0]
    t = np.r_[0.0, np.ones(14)]
    e = np.r_[0, np.zeros(11, int), 1, 1, 1]
    out = []
    for far in (0.0, -1.4411518807585587e17):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            m = PenalizedFineGrayRegression(
                penalty="ridge",
                lambdas=[0.2, 0.05, 0.01],
                tol=1e-11,
                max_iter=2000,
                standardize=False,
                cv=3,
                cv_random_state=0,
            ).fit(np.vstack([np.full((1, 2), far), x]), t, e)
        assert not any(issubclass(w.category, ConvergenceWarning) for w in seen)
        out.append((m.cv_deviance_, m.lambda_, m.coef_))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    assert out[0][1] == out[1][1]
    np.testing.assert_array_equal(out[0][2], out[1][2])


def test_an_exact_shift_does_not_change_which_lambda_the_check_passes():
    """Integer covariates shifted exactly by (2**52, -2**52, 2**52): the
    paths are bit-identical, and the check's own steps (which shift the
    linear predictors by the column times the step) must not round the
    risk sets' differences away and leave lambda = 0 unverified."""
    rng = np.random.default_rng(43)
    x = rng.integers(-5, 6, (24, 3)).astype(float)
    t = rng.integers(1, 8, 24).astype(float)
    e = rng.permutation(np.resize([0, 1, 0, 2, 1, 0], 24))
    fits = []
    for shift in (np.zeros(3), np.array([2.0**52, -(2.0**52), 2.0**52])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits.append(
                PenalizedFineGrayRegression(
                    penalty="ridge",
                    lambdas=[0.2, 0.053, 0.005, 0.0],
                    tol=0.1,
                    max_iter=1000,
                    standardize=True,
                ).fit(x + shift, t, e)
            )
    np.testing.assert_array_equal(fits[0].converged_path_, fits[1].converged_path_)
    assert fits[0].lambda_ == fits[1].lambda_


@pytest.mark.parametrize("late", [(0.0, 5.0), (1.0, 6.0)])
@pytest.mark.parametrize("tol, magnitude", [(0.1, 1.0), (0.01, 1024.0)])
def test_far_values_in_every_quartile_leave_a_near_member_as_the_offset(tol, magnitude, late):
    """Eleven values at +-3 * 2**90 take every quartile of the column; the
    two late subjects sit at ``late``. Shifting the column by 2**52 is exact
    and the paths are identical, so the check must reach the same verdicts:
    its offset is a member's value, here one of the two late ones, not 0
    (which leaves 2**52 in their steps and rounds the 5 between them away).
    At (1, 6) no member's value keeps every difference exact, and the
    offset is still the most central member rather than 0."""
    n, f = 13, 3.0 * 2.0**90
    z = np.random.default_rng(3).integers(-3, 4, n).astype(float)
    t = np.r_[np.zeros(n - 2), 1.0, 1.0]
    e = np.zeros(n, int)
    e[[0, -1]] = 1
    out = []
    for shift in (0.0, 2.0**52):
        x = np.c_[np.r_[np.full(n - 3, f), -f, late[0], late[1]] + shift, z * magnitude]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = PenalizedFineGrayRegression(
                penalty="lasso",
                standardize=False,
                tol=tol,
                max_iter=600,
                lambdas=[0.4, 0.2, 0.1],
            ).fit(x, t, e)
        out.append((m.converged_path_.tolist(), m.lambda_))
    assert out[0] == out[1]


@pytest.mark.parametrize("tol", [1e-4, 1e-7])
def test_close_values_rounded_together_by_the_offset_are_checked_per_risk_set(tol):
    """The members' central value is 2**57, and 1 - 2**57 and 6 - 2**57 are
    one float, so one frame for all risk sets merges the two late subjects,
    the only ones in the last risk set. With the second coefficient fixed,
    the first one's conditional optimum is 0.03597 (the penalized negative
    log-likelihood falls from 1.94516 to 1.94196); the fit stops at about
    9e-27 and must not be reported converged."""
    f, c = 3.0 * 2.0**90, 2.0**57
    x = np.c_[
        np.r_[f, c, np.full(8, f), -f + 2 * c, 1.0, 6.0],
        1024.0 * np.array([2, -100, -2, -2, -2, 2, 3, 1, -3, -3, -1, 0, 1]),
    ]
    t = np.r_[np.zeros(11), 1.0, 1.0]
    e = np.array([1] + [0] * 11 + [1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty="lasso", standardize=False, lambdas=[0.1], max_iter=600, tol=tol
        ).fit(x, t, e)
    assert not m.converged_
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)


@pytest.mark.parametrize("tol", [1e-4, 1e-7])
def test_steps_added_to_large_linear_predictors_are_checked_per_risk_set(tol):
    """The six late subjects share a second covariate of 2**48, so their
    linear predictors are about -1.6e14 where the check starts, and steps of
    the first coefficient times values in -3..3 are rounded away when added
    to them. With the second coefficient fixed the first one's conditional
    optimum is 0.0183 (the penalized negative log-likelihood falls by
    0.00116); the fit stops at 0 and must not be reported converged."""
    first = [0] * 12 + [0, 1, -1, 1, -3, 3]
    second = [-3, -3, -3, 3, 3, -1, -1, -1, -4, 0, -2, -2] + [2**48] * 6
    t = np.array([0] * 12 + [1] * 6, dtype=float)
    e = np.array([1, 1, 1] + [0] * 9 + [1, 1] + [0] * 4)
    x = np.column_stack([first, second]).astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty="lasso", standardize=False, lambdas=[0.03], tol=tol
        ).fit(x, t, e)
    assert not m.converged_
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [3, 1, 2, 0]])
def test_risk_set_reference_does_not_depend_on_row_order(order):
    """One risk set of four: two members with weight 1 at x = 1 and 6, one
    at exp(-100) with x = -2**57 and one at exp(-2**75). Seen from the last
    one, -100 and 0 round together; the reference must still be a member
    with weight 1, whatever the row order. Score 2.5, information 6.25 plus
    2**114 exp(-100) / 2."""
    x = np.array([1.0, 0.0, -(2.0**57), 6.0])[order]
    eta = np.array([0.0, -(2.0**75), -100.0, 0.0])[order]
    t = np.array([2.0, 1.0, 1.0, 1.0])[order]
    e = np.array([0, 0, 0, 1])[order]
    _, ctx = PenalizedFineGrayRegression(penalty="lasso", standardize=False)._prepare(
        x[:, None], t, e, None
    )
    info, score, _ = pfg._event_stats(x, eta, ctx)(0.0, 0.0)
    assert score == pytest.approx(2.5, rel=1e-12)
    assert info == pytest.approx(6.25 + 2.0**113 * np.exp(-100.0), rel=1e-12)


@pytest.mark.parametrize("order", [[0, 1, 2], [2, 1, 0], [1, 0, 2]])
def test_risk_set_weights_keep_differences_where_far_terms_cancel(order):
    """After a step of 1, linear predictors -2**60 + x with x = [2**60, 1, 6]
    are exactly [0, 1, 6]; seen from the first member, both terms of the
    others' differences are near 2**60 and must cancel without rounding."""
    x = np.array([2.0**60, 1.0, 6.0])[order]
    eta = np.array([-(2.0**60), 0.0, 0.0])[order]
    e = np.array([0, 0, 1])[order]
    _, ctx = PenalizedFineGrayRegression(penalty="lasso", standardize=False)._prepare(
        x[:, None], np.ones(3), e, None
    )
    info, score, _ = pfg._event_stats(x, eta, ctx)(0.0, 1.0)
    w = np.exp([0.0, 1.0, 6.0])
    w /= w.sum()
    xs = np.array([2.0**60, 1.0, 6.0])
    mean = w @ xs
    assert score == pytest.approx(6.0 - mean, rel=1e-12)
    assert info == pytest.approx(w @ (xs - mean) ** 2, rel=1e-12)


@pytest.mark.parametrize("tol", [1e-4, 1e-7])
def test_far_first_member_of_a_risk_set_does_not_hide_a_descent(tol):
    """The second subject, first of the late risk set in time order, has a
    second covariate of 2**70; seen from it, the weighted late subjects' linear
    predictors round together. With the second coefficient fixed, the first
    one's right slope at zero is -1/15 at lambda .03 (optimum 0.0073, the
    loss falls by 0.00024): .03 must not be reported converged."""
    late = 2**48
    first = [3, 0, -(2**57)] + [0] * 12 + [1, 1, -1, 3, -3]
    second = [late, 2**70, late + 180, -3, -3, -3, 1, -4, -1, 0, -3, 2, -3, -1, 0]
    second += [late] * 5
    t = np.array([2, 1, 1] + [0] * 12 + [1, 1, 2, 2, 2], dtype=float)
    e = np.array([0, 0, 0] + [1] * 3 + [0] * 9 + [1, 1, 0, 0, 0])
    x = np.column_stack([first, second]).astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty="lasso", standardize=False, lambdas=[0.1, 0.03], tol=tol
        ).fit(x, t, e)
    assert not m.converged_path_[1]
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)


def test_risk_set_weights_do_not_depend_on_the_previous_reference():
    """Seen from a member 2**120 away, the weighted members' differences are
    lost even with error-free sums: the reference must be sought until it
    stays, in every row order and whatever the reference of the step
    before. Reference values from exact arithmetic."""
    from itertools import permutations

    shift = 1.1
    x = np.array([-1.1 * 2.0**120, -(2.0**57), 1.0, 6.0])
    eta = np.array([2.0**70, 2.0**57 * shift - 128.0, 0.0, 0.0])
    e = np.array([0, 0, 0, 1])
    for order in permutations(range(4)):
        o = list(order)
        _, ctx = PenalizedFineGrayRegression(penalty="lasso", standardize=False)._prepare(
            x[o, None], np.ones(4), e[o], None
        )
        stats = pfg._event_stats(x[o], eta[o], ctx)
        stats(0.0, 0.0)
        for _ in range(2):
            info, score, _ = stats(shift, shift)
            assert score == pytest.approx(0.02035068857948063, rel=1e-12)
            assert info == pytest.approx(0.10133929237174413, rel=1e-12)


def test_newton_steps_find_the_reference_after_each_step():
    """A member 1.1 * 2**170 away keeps weight 0.7 at the start and loses it
    as the coefficient grows; the steps must follow the two members that
    then carry the weight to the root log((5 - .12) / .12) / 5."""
    far = 1.1 * 2.0**170
    x = np.array([-far, -(2.0**57), 1.0, 6.0])
    eta = np.array([np.log(far * 3 * 0.7), 0.0, 0.0, 0.0])
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(4), np.array([0, 0, 0, 1]), None)
    move, _ = pfg._newton_move(x, 1.0, 0.0, eta, ctx, m._resolve_penalty(), 0.03, 0.0, 1e-6)
    assert move == pytest.approx(np.log((5.0 - 0.12) / 0.12) / 5.0, rel=1e-9)


@pytest.mark.parametrize("gap", [680.0, 700.0])
def test_newton_steps_near_overflow_are_left_unverified(gap):
    """Two subjects 700 apart in the linear predictor: the first step is
    about 8e303, finite, but splitting it for an exact product overflows.
    The move is not verified."""
    x = np.array([0.0, 1.0])
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(2), np.array([0, 1]), None)
    move, _ = pfg._newton_move(
        x, 1.0, 0.0, np.array([0.0, -gap]), ctx, m._resolve_penalty(), 0.1, 0.0, 1e-6
    )
    assert np.isinf(move)


@pytest.mark.parametrize("power", [90, 110, 120])
def test_risk_set_weights_keep_the_rounding_of_a_far_product(power):
    """The far member's linear predictor is minus the rounded product of its
    covariate 1.1 * 2**power and the step 1.1; the rounding of that product
    is carried by the other two, so the log weights are exactly
    [0, 1.1, 6.6] in every row order."""
    from fractions import Fraction
    from itertools import permutations

    far, shift = 1.1 * 2.0**power, 1.1
    product = far * shift
    tail = float(Fraction(far) * Fraction(shift) - Fraction(product))
    x = np.array([far, 1.0, 6.0])
    eta = np.array([-product, tail, tail])
    w = np.exp([0.0, 1.1, 6.6])
    w /= w.sum()
    mean = w @ x
    for order in permutations(range(3)):
        o = list(order)
        _, ctx = PenalizedFineGrayRegression(penalty="lasso", standardize=False)._prepare(
            x[o, None], np.ones(3), np.array([0, 0, 1])[o], None
        )
        info, score, _ = pfg._event_stats(x[o], eta[o], ctx)(shift, shift)
        assert score == pytest.approx(6.0 - mean, rel=1e-12)
        assert info == pytest.approx(w @ (x - mean) ** 2, rel=1e-12)


def test_risk_set_weights_split_steps_beyond_2_996():
    """A step of 1.1 * 2**998 times a covariate of 1.1: the event subject's
    linear predictor ends 2.4e283 above the other's, so it carries all the
    weight (score and information 0)."""
    shift = 1.1 * 2.0**998
    x = np.array([0.0, 1.1])
    eta = np.array([0.0, -float(x[1] * shift)])
    _, ctx = PenalizedFineGrayRegression(penalty="lasso", standardize=False)._prepare(
        x[:, None], np.ones(2), np.array([0, 1]), None
    )
    info, score, _ = pfg._event_stats(x, eta, ctx)(shift, shift)
    assert info == 0.0 and score == 0.0


@pytest.mark.parametrize("size", [2.0**990, 1e308])
def test_newton_steps_from_linear_predictors_near_the_float_limit(size):
    """Linear predictors [-size, size, size]: the two subjects at +size carry
    the weight and the move is log(7 / 3), not 0, even where their
    differences from the first one overflow."""
    x = np.array([0.0, 1.0, 0.0])
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(3), np.array([0, 1, 0]), None)
    move, _ = pfg._newton_move(
        x, 1.0, 0.0, np.array([-size, size, size]), ctx, m._resolve_penalty(), 0.1, 0.0, 1e-6
    )
    assert move == pytest.approx(np.log(7.0 / 3.0), rel=1e-12)


def test_risk_set_information_keeps_weights_that_underflow():
    """Two subjects, x = [0, 2**540], linear predictors [0, -2 log 2**540]:
    the second one's weight underflows, but times its covariate squared it
    gives an information of 1."""
    far = 2.0**540
    x = np.array([0.0, far])
    eta = np.array([0.0, -2.0 * np.log(far)])
    _, ctx = PenalizedFineGrayRegression(penalty="lasso", standardize=False)._prepare(
        x[:, None], np.ones(2), np.array([1, 0]), None
    )
    info, _, _ = pfg._event_stats(x, eta, ctx)(0.0, 0.0)
    assert info == pytest.approx(1.0, rel=1e-12)


def test_newton_steps_where_weights_underflow_go_risk_set_by_risk_set():
    """x = [0, 2**500], the coefficient at -750 / 2**500: the second
    subject's weight underflows in float64. With lasso lambda 0.1 * 2**500
    the penalized loss is least at 2**500 * coefficient = -log(4), so the
    steps move it by 750 - log(4), not 0."""
    far = 2.0**500
    beta = -750.0 / far
    x = np.array([0.0, far])
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(2), np.array([1, 0]), None)
    move, _ = pfg._newton_move(
        x, 1.0, beta, x * beta, ctx, m._resolve_penalty(), 0.1 * far, 0.0, 1e-6
    )
    assert move * far == pytest.approx(750.0 - np.log(4.0), rel=1e-12)


def test_convergence_screen_sees_a_descent_where_weights_underflow():
    """The same two subjects at 2**500 * coefficient = -750: the loss can
    fall from 150 to 0.5004, so the fit must not pass as converged even
    though in one frame the second subject's weight is 0."""
    far = 2.0**500
    x = np.array([0.0, far])
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(2), np.array([1, 0]), None)
    assert pfg._descends_in_original(
        x[:, None],
        np.ones(1),
        np.array([-750.0 / far]),
        np.array([0.0, -750.0]),
        ctx,
        m._resolve_penalty(),
        0.1 * far,
        1e-4,
        pfg._line_units(x[:, None]),
    )


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_newton_steps_where_squared_differences_overflow(order):
    """x = [0, 1.125 * 2**512] with the coefficient at -4 / x[1]: the
    information, 4.0e306, is finite but the squared difference is not. With
    lasso lambda 0.1 * x[1] the optimum is at x[1] * coefficient = -log(4),
    a move of 4 - log(4) in either row order."""
    far = 1.125 * 2.0**512
    beta = -4.0 / far
    x = np.array([0.0, far])[order]
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(2), np.array([1, 0])[order], None)
    move, _ = pfg._newton_move(
        x, 1.0, beta, x * beta, ctx, m._resolve_penalty(), 0.1 * far, 0.0, 1e-6
    )
    assert move * far == pytest.approx(4.0 - np.log(4.0), rel=1e-12)


def test_risk_set_information_where_half_the_log_weight_underflows():
    """x = [0, 2**900], linear predictors 1500 apart: exp(-750) is already
    0 in float64, but the information, (2**900 exp(-750))**2 / (1 +
    exp(-1500))**2 = 2.583862150704041e-110, is not."""
    far = 2.0**900
    x = np.array([0.0, far])
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(2), np.array([1, 0]), None)
    info, _, _ = pfg._event_stats(x, np.array([0.0, -1500.0]), ctx)(0.0, 0.0)
    assert info == pytest.approx(2.583862150704041e-110, rel=1e-13)
    move, _ = pfg._newton_move(
        x,
        1.0,
        -300.0 / far,
        np.array([0.0, -1500.0]),
        ctx,
        m._resolve_penalty(),
        0.1 * far,
        0.0,
        1e-6,
    )
    assert move * far == pytest.approx(300.0, rel=1e-12)


def test_convergence_check_compares_effects_that_underflow():
    """Three subjects, two full-rank columns times 2**900, linear predictors
    [0, -1500, -2400] from the coefficients: the largest effect (coefficient
    times spread) is below float64's range, but the first coefficient can
    still move by 300 / 2**900 and the penalized loss fall by 60."""
    far = 2.0**900
    x = far * np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    b = np.array([-300.0, -1200.0]) / far
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x, np.ones(3), np.array([1, 0, 0]), None)
    with np.errstate(all="ignore"):
        assert pfg._descends_in_original(
            x, np.ones(2), b, x @ b, ctx, m._resolve_penalty(), far / 15, 1e-4, pfg._line_units(x)
        )


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
def test_covariates_whose_difference_overflows(order):
    """x = [-2**1023, 2**1023] (their difference, 2**1024, is beyond
    float64), linear predictors 800 apart: information 1.18535e269 and
    score -6.59371e-40 are taken in halves, and the convergence check sees
    the descent (lasso lambda 0.2 * 2**1023: optimum at 2**1023 * coefficient
    = -log(4) / 2, not -400)."""
    far = 2.0**1023
    x = np.array([-far, far])[order]
    beta = -400.0 / far
    eta = x * beta
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(2), np.array([1, 0])[order], None)
    with np.errstate(all="ignore"):
        info, score, _ = pfg._event_stats(x, eta, ctx)(0.0, 0.0)
        assert info == pytest.approx(1.1853472520567766e269, rel=1e-13)
        assert score == pytest.approx(-6.5937129595122e-40, rel=1e-13)
        assert pfg._descends_in_original(
            x[:, None],
            np.ones(1),
            np.array([beta]),
            eta,
            ctx,
            m._resolve_penalty(),
            0.2 * far,
            1e-4,
            pfg._line_units(x[:, None]),
        )


@pytest.mark.parametrize("far", [1.0, 2.0**513])
def test_zero_coefficients_pass_on_the_score_where_information_overflows(far):
    """Four events at -far / 2 and four censored at far / 2: the score at
    zero over n is far / 4, below lasso lambdas 0.6 * far and 0.3 * far, so
    0 is optimal at both. With far = 2**513 the information overflows but
    the score does not; the fits still converge, and four-fold CV gives the
    same deviance as at far = 1."""
    x = np.array([-far / 2] * 4 + [far / 2] * 4)[:, None]
    t = np.ones(8)
    e = np.array([1] * 4 + [0] * 4)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(
            penalty="lasso", standardize=False, lambdas=[0.6 * far, 0.3 * far], cv=4
        ).fit(x, t, e)
    assert np.all(m.converged_path_)
    assert np.allclose(m.cv_deviance_, 23.53990207, rtol=1e-8)


@pytest.mark.parametrize("far", [1.0, 2.0**20, 2.0**500])
def test_a_nonzero_coefficient_where_information_rounds_to_zero(far):
    """x = [0, far], far * coefficient = -750: the information, about
    exp(-750) * far**2, is 0 in float64 at far = 1, but the score gap is
    0.2 * far, so the loss can fall from 150 to 0.5004 and the fit must not
    pass as converged. At the optimum, far * coefficient = -log(4), it
    passes."""
    x = np.array([0.0, far])[:, None]
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x, np.ones(2), np.array([1, 0]), None)
    for y, moves in [(-750.0, True), (-np.log(4.0), False)]:
        b = np.array([y / far])
        with np.errstate(all="ignore"):
            got = pfg._descends_in_original(
                x,
                np.ones(1),
                b,
                x[:, 0] * b[0],
                ctx,
                m._resolve_penalty(),
                0.1 * far,
                1e-4,
                pfg._line_units(x),
            )
        assert got is moves


@pytest.mark.parametrize("divisor", [1.0, 2.0**1023])
def test_covariates_at_the_float_limit_in_either_unit(divisor):
    """x = [-2**1023, 2**1023] / divisor, linear predictors 8 apart: the
    information overflows in the original unit only; the descent (optimum
    at log(4) apart, lasso lambda 0.2 * 2**1023 / divisor) is seen in both."""
    far = 2.0**1023
    x = (np.array([-far, far]) / divisor)[:, None]
    b = np.array([-2.0 / far])
    eta = np.array([-far, far]) * b[0]
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x, np.ones(2), np.array([1, 0]), None)
    with np.errstate(all="ignore"):
        assert pfg._descends_in_original(
            x,
            np.array([1.0 / divisor]),
            b,
            eta,
            ctx,
            m._resolve_penalty(),
            0.2 * far,
            1e-4,
            pfg._line_units(x),
        )


@pytest.mark.parametrize(("ratio", "moves"), [(0.1, True), (0.25, False)])
def test_a_zero_coefficient_where_information_rounds_to_zero(ratio, moves):
    """An event at x = 0 and a censored subject at x = 2**-537, at the same
    time: the information at 0, about 2**-1076, rounds to 0, but the score
    at 0, -0.5 * x[1], is enough. Above lasso lambda 0.2 * x[1] (here 0.25
    * x[1]) zero is optimal; below it (0.1 * x[1]) the optimum is at x[1] *
    coefficient = -log(4), so a fit left at zero must not pass as
    converged."""
    far = 2.0**-537
    x = np.array([[0.0], [far]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty="lasso", standardize=False, lambdas=[ratio * far]
        ).fit(x, np.ones(2), np.array([1, 0]))
    stopped = bool(m.coef_path_[0, 0] == 0.0)
    assert bool(m.converged_path_[0]) is not (moves and stopped)
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught) is (moves and stopped)


@pytest.mark.parametrize("far", [2.0**-537, 2.0**-600, 1.0, 2.0**1023])
@pytest.mark.parametrize(("lam", "expected"), [(0.1, -np.log(9.0)), (0.5, 0.0)])
def test_standardized_columns_whose_variance_is_outside_float64(far, lam, expected):
    """An event at x = 0 and a censored subject at x = far, at the same
    time: the standard deviation far / 2 is in float64's range, but its
    square is not at far = 2**-537 (it underflowed and the column was dropped
    as constant) or at 2**1023. With lasso lambda 0.1 the optimum is at
    far * coefficient = -log(9); at 0.5 it is 0."""
    x = np.array([[0.0], [far]])
    with np.errstate(all="ignore"):
        m = PenalizedFineGrayRegression(penalty="lasso", lambdas=[lam]).fit(
            x, np.ones(2), np.array([1, 0])
        )
    assert bool(m.converged_path_[0])
    assert m.coef_[0] * far == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("power", [1022, 1023])
@pytest.mark.parametrize("n", [2, 8])
def test_standardized_columns_whose_differences_overflow(power, n):
    """Events at -2**power and censored subjects at +2**power, all at the
    same time: at 2**1023 the difference from the reference overflowed, the
    standard deviation came out NaN and the column was dropped. The fit, its
    predictions and (n = 8) the four-fold CV deviance must equal those of
    the same data at -1 and +1."""
    e = np.repeat([1, 0], n // 2)
    t = np.ones(n)
    cv = 4 if n == 8 else None
    fits = []
    for x in [(1 - 2 * e)[:, None] * 1.0, (1 - 2 * e)[:, None] * 2.0**power]:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            m = PenalizedFineGrayRegression(
                penalty="lasso", lambdas=[0.6, 0.1, 0.03], cv=cv, cv_random_state=7, n_jobs=1
            ).fit(x, t, e)
            fits.append((m, m.predict_cumulative_incidence(x)))
    (near, cif_near), (far, cif_far) = fits
    assert np.all(far.converged_path_)
    assert far.lambda_ == near.lambda_ == 0.03
    assert far.coef_[0] * 2.0**power == pytest.approx(near.coef_[0], rel=1e-14)
    assert np.allclose(cif_far, cif_near, rtol=1e-14, atol=0.0)
    if cv:
        assert np.allclose(far.cv_deviance_, near.cv_deviance_, rtol=1e-14, atol=0.0)


def test_coefficients_beyond_float64_in_the_unit_of_x_are_not_selected():
    """x = [0, 2**-1074 * 2**51] = [0, 2**-1023]: the standardized
    coefficient at lasso lambda 0.1, -log(3), is -1.97497e308 in the unit of
    X, beyond float64. That lambda is not reported as converged (alone it
    warns), and with lambda 0.49 also on the path, 0.49 is selected."""
    x = np.array([[0.0], [2.0**-1023]])
    t, e = np.ones(2), np.array([1, 0])
    with (
        pytest.warns(ConvergenceWarning, match="beyond float64's range"),
        np.errstate(all="ignore"),
    ):
        alone = PenalizedFineGrayRegression(penalty="lasso", lambdas=[0.1]).fit(x, t, e)
    assert not alone.converged_
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        both = PenalizedFineGrayRegression(penalty="lasso", lambdas=[0.49, 0.1]).fit(x, t, e)
    assert both.lambda_ == 0.49 and both.converged_
    assert both.converged_path_.tolist() == [True, False]
    assert np.all(np.isfinite(both.coef_))
    assert np.all(np.isfinite(both.predict_cumulative_incidence(x)))


def test_a_newton_step_at_infinite_curvature_is_unverified():
    """x = [0, 3 * 2**512], linear predictors [0, -5.75], lasso lambda 0.01 *
    x[1]: the information is finite at the start and overflows after the
    first step. The move to the optimum, at x[1] * coefficient = log(0.02 /
    0.98), is 1.85818; an infinite curvature gave a wrong move (5.32069), so
    it is left unverified, while in a unit 16 times smaller it is exact."""
    far = 3.0 * 2.0**512
    x = np.array([0.0, far])
    eta = np.array([0.0, -5.75])
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False)
    _, ctx = m._prepare(x[:, None], np.ones(2), np.array([1, 0]), None)
    pen = m._resolve_penalty()
    with np.errstate(all="ignore"):
        for divisor, expected in [(1.0, np.inf), (16.0, 5.75 + np.log(0.02 / 0.98))]:
            move, _ = pfg._newton_move(
                x / divisor,
                1 / divisor,
                -5.75 / far * divisor,
                eta,
                ctx,
                pen,
                0.01 * far,
                0.0,
                1e-6,
            )
            assert move * far / divisor == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("small", [-20, -60, -100])
def test_cv_scores_a_fold_whose_scale_is_far_below_the_columns_largest_value(small):
    """Nine subjects: one censored before the only event time at x =
    2**1023, the others at 0 or 2**small. At lasso lambdas 0.9 and 0.6 every
    training fit is at zero, so the three-fold CV deviance is that of the
    null model, 22.69701795 at both. A fold without the large value has a
    standard deviation near 2**small, which in a unit near 2**-1020 had
    underflowed (both lambdas unscored)."""
    e = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0])
    t = np.r_[0.0, np.ones(8)]
    x = np.r_[2.0**1023, np.array([0, 1, 0, 1, 1, 0, 1, 0]) * 2.0**small][:, None]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(
            penalty="lasso", lambdas=[0.9, 0.6], cv=3, cv_random_state=7, n_jobs=1
        ).fit(x, t, e)
    assert np.allclose(m.cv_deviance_, 22.697017947018814, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize(
    ("member", "lambdas", "expected"),
    [
        (True, [0.9, 0.6], [24.06523834842039] * 2),
        (False, [0.6, 0.1, 0.03], [22.697017947018814, 20.942189863958674, 20.563492052487213]),
    ],
)
def test_cv_scores_fold_coefficients_in_the_unit_of_a_far_value(member, lambdas, expected):
    """Nine subjects, one at x = 2**1023: in every risk set (all training
    coefficients 0), or censored before the only event time with the others
    at 0 and 2**-60 (some training coefficients not 0). The CV deviances are
    those computed directly; converting a fold's coefficients to the unit
    of the full-data score had lost them (NaN)."""
    e = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0])
    t = np.ones(9) if member else np.r_[0.0, np.ones(8)]
    small = (1 - e[1:]) if not member else np.array([0, 1, 0, 1, 1, 0, 1, 0])
    x = np.r_[2.0**1023, small * 2.0**-60][:, None]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(
            penalty="lasso", lambdas=lambdas, cv=3, cv_random_state=7, n_jobs=1
        ).fit(x, t, e)
    assert np.allclose(m.cv_deviance_, expected, rtol=1e-12, atol=0.0)
    if not member:
        assert m.lambda_ == 0.03


def test_cv_score_unit_is_set_by_subjects_in_a_risk_set():
    """As above with the far value censored before the only event time, the
    others at 0 and 2**-1016, lambdas 0.6 and 0.03: a fold's coefficient,
    -2.2e306, is finite, but in a unit set by the far value (which enters
    no risk set) it overflowed, 0.03 had no CV deviance and 0.6 was
    selected. Direct deviances: 22.69701795 and 20.56349205."""
    e = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0])
    t = np.r_[0.0, np.ones(8)]
    x = np.r_[2.0**1023, (1 - e[1:]) * 2.0**-1016][:, None]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(
            penalty="lasso", lambdas=[0.6, 0.03], cv=3, cv_random_state=7, n_jobs=1
        ).fit(x, t, e)
    assert np.allclose(m.cv_deviance_, [22.697017947018814, 20.563492052487213], rtol=1e-12)
    assert m.lambda_ == 0.03


def test_cv_score_unit_from_risk_sets_keeps_the_selected_lambda_and_predictions():
    """The same nine subjects with a second, binary column that is 1 for the
    first two events. Direct CV deviances at lambdas 0.6 and 0.03 are
    22.69701795 and 20.07612843, so 0.03 is selected, with predicted
    cumulative incidences 0.29674937 and 0.61088260 at first column 0 and
    second column 0 or 1 (selecting 0.6 had predicted 0.3935 for both)."""
    e = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0])
    t = np.r_[0.0, np.ones(8)]
    first = np.r_[2.0**1023, (1 - e[1:]) * 2.0**-1016]
    x = np.column_stack([first, [0, 1, 1, 0, 0, 0, 0, 0, 0]])
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(
            penalty="lasso", lambdas=[0.6, 0.03], cv=3, cv_random_state=7, n_jobs=1
        ).fit(x, t, e)
        cif = m.predict_cumulative_incidence(np.array([[0.0, 0.0], [0.0, 1.0]])).ravel()
    assert np.allclose(m.cv_deviance_, [22.69701795, 20.07612843], rtol=0.0, atol=1e-8)
    assert m.lambda_ == 0.03
    assert np.allclose(cif, [0.29674937, 0.61088260], rtol=0.0, atol=1e-8)


def test_a_fit_that_still_decreases_is_not_stalled():
    """48 subjects, one column with one value at -2**32 (so the fit may
    stall), ridge lambda 0.003: the objective still fell at sweep 100, but
    the stall count had started from inf - rounding(inf) = NaN and never
    reset, so every such fit stopped as stalled after 100 sweeps. It now
    converges, and on the path [0.2, 0.03, 0.003] BIC selects 0.003, not
    0.2."""
    rng = np.random.default_rng(921)
    n = 48
    t = rng.integers(1, 12, n).astype(float)
    e = rng.choice([0, 1, 2], n, p=[0.25, 0.50, 0.25])
    anchor = rng.integers(-8, 9, n).astype(float)
    anchor[9] = -(2.0**32)
    signal = rng.integers(-12, 13, n).astype(float)
    noise = rng.integers(-9, 10, n).astype(float)
    x = np.column_stack((anchor, signal, signal + 0.25 * noise))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.2, 0.03, 0.003], tol=1e-8, max_iter=6000
        ).fit(x, t, e)
    assert not [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert np.all(m.converged_path_)
    assert m.lambda_ == 0.003


@pytest.mark.parametrize("power", [0, -535, -537, -1000, 513, 1023])
def test_exact_change_of_unit_leaves_flags_and_cv_unchanged(power):
    """Four subjects at one time (two target events, a competing event, a
    censoring), ridge lambdas 0.15 and 0.03, two-fold CV, the column times
    2**power: the convergence check lost the curvature in the unit of X
    (squares underflowed below 2**-500, the ridge term overflowed at
    2**513), so both lambdas were flagged and CV had no score. Flags, CV
    deviances and the coefficients scaled back are those at power 0."""
    x = np.ldexp(np.array([2.0, -2.0, 3.0, -1.0])[:, None] / 4, power)
    t = np.full(4, 3.0)
    e = np.array([1, 0, 1, 2])
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(
            penalty="ridge",
            lambdas=[0.15, 0.03],
            tol=1e-10,
            max_iter=2000,
            cv=2,
            cv_random_state=6,
        ).fit(x, t, e)
    assert np.all(m.converged_path_)
    assert np.allclose(m.cv_deviance_, [6.36546127, 6.439122], rtol=0.0, atol=1e-7)
    assert np.allclose(np.ldexp(m.coef_path_[0], power), [1.66835493, 2.48189915], atol=1e-7)


@pytest.mark.parametrize(
    ("power", "lambdas", "expected"),
    [
        (1015, [0.55, 0.1, 0.018], [3.3186981749e306, 5.8877267054e306, 6.9951717190e306]),
        (1020, [0.55, 0.1, 0.018], [1.0619834160e308, np.nan, np.nan]),
    ],
)
def test_cv_deviances_near_the_float64_limit(power, lambdas, expected):
    """Twelve subjects at one time, one held out at 2**power: the CV deviances
    are near float64's limit. Their standard error (one fold scores, so it
    equals the deviance) had overflowed to inf; a deviance beyond float64
    (2**1020: 1.88e308 and 2.24e308) was inf and reached the one-SE rule.
    It now has no CV deviance, with a warning, and alone it raises the CV
    error that names the cause."""
    x = np.array([-0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])
    x[0] = 2.0**power
    t = np.full(12, 4.0)
    e = np.array([0, 0, 2, 0, 1, 0, 1, 1, 0, 1, 1, 1])
    opts = dict(penalty="ridge", max_iter=2000, tol=1e-9, cv=3, cv_random_state=26)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(lambdas=lambdas, **opts).fit(x[:, None], t, e)
    assert np.allclose(m.cv_deviance_, expected, rtol=1e-9, equal_nan=True)
    assert np.allclose(m.cv_deviance_se_, expected, rtol=1e-9, equal_nan=True)
    if power == 1020:
        with (
            pytest.warns(ConvergenceWarning, match="beyond float64's range"),
            np.errstate(all="ignore"),
        ):
            PenalizedFineGrayRegression(lambdas=lambdas, **opts).fit(x[:, None], t, e)
        with (
            pytest.raises(ValueError, match="CV deviance is beyond"),
            np.errstate(all="ignore"),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            PenalizedFineGrayRegression(lambdas=[0.018], **opts).fit(x[:, None], t, e)


@pytest.mark.parametrize("power", [-1000, -537, -100, 0, 100, 513, 900])
def test_convergence_check_unit_is_canonical(power):
    """The check rescales every column by the power of two that brings its
    members' span into [0.5, 1): a column given in another power-of-two unit
    (here 2**power) reaches the check as the same numbers, bit for bit."""
    rng = np.random.default_rng(11)
    x = np.c_[rng.normal(size=40), rng.exponential(size=40) * 3.0, np.r_[np.zeros(20), np.ones(20)]]
    scale = np.array([0.7, 1.9, 0.5])
    members = np.ones(40, bool)
    members[:3] = False
    shift = np.array([power, power, 0])
    beta = np.array([0.3, -1.2, 0.0])
    a = pfg._check_units(x, scale, members, beta)
    b = pfg._check_units(np.ldexp(x, shift), np.ldexp(scale, shift), members, beta)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    span = np.ptp(a[0][members], axis=0)
    assert np.all((span >= 0.5) & (span < 1.0))


def _check_in_unit(x, t, e, beta, eta, penalty, lam, power):
    xk = np.ldexp(x, power)
    m = PenalizedFineGrayRegression(penalty=penalty, standardize=False)
    _, ctx = m._prepare(xk, t, e, None)
    with np.errstate(all="ignore"):
        return pfg._descends_in_original(
            xk,
            np.ldexp(np.ones(x.shape[1]), power),
            beta,
            eta,
            ctx,
            m._resolve_penalty(),
            lam,
            1e-4,
            pfg._line_units(xk),
        )


@pytest.mark.parametrize("power", [-1000, -600, -537, -100, 0, 100, 513, 1000])
@pytest.mark.parametrize("lam", [0.15, 0.03])
def test_check_passes_an_optimum_and_catches_a_descent_in_every_unit(power, lam):
    """The four subjects of the unit-change test, ridge, fitted tightly in
    their own unit: the optimum passes the check and coefficients at 0.5 and
    0.9 of it are caught, with the column (and the scale) in units 2**power
    and the standardized coefficient and linear predictors as they are."""
    x = (np.array([2.0, -2.0, 3.0, -1.0]) / 4)[:, None]
    t = np.full(4, 3.0)
    e = np.array([1, 0, 1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = (
            PenalizedFineGrayRegression(
                penalty="ridge", lambdas=[lam], tol=1e-12, max_iter=5000, standardize=False
            )
            .fit(x, t, e)
            .coef_
        )
    assert not _check_in_unit(x, t, e, b, x @ b, "ridge", lam, power)
    for frac in (0.5, 0.9):
        assert _check_in_unit(x, t, e, frac * b, x @ (frac * b), "ridge", lam, power)


@pytest.mark.parametrize("power", [40, 500, 900, 1021, 1022, 1023])
def test_check_unit_keeps_the_coefficient_finite(power):
    """A constructed case: three subjects at one time, x = [0, 1, 2**power],
    only x = 0 an event, lasso lambda 1/15 without standardization. At
    2**1023 the check's unit (span into [0.5, 1)) made the scale 2**-1024
    and the coefficient in that unit -inf, so -1.2 and -1.65 passed. The
    unit stops where the coefficient stays finite: the optimum log(1/4)
    passes and -0.9, -1.2 and -1.65 (the loss falls from 0.50567 to 0.50040
    at -1.65) are caught."""
    x = np.array([[0.0], [1.0], [2.0**power]])
    m = PenalizedFineGrayRegression(standardize=False, penalty="lasso", lambdas=[0.2 / 3])
    _, ctx = m._prepare(x, np.ones(3), np.array([1, 0, 0]), None)
    got = []
    with np.errstate(all="ignore"):
        for y in [np.log(0.25), -0.9, -1.2, -1.65]:
            got.append(
                pfg._descends_in_original(
                    x,
                    np.ones(1),
                    np.array([y]),
                    x[:, 0] * y,
                    ctx,
                    m._resolve_penalty(),
                    0.2 / 3,
                    1e-4,
                    pfg._line_units(x),
                )
            )
    assert got == [False, True, True, True]


@pytest.mark.parametrize("far", [0.0, 2.0**1022, 2.0**1023])
def test_check_unit_ignores_a_subject_outside_every_risk_set(far):
    """A constructed case: x = [0, 2**-1022, far], times [2, 2, 1], only the
    first an event, lasso lambda (0.2 / 3) * 2**-1022 without
    standardization. The third subject is censored before the event and has
    no weight in any risk set, but its value capped the check's unit, and at
    far = 2**1023 the coefficient in that unit was -inf, so y = -1.2 and
    -1.65 (y = 2**-1022 * coefficient) passed. The optimum y = log(1/4)
    passes and both are caught, whatever far is."""
    f = 2.0**-1022
    lam = f * 0.2 / 3
    x = np.array([0.0, f, far])[:, None]
    m = PenalizedFineGrayRegression(penalty="lasso", standardize=False, lambdas=[lam])
    _, ctx = m._prepare(x, np.array([2.0, 2.0, 1.0]), np.array([1, 0, 0]), None)
    std, scale, _, _ = pfg._standardize(x, False, ctx)
    units = pfg._line_units(std[ctx.members])
    got = []
    with np.errstate(all="ignore"):
        for y in (np.log(0.25), -1.2, -1.65):
            b = np.array([y / f])
            got.append(
                pfg._descends_in_original(
                    x, scale, b, std @ b, ctx, m._resolve_penalty(), lam, 1e-4, units
                )
            )
    assert got == [False, True, True]


@pytest.mark.parametrize("name", ["penalized", "fine_gray"])
def test_cif_after_an_exact_shift_in_an_extreme_unit(name):
    """A constructed case: an exact shift of 2**52 with the column in units of
    2**531 changed the penalized CIF at time 6 from 0.6871 to 0.7453 while
    both fits reported convergence. The centring test squared the median and
    overflowed, so the shifted column was left uncentred. In units of
    2**971 the two middle values are both 2**1023 and their mean overflowed,
    so the centre was inf. Every unit and shift now gives the CIF of the
    plain column, with no numpy warning."""
    x = np.array([6, 0, 1, -1, 2, -2, 0, 1, -1, 0, -1, 1, 0, -2, 2, 0, 1, -1.0])[:, None]
    t = np.array([0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 10.0])
    e = np.array([1, 0, 1, 2, 1, 0, 1, 2, 0, 1, 2, 1, 2, 0, 0, 1, 0, 0])

    def cif(shift, k):
        X = np.ldexp(x + shift, k)
        assert np.array_equal(np.ldexp(X, -k) - shift, x)
        if name == "penalized":
            m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.024], tol=1e-10)
        else:
            m = FineGrayRegression()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            m.fit(X, t, e)
            assert m.converged_
            return m.predict_cumulative_incidence(np.ldexp([[2.0 + shift]], k), [6.0])[0, 0]

    plain = cif(0.0, 0)
    for shift in (0.0, 2.0**52, -(2.0**52)):
        for k in (0, 531, 971, -600):
            assert cif(shift, k) == pytest.approx(plain, rel=1e-9)


@pytest.mark.parametrize("name", ["penalized", "fine_gray"])
def test_cif_before_the_first_event_for_a_row_whose_predictor_overflows(name):
    """A constructed case: with a coefficient near 7.6, a row at the largest
    float has an infinite linear predictor, and its CIF before the first
    target event (time 4) was NaN. The baseline there is exactly 0, so the
    CIF is 0; from the first event on it is 1."""
    x = np.array(
        [0.4, 0, 0.1, -0.1, 0.2, -0.2, 0, 0.1, -0.1, 0, -0.1, 0.1, 0, -0.2, 0.2, 0, 0.1, -0.1]
    )
    t = np.array([4, 4, 5, 5, 6, 6, 7, 8, 8, 9, 9, 10, 10, 11, 12, 12, 13, 14.0])
    e = np.array([1, 0, 1, 2, 1, 0, 1, 2, 0, 1, 2, 1, 2, 0, 0, 1, 0, 0])
    if name == "penalized":
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0], tol=1e-9)
    else:
        m = FineGrayRegression(max_iter=80)
    m.fit(x[:, None], t, e)
    q = np.array([[np.finfo(float).max], [0.1]])
    with np.errstate(over="ignore"):
        cif = m.predict_cumulative_incidence(q, [2.0, 3.999, 4.0, 5.0])
    assert np.array_equal(cif[0], [0.0, 0.0, 1.0, 1.0])
    assert np.array_equal(cif[1, :2], [0.0, 0.0]) and np.all(cif[1, 2:] > 0)


@pytest.mark.parametrize("k", [0, -400, 400])
@pytest.mark.parametrize("far", [2.0**600, -(2.0**600)])
def test_centre_kept_with_one_member_far_above_the_rest(k, far):
    """A constructed case: members [100, 100, 100, 101, 99, 2**700]. The median 100
    is far from zero against the median absolute deviation 0.5, so the
    centre is 100 in every power-of-two unit. Scaled by the largest value,
    the squares of both underflowed to 0 and the centre was 0."""
    X = np.ldexp(np.array([100, 100, 100, 101, 99, far])[:, None], k)
    centre = _shift_centre(X, np.ones(6, bool))
    assert centre[0] == np.ldexp(100.0, k)


def test_median_of_two_middle_values_near_the_largest_float():
    """np.median adds the two middle values first: both near 2**1023, the
    sum overflows. The centre is their exact mean."""
    big = np.finfo(float).max
    X = np.array([big, big, np.nextafter(big, 0), 1.0])[:, None]
    assert _median_ref(X)[0] == 0.5 * big + 0.5 * np.nextafter(big, 0)


def _unit_fit_and_cif(model, z, t, e, q, k):
    """Fit on z * 2**k with numpy warnings as errors; CIF at time 1 for q * 2**k."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model.fit(np.ldexp(z, k), t, e)
        cif = None
        if q is not None:
            cif = model.predict_cumulative_incidence(np.ldexp(q, k), [1.0])[:, 0]
    return model, cif


@pytest.mark.parametrize("name", ["fine_gray", "robust", "cox", "penalized"])
def test_rows_at_both_ends_of_the_float_range(name):
    """A constructed case: two members at -1 and eight near +1, all times 2**1023.
    The median is 2**1023 and the members at -2**1023 cannot be shifted by
    it (the difference overflows); the column is fitted as given, and every
    unit gives the coefficient and CIF of the plain column."""
    d = 2.0**-51
    z = np.array([-1, -1, 1, 1, 1 + d, 1 - d, 1 + d, 1 - d, 1, 1.0])[:, None]
    e = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 0])
    t = np.ones(10)
    make = {
        "fine_gray": lambda: FineGrayRegression(),
        "robust": lambda: FineGrayRegression(robust_se=True),
        "cox": lambda: CauseSpecificCox(),
        "penalized": lambda: PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.024], tol=1e-10
        ),
    }[name]
    q = None if name == "cox" else z[[0, 2]]
    plain, cif0 = _unit_fit_and_cif(make(), z, t, e, q, 0)
    for k in (970, 1022, 1023):
        m, cif = _unit_fit_and_cif(make(), z, t, e, q, k)
        assert m.converged_ == plain.converged_
        assert np.ldexp(m.coef_, k) == pytest.approx(plain.coef_, rel=1e-9)
        if cif is not None:
            assert cif == pytest.approx(cif0, rel=1e-9)


@pytest.mark.parametrize("name", ["fine_gray", "penalized"])
def test_new_row_at_the_other_end_of_the_float_range(name, tmp_path):
    """A constructed case: 66 subjects at 1 -+ 1/64 times 2**1023, the training
    centre near 2**1023. A new row at -2**1023 differs from it by more than
    float64 holds, but its linear predictor does not: its CIF (0.0103 for
    the Fine-Gray fit, by a closed form) is the same in every unit, also
    after saving and loading. With a zero coefficient (six subjects) every
    row gets the same CIF."""
    z = np.repeat([1 - 1 / 64, 1 + 1 / 64], 33)[:, None]
    e = np.r_[np.ones(16), np.zeros(17), np.ones(17), np.zeros(16)].astype(int)
    t = np.ones(len(e))
    q = np.array([[-1.0], [1.0]])

    def make():
        if name == "fine_gray":
            return FineGrayRegression()
        return PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.024], tol=1e-10)

    _, cif0 = _unit_fit_and_cif(make(), z, t, e, q, 0)
    if name == "fine_gray":
        b = 32 * np.log(17 / 16)
        assert cif0[0] == pytest.approx(
            -np.expm1(-np.exp(-2 * b) / (2 * np.cosh(b / 64))), rel=1e-8
        )
    for k in (1022, 1023):
        m, cif = _unit_fit_and_cif(make(), z, t, e, q, k)
        assert cif == pytest.approx(cif0, rel=1e-9)
        if name == "fine_gray":
            m.save(tmp_path / f"m{k}.crm")
            again = load(tmp_path / f"m{k}.crm")
            assert np.array_equal(
                again.predict_cumulative_incidence(np.ldexp(q, k), [1.0])[:, 0], cif
            )

    z6 = np.array([1 - 2.0**-6] * 3 + [1 + 2.0**-6] * 3)[:, None]
    e6 = np.array([1, 0, 0, 1, 0, 0])
    m, cif = _unit_fit_and_cif(make(), z6, np.ones(6), e6, q, 1023)
    assert m.coef_[0] == 0.0
    assert cif == pytest.approx([1 - np.exp(-2 / 6)] * 2, rel=1e-8)


@pytest.mark.parametrize("name", ["fine_gray", "robust", "cox"])
def test_subject_outside_every_risk_set_at_the_other_end_of_the_float_range(name):
    """Members near 1000 * 2**1013 are centred at their median; a subject
    censored before the first event at -(largest float) cannot be shifted by
    it. It has no part in the partial likelihood, so the fit does not
    change and the centring is kept."""
    rng = np.random.default_rng(3)
    z = rng.standard_normal(40)
    t = np.r_[rng.exponential(1.0, 40) + 0.5, 0.1]
    e = np.r_[rng.integers(0, 3, 40), 0]
    make = {
        "fine_gray": lambda: FineGrayRegression(),
        "robust": lambda: FineGrayRegression(robust_se=True),
        "cox": lambda: CauseSpecificCox(),
    }[name]
    fits = []
    for v in (0.0, -np.finfo(float).max, np.finfo(float).max):
        X = np.r_[np.ldexp(1000 + z, 1013), v][:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fits.append(make().fit(X, t, e))
    for m in fits[1:]:
        assert m.converged_ and fits[0].converged_
        assert m.coef_ == pytest.approx(fits[0].coef_, rel=1e-12)
        assert m.se_ == pytest.approx(fits[0].se_, rel=1e-12)
        if name != "cox":
            assert np.array_equal(m._state.x_centre, fits[0]._state.x_centre)


@pytest.mark.parametrize("name", ["fine_gray", "penalized"])
def test_a_far_new_row_does_not_change_the_other_rows_of_its_batch(name):
    """A constructed case: a factorial cohort with the first column near 2**1023
    and the second at 2**-1025 (coefficient near 1.2e308). A new row at the
    other end of the first column's range was handled by doubling every
    coefficient, so the second became inf and the other rows of the batch
    got 0, NaN and 1. Each row now gets its plain-unit CIF, alone or in a
    batch."""
    z = np.repeat([[-1, -1], [-1, 1], [1, -1], [1, 1]], 3, axis=0).astype(float)
    z[:, 0] = 1 + z[:, 0] / 64
    t = np.ones(12)
    e = np.r_[[1, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 0]]
    q = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0], [-1.0, -1.0]])

    def cifs(powers):
        if name == "fine_gray":
            m = FineGrayRegression()
        else:
            m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0], tol=1e-10)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            m.fit(np.ldexp(z, powers), t, e)
            query = np.ldexp(q, powers)
            batch = m.predict_cumulative_incidence(query, [1.0])[:, 0]
            alone = [m.predict_cumulative_incidence(r[None, :], [1.0])[0, 0] for r in query]
            # a row's result does not depend on the other rows of its batch
            flipped = query.copy()
            flipped[3, 0] = -flipped[3, 0]
            again = m.predict_cumulative_incidence(flipped, [1.0])[:, 0]
            assert np.array_equal(again[:3], batch[:3])
        return batch, np.array(alone)

    plain, _ = cifs((0, 0))
    for powers in [(1023, -1023), (1023, -1025)]:
        batch, alone = cifs(powers)
        assert batch == pytest.approx(plain, rel=1e-9)
        assert alone == pytest.approx(plain, rel=1e-9)


@pytest.mark.parametrize("name", ["fine_gray", "penalized"])
def test_new_row_at_the_other_end_from_an_offset_subject(name):
    """A constructed case: the training centre is 0, but the subjects the first
    risk set is taken relative to sit at the far positive end of the second
    column (2**1023 times 1). A new row at the negative end differs from them
    by more than float64 holds; its CIF (0.39534 by a direct risk-set sum)
    was 1. It is now the same in every unit, alone or in a batch."""
    far = 2.0**47
    t = np.array([1, 1, 2, 2, 3, 3, 3, 3, 3, 3.0])
    e = np.array([1, 0, 1, 1, 2, 0, 0, 2, 0, 0])
    z = np.column_stack(
        (
            [far, far, 1, 0, 1, 0, 0, 0, 0, 0],
            [1.0, 1.0, 0.125, 0.25, 0.5, 0, 0.375, -0.125, 0.25, 0.125],
        )
    )
    q = np.array([[far, 1.0], [far - 2, -1.0], [far - 2.25, -1.25]])
    for k in (0, 1022, 1023):
        power = np.array([0, k])
        if name == "fine_gray":
            m = FineGrayRegression(gtol=1e-8, max_iter=150)
        else:
            m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0], tol=1e-10)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            m.fit(np.ldexp(z, power), t, e)
            xq = np.ldexp(q, power)
            batch = m.predict_cumulative_incidence(xq, [1.0])[:, 0]
            alone = [m.predict_cumulative_incidence(r[None, :], [1.0]).item() for r in xq]
        b = np.ldexp(m.coef_, power)
        den = np.exp((z - z[0]) @ b).sum()
        want = -np.expm1(-np.exp((q - z[0]) @ b) / den)
        assert batch == pytest.approx(want, rel=1e-9)
        assert alone == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("name", ["fine_gray", "penalized"])
def test_prediction_keeps_the_remainder_of_terms_that_cancel(name):
    """A constructed case: two terms of order 1e19 cancel exactly and leave a
    linear predictor of -1.75. The float64 dot product returned 0, and the
    cumulative incidence at time 2 was 0.342 instead of 0.0702, with no
    warning. Alone and in a batch, it now matches the direct risk-set sum;
    an ordinary row in the same batch is unchanged."""
    from itertools import product

    z = np.array(list(product([-1.0, 1.0], repeat=3)))
    x = np.repeat(z, 6, axis=0)
    counts = (3 + z @ [1, 1, -1]).astype(int)
    e = np.concatenate([np.r_[np.ones(d), np.zeros(6 - d)] for d in counts])
    t = np.full(len(e), 2.0)
    if name == "fine_gray":
        m = FineGrayRegression().fit(x, t, e)
    else:
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0]).fit(x, t, e)
    b = m.coef_
    q = np.array([[np.ldexp(b[2], 65), -1.75 / b[1], -np.ldexp(b[0], 65)]])
    assert float(np.asarray(q @ b)[0]) != pytest.approx(-1.75)  # the float64 sum loses it
    want = -np.expm1(-e.sum() * np.exp(-1.75) / np.exp(x @ b).sum())
    alone = m.predict_cumulative_incidence(q, [2.0]).item()
    plain = m.predict_cumulative_incidence(x[:1], [2.0]).item()
    batch = m.predict_cumulative_incidence(np.vstack([x[:1], q]), [2.0])[:, 0]
    assert alone == pytest.approx(want, rel=1e-12)
    assert batch[1] == alone
    assert batch[0] == plain


def test_relative_linear_counts_every_subtraction_in_its_bound():
    """A first subtraction can round away what a second one would expose:
    ``1 - 2**60`` rounds to ``-2**60``, and subtracting ``-2**60`` then gives
    0, with a final difference of 0. The exact value is 1."""
    out = _relative_linear(
        np.array([[1.0, 0.5]]),
        [np.array([2.0**60, 0.0]), np.array([-(2.0**60), 0.0])],
        np.array([1.0, 2.0]),
    )
    assert out.tolist() == [2.0]
    # an ordinary row is the ordinary product, bit for bit
    xs = np.array([[0.3, -1.2], [2.5, 0.7]])
    c, b = np.array([0.1, 0.2]), np.array([0.7, -1.3])
    assert np.array_equal(_relative_linear(xs, [c], b), (xs - c) @ b)


def test_known_issue_standardize_with_a_far_subject_outside_every_risk_set():
    """Known issue (CHANGELOG): the default standardization scales by the
    spread over all subjects. A subject censored at time 0, before every
    risk set, with x = 1e200 collapses the others; at lambda = 0 the fit warns and
    reports converged_ False. standardize=False gives the closed form."""
    t = np.r_[0.0, np.full(8, 2.0)]
    e = np.array([0, 1, 0, 0, 2, 1, 1, 1, 0])
    x = np.r_[1e200, np.repeat([-1.0, 1.0], 4)][:, None]
    closed = np.log(3) / 2
    plain = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[0.0], standardize=False, tol=1e-10
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        plain.fit(x, t, e)
    assert plain.coef_[0] == pytest.approx(closed, rel=1e-6)
    with pytest.warns(ConvergenceWarning), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0], tol=1e-10).fit(x, t, e)
    assert not m.converged_


SOL_X = np.array([7.0, 3.0, 0.0, 1.0, 0.0, 2.0])[:, None]
SOL_T = np.arange(1.0, 7.0)
SOL_E = np.array([1, 1, 1, 1, 2, 0])
SOL_MAKERS = [
    FineGrayRegression,
    lambda: FineGrayRegression(robust_se=True),
    CauseSpecificCox,
    lambda: PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0]),
]


@pytest.mark.parametrize("make", SOL_MAKERS)
def test_a_coefficient_beyond_float64_in_the_unit_of_x_has_no_estimate(make):
    """A constructed case (coefficient 0.642) scaled by 2**-1025: no estimate, a
    warning, NaN standard errors, predict and score, and a CIF of 0 before the
    first target event (time 1), NaN from it on, without raising."""
    x = np.ldexp(SOL_X, -1025)
    with pytest.warns(ConvergenceWarning, match="beyond float64's range"):
        m = make().fit(x, SOL_T, SOL_E)
    assert not m.converged_
    assert not np.all(np.isfinite(m.coef_))
    assert np.all(np.isnan(m.se_))
    if hasattr(m, "var_"):
        assert np.all(np.isnan(m.var_))
    assert np.all(np.isnan(m.predict(x)))
    assert np.isnan(m.score(x, SOL_T, SOL_E))
    with pytest.raises(ValueError, match="one value per subject"):
        m.score(x[:5], SOL_T, SOL_E)  # 5 rows for 6 subjects still raises
    if hasattr(m, "predict_cumulative_incidence"):
        cif = m.predict_cumulative_incidence(x[:1], [4.0, 0.0, 1.0])
        assert np.array_equal(cif, [[np.nan, 0.0, np.nan]], equal_nan=True)


@pytest.mark.parametrize("make", SOL_MAKERS)
def test_a_coefficient_just_inside_float64_in_the_unit_of_x_converges(make):
    """The same data scaled by 2**-1024: the coefficient (about 1.15e308) and
    its standard error are finite, so the fit converges without a warning and
    ranks the rows as in the original unit (C = 0.75)."""
    x = np.ldexp(SOL_X, -1024)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        m = make().fit(x, SOL_T, SOL_E)
    assert m.converged_
    assert np.all(np.isfinite(m.coef_)) and np.all(np.isfinite(m.se_))
    assert m.score(x, SOL_T, SOL_E) == 0.75


@pytest.mark.parametrize(("penalty", "lam"), [("mcp", 0.04), ("scad", 0.04), ("ridge", 0.0)])
def test_separated_fit_beyond_float64_predicts_nan_after_the_first_event(penalty, lam):
    """Separated data scaled by 2**-1024: the coefficient is beyond float64 but
    the baseline is finite, so the CIF must still be NaN after the first target
    event, not a certain 0 from an infinite linear predictor."""
    x, t, e = separation_data()
    X = np.ldexp((x + 2)[:, None], -1024)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = PenalizedFineGrayRegression(penalty=penalty, lambdas=[lam], max_iter=30).fit(X, t, e)
    assert not np.all(np.isfinite(m.coef_))
    assert np.all(np.isnan(m.predict_cumulative_incidence(X[:5], np.unique(t[e == 1])[:4])))


def test_only_the_lambda_beyond_float64_loses_its_standard_errors_and_bic():
    """Ridge lambdas [1, 0.3, 0] on that case scaled by 2**-1025: only
    lambda 0 is beyond float64. Its standard error and BIC are NaN and it is not
    selected. The other two keep their estimates, standard errors and BIC."""
    x = np.ldexp(SOL_X, -1025)
    with pytest.warns(ConvergenceWarning, match="beyond float64's range"):
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[1.0, 0.3, 0.0]).fit(
            x, SOL_T, SOL_E
        )
    assert m.converged_path_.tolist() == [True, True, False]
    assert m.lambda_index_ == 1 and m.converged_
    assert np.all(np.isfinite(m.coef_path_[:, :2])) and np.all(np.isfinite(m.se_path_[:, :2]))
    assert np.all(np.isfinite(m.bic_path_[:2]))
    assert np.isnan(m.se_path_[0, 2]) and np.isnan(m.bic_path_[2])
    assert np.isfinite(m.deviance_path_[2])
    assert np.all(np.isfinite(m.predict_cumulative_incidence(x)))


def test_a_lambda_without_an_estimate_gets_no_standard_error_computed():
    """Ridge [2.3, 0] on a nine-subject column scaled by 2**-1027, with NumPy
    set to raise on overflow: lambda 0 is beyond float64 and is skipped before
    its standard error is formed, so the fit returns lambda 2.3 exactly as a
    path of 2.3 alone does, with no NumPy warning."""
    x = np.ldexp(np.array([5.0, 5.0, 6.0, 0.0, 2.0, 2.0, 3.0, 1.0, 0.0])[:, None], -1027)
    t = np.arange(2.0, 11.0)
    e = np.array([1, 1, 2, 0, 1, 2, 1, 0, 0])
    with np.errstate(over="raise", invalid="raise", divide="raise"), warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        alone = PenalizedFineGrayRegression(penalty="ridge", lambdas=[2.3], tol=1e-10).fit(x, t, e)
        with pytest.warns(ConvergenceWarning, match="beyond float64's range"):
            both = PenalizedFineGrayRegression(penalty="ridge", lambdas=[2.3, 0.0], tol=1e-10).fit(
                x, t, e
            )
    assert both.converged_path_.tolist() == [True, False] and both.lambda_ == 2.3
    assert both.coef_ == alone.coef_ and both.se_ == alone.se_
    assert np.isfinite(both.se_).all() and np.isnan(both.se_path_[0, 1])


@pytest.mark.parametrize(("penalty", "lam"), [("mcp", 0.04), ("ridge", 0.0)])
def test_separated_fit_beyond_float64_builds_no_baseline(penalty, lam):
    """Separated data scaled by 2**-1024 with NumPy set to raise: the reported
    coefficient is infinite, so the fit takes the undefined baseline instead of
    forming one from an infinite linear predictor."""
    x, t, e = separation_data()
    X = np.ldexp((x + 2)[:, None], -1024)
    with (
        np.errstate(over="raise", invalid="raise", divide="raise"),
        pytest.warns(ConvergenceWarning),
    ):
        m = PenalizedFineGrayRegression(penalty=penalty, lambdas=[lam], max_iter=30).fit(X, t, e)
    cif = m.predict_cumulative_incidence(X[:2], [0.5, 1.0])
    assert np.array_equal(cif, [[0.0, np.nan], [0.0, np.nan]], equal_nan=True)


def test_an_unconverged_lambda_with_a_finite_estimate_keeps_its_standard_error():
    """One iteration on ordinary data stops short of convergence, but the
    estimate is finite, so its standard error is still reported."""
    x, t, e = TIME[:, None] * 0 + np.arange(10.0)[:, None], TIME + 1.0, EVENT
    with pytest.warns(ConvergenceWarning):
        m = PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.0], max_iter=1).fit(x, t, e)
    assert not m.converged_
    assert np.isfinite(m.coef_).all() and np.isfinite(m.se_).all()


@pytest.mark.parametrize("power", [42, 46])
@pytest.mark.parametrize("model", [FineGrayRegression, CauseSpecificCox])
def test_small_newton_decrement_during_loss_of_curvature(model, power):
    # At the solution the first event contributes -log(6), the second
    # risk set has two ones among three cases and equal numbers at 0 and 1.
    x = np.array([2.0**power] * 6 + [0, 1, 0, 1])[:, None]
    opts = {"robust_se": True} if model is FineGrayRegression else {}
    m = model(gtol=1e-6, max_iter=100, **opts).fit(
        x, [1] * 6 + [2] * 4, [1, 0, 0, 0, 0, 0, 1, 1, 2, 1]
    )
    assert m.converged_
    np.testing.assert_allclose(m.coef_, np.log(2.0), atol=2e-6)
    np.testing.assert_allclose(m.se_, np.sqrt(0.5 if opts else 1.5), rtol=2e-6)


@pytest.mark.parametrize("penalty", ["mcp", "scad"])
def test_baseline_preserves_contrasts_far_from_the_median(penalty):
    h = 2.0**55
    x = np.array([h] * 5 + [127 * h / 128, 0, 1, 0, 1])[:, None]
    m = PenalizedFineGrayRegression(penalty=penalty, lambdas=[0.01], n_jobs=1).fit(
        x, [1] * 6 + [2] * 4, [1, 0, 0, 0, 0, 0, 1, 1, 2, 1]
    )
    assert m.converged_
    np.testing.assert_allclose(m.coef_, np.log(2.0), atol=1e-6)
    # The last jump is 3 / (2 + 2 exp(beta)). The first is negligible here.
    pred = m.predict_cumulative_incidence([[0], [1]], times=[2])
    np.testing.assert_allclose(pred[:, 0], -np.expm1([-0.5, -1.0]), rtol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 2.0**-53, -1.0])
def test_censoring_correction_preserves_other_subjects_contrasts(scale):
    # At time 4 the competing event has weight 2/3. Writing p = 1/(2+sqrt(1.5)),
    # information is 2p and the adjusted scores are p*(0,-1,2/9,-1/9,8/9)
    # in original units. The first event contributes negligibly.
    x = scale * np.array([2000.0, 2, -(2**53), 1, 0])[:, None]
    fit = FineGrayRegression(robust_se=True, max_iter=100, gtol=1e-9).fit(
        x, [1, 2, 3, 4, 5], [1, 2, 0, 1, 0]
    )
    assert fit.converged_
    assert fit.coef_[0] * scale == pytest.approx(np.log(1.5) / 2)
    assert fit.se_[0] * abs(scale) == pytest.approx(np.sqrt(25 / 54))
    assert fit.var_[0, 0] * scale**2 == pytest.approx(25 / 54)
    assert fit.contrast_var([scale]) == pytest.approx(25 / 54)
