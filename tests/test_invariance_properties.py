"""Property tests: what the partial likelihood does not depend on must not change any output.

Two invariances of the Fine-Gray and Cox partial likelihoods, checked on every
reported quantity of the three regression estimators:

1. Subjects outside every risk set (censored before the first target event, or
   competing events whose censoring stratum has ended) do not enter it, so
   their covariate values change nothing. (Adding or removing them can change
   a penalized fit, whose loss is averaged over all subjects, so the number of
   subjects is held fixed.)
2. An exact shift of a covariate column, or of the time origin, changes
   nothing but the linear predictor's constant.
"""

from __future__ import annotations

import warnings

import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from comprisk import CauseSpecificCox, FineGrayRegression, PenalizedFineGrayRegression

SETTINGS = settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)


@st.composite
def cohorts(draw):
    n = draw(st.integers(14, 30))
    x = np.array(draw(st.lists(st.integers(-3, 3), min_size=2 * n, max_size=2 * n)), float)
    x = x.reshape(n, 2)
    time = np.array(draw(st.lists(st.integers(1, 8), min_size=n, max_size=n)), float)
    event = np.array(draw(st.lists(st.sampled_from([0, 1, 1, 2]), min_size=n, max_size=n)))
    assume((event == 1).sum() >= 3 and (event != 1).sum() >= 2)
    return x, time, event


far_values = st.sampled_from([0.0, 1e6, -(2.0**57), 2.0**57, 2.0**57 + 64.0, 1e300])


def _outputs(x, time, event, q, cengroup=None):
    """Every reported quantity, or None when a base fit is not a clean finite fit."""
    try:
        return _fit_outputs(x, time, event, q, cengroup)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        return exc


def _fit_outputs(x, time, event, q, cengroup):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fg = FineGrayRegression(robust_se=True, gtol=1e-10, max_iter=200).fit(
            x, time, event, cengroup=cengroup
        )
        fgm = FineGrayRegression(gtol=1e-10, max_iter=200).fit(x, time, event, cengroup=cengroup)
        cs = CauseSpecificCox(gtol=1e-10, max_iter=200).fit(x, time, event)
        pf = PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.05], standardize=False, tol=1e-11, max_iter=2000
        ).fit(x, time, event, cengroup=cengroup)
    if not (fg.converged_ and cs.converged_ and pf.converged_):
        return None
    out = {
        "fg_coef": fg.coef_,
        "fg_robust_se": fg.se_,
        "fg_model_se": fgm.se_,
        "fg_loglik": np.array([fg.log_likelihood_]),
        "fg_cif": fg.predict_cumulative_incidence(q, [2.0, 5.0]),
        "cs_coef": cs.coef_,
        "cs_se": cs.se_,
        "pf_coef": pf.coef_,
        "pf_se": pf.se_,
        "pf_cif": pf.predict_cumulative_incidence(q, [2.0, 5.0]),
        "score": np.array([m.score(q_eval(q), T_EVAL, E_EVAL) for m in (fg, cs, pf)]),
    }
    if not all(np.all(np.isfinite(v)) for v in out.values()):
        return None
    se = np.r_[out["fg_model_se"], out["fg_robust_se"], out["cs_se"], out["pf_se"]]
    if np.any(se <= 0) or np.any(se > 50):  # separation or a flat likelihood
        return None
    return out


def _assert_same(a, b, rtol=1e-6):
    for k in a:
        np.testing.assert_allclose(b[k], a[k], rtol=rtol, atol=1e-9, err_msg=k)


Q = np.array([[0.0, 0.0], [1.0, -1.0]])
# A fixed evaluation set for score, built on the (possibly shifted) Q rows.
T_EVAL = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
E_EVAL = np.array([1, 0, 1, 2, 1, 0])


def q_eval(q):
    steps = np.array([[0, 0], [1, 0], [0, 1], [-1, 2], [2, -1], [1, 1]], float)
    return q[0] + steps


@SETTINGS
@given(cohorts(), st.integers(1, 40), far_values, far_values, st.booleans())
def test_covariates_of_subjects_outside_every_risk_set_change_nothing(
    cohort, k, far_a, far_b, competing
):
    x, time, event = cohort
    # k subjects at time 0 (before every event): censored, or competing events
    # in their own censoring stratum, which ends there (zero weight later).
    ta = np.r_[np.zeros(k), time]
    ea = np.r_[np.full(k, 2 if competing else 0), event]
    g = np.r_[np.ones(k, int), np.zeros(len(time), int)] if competing else None
    base = _outputs(np.vstack([np.full((k, 2), far_a), x]), ta, ea, Q, cengroup=g)
    assume(isinstance(base, dict))
    got = _outputs(np.vstack([np.full((k, 2), far_b), x]), ta, ea, Q, cengroup=g)
    assert isinstance(got, dict), got
    _assert_same(base, got)


@SETTINGS
@given(
    cohorts(),
    st.sampled_from([2.0**20, -(2.0**33), 2.0**45, 2.0**51]),
    st.sampled_from([0.0, 7.0, 2.0**20]),
)
def test_exact_shifts_change_nothing(cohort, xshift, tshift):
    x, time, event = cohort
    base = _outputs(x, time, event, Q)
    assume(isinstance(base, dict))
    shift = np.array([xshift, -xshift / 2])
    assert np.array_equal((x + shift) - shift, x)
    got = _outputs(x + shift, time + tshift, event, Q + shift)
    assert isinstance(got, dict), got
    # The baseline is in time, so CIFs are compared at shifted times.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fg = FineGrayRegression(robust_se=True, gtol=1e-10, max_iter=200).fit(
            x + shift, time + tshift, event
        )
        pf = PenalizedFineGrayRegression(
            penalty="ridge", lambdas=[0.05], standardize=False, tol=1e-11, max_iter=2000
        ).fit(x + shift, time + tshift, event)
    got["fg_cif"] = fg.predict_cumulative_incidence(Q + shift, [2.0 + tshift, 5.0 + tshift])
    got["pf_cif"] = pf.predict_cumulative_incidence(Q + shift, [2.0 + tshift, 5.0 + tshift])
    _assert_same(base, got)


# ---------------------------------------------------------------------------
# The penalized model with several lambdas, cross-validation and standardize
# ---------------------------------------------------------------------------

LAMBDAS = [0.2, 0.05, 0.01]
CV = dict(cv=3, cv_random_state=0)
PF_CASES = {
    "cv": dict(standardize=False, **CV),
    "std": dict(standardize=True),
    "std_cv": dict(standardize=True, **CV),
}


def _pf(case, **kw):
    return PenalizedFineGrayRegression(
        penalty="ridge", lambdas=LAMBDAS, tol=1e-11, max_iter=2000, **{**PF_CASES[case], **kw}
    )


def _pf_outputs(x, time, event, q, cengroup, case, times=(2.0, 5.0)):
    """Every reported quantity of the penalized fit, None if not a clean fit."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _pf(case).fit(x, time, event, cengroup=cengroup)
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        return exc
    if not (m.converged_ and m.converged_path_.all()):
        return None
    out = {
        "coef": m.coef_,
        "se": m.se_,
        "coef_path": m.coef_path_,
        "se_path": m.se_path_,
        "deviance_path": m.deviance_path_,
        "loglik": np.array([m.log_likelihood_]),
        "lambda": np.array([m.lambda_]),
        "cif": m.predict_cumulative_incidence(q, list(times)),
        "score": np.array([m.score(q_eval(q), T_EVAL, E_EVAL)]),
    }
    if m.cv_deviance_ is not None:
        out["cv_deviance"] = m.cv_deviance_
        out["cv_deviance_se"] = m.cv_deviance_se_
    if not all(np.all(np.isfinite(v)) for v in out.values()):
        return None
    if np.any(out["se"] <= 0) or np.any(out["se"] > 50):
        return None
    return out


def _zero_weight_rows(k, time, event, competing):
    """k subjects at time 0, before every event: censored, or competing events
    alone in a censoring stratum that ends there (zero weight later)."""
    ta = np.r_[np.zeros(k), time]
    ea = np.r_[np.full(k, 2 if competing else 0), event]
    g = np.r_[np.ones(k, int), np.zeros(len(time), int)] if competing else None
    return ta, ea, g


@SETTINGS
@given(cohorts(), st.integers(1, 40), far_values, far_values, st.booleans())
def test_penalized_cv_ignores_covariates_of_zero_weight_subjects(
    cohort, k, far_a, far_b, competing
):
    """n, outcomes, strata and folds fixed: the zero-weight subjects' covariates
    change no fit, lambda path, CV deviance or score (without standardize)."""
    x, time, event = cohort
    ta, ea, g = _zero_weight_rows(k, time, event, competing)
    base = _pf_outputs(np.vstack([np.full((k, 2), far_a), x]), ta, ea, Q, g, "cv")
    assume(isinstance(base, dict))
    got = _pf_outputs(np.vstack([np.full((k, 2), far_b), x]), ta, ea, Q, g, "cv")
    assert isinstance(got, dict), got
    _assert_same(base, got)


@SETTINGS
@given(
    cohorts(),
    st.integers(2, 20),
    st.lists(st.integers(-20, 20), min_size=80, max_size=80),
    st.lists(st.integers(-20, 20), min_size=80, max_size=80),
    st.booleans(),
)
def test_standardize_takes_only_the_penalty_scale_from_zero_weight_subjects(
    cohort, k, vals_a, vals_b, competing
):
    """The scale (part of the penalty) is over all subjects, so zero-weight
    covariates act only through it: the standardized fit equals the unscaled
    fit of X / scale with the zero-weight rows at their other values."""
    x, time, event = cohort
    ta, ea, g = _zero_weight_rows(k, time, event, competing)
    xa = np.vstack([np.reshape(vals_a[: 2 * k], (k, 2)), x]).astype(float)
    xb = np.vstack([np.reshape(vals_b[: 2 * k], (k, 2)), x]).astype(float)
    scale = xb.std(axis=0)
    assume(np.all(scale > 1e-3))
    got = _pf_outputs(xb, ta, ea, Q, g, "std")
    assume(isinstance(got, dict))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = _pf("std", standardize=False).fit(xa / scale, ta, ea, cengroup=g)
    assert ref.converged_ and ref.converged_path_.all()
    expected = {
        "coef": ref.coef_ / scale,
        "se": ref.se_ / scale,
        "coef_path": ref.coef_path_ / scale[:, None],
        "se_path": ref.se_path_ / scale[:, None],
        "deviance_path": ref.deviance_path_,
        "loglik": np.array([ref.log_likelihood_]),
        "lambda": np.array([ref.lambda_]),
        "cif": ref.predict_cumulative_incidence(Q / scale, [2.0, 5.0]),
    }
    _assert_same(expected, got)


@SETTINGS
@given(
    cohorts(),
    st.integers(2, 30),
    st.lists(st.integers(-20, 20), min_size=60, max_size=60),
    st.booleans(),
)
def test_standardized_cv_ignores_a_permutation_of_zero_weight_covariates_within_folds(
    cohort, k, vals, competing
):
    """Permuting zero-weight subjects' covariates within each fold keeps every
    scale (all data, each training part), so nothing may change."""
    x, time, event = cohort
    ta, ea, g = _zero_weight_rows(k, time, event, competing)
    if competing:  # censored and competing rows, so a permutation mixes them
        ea[:k:2] = 0
    n = len(ta)
    fold_of = np.tile(np.arange(3), n // 3 + 1)[:n]
    np.random.default_rng(CV["cv_random_state"]).shuffle(fold_of)
    xz = np.reshape(vals[: 2 * k], (k, 2)).astype(float)
    xp = xz.copy()
    for fi in range(3):
        rows = np.flatnonzero(fold_of[:k] == fi)
        xp[rows] = xz[rows[::-1]]
    assume(not np.array_equal(xp, xz))
    base = _pf_outputs(np.vstack([xz, x]), ta, ea, Q, g, "std_cv")
    assume(isinstance(base, dict))
    got = _pf_outputs(np.vstack([xp, x]), ta, ea, Q, g, "std_cv")
    assert isinstance(got, dict), got
    _assert_same(base, got)


@SETTINGS
@given(
    cohorts(),
    st.sampled_from([2.0**20, -(2.0**33), 2.0**45, 2.0**51]),
    st.sampled_from([0.0, 7.0, 2.0**20]),
    st.sampled_from(sorted(PF_CASES)),
)
def test_exact_shifts_change_nothing_in_penalized_cv_and_standardize(cohort, xshift, tshift, case):
    x, time, event = cohort
    base = _pf_outputs(x, time, event, Q, None, case)
    assume(isinstance(base, dict))
    shift = np.array([xshift, -xshift / 2])
    assert np.array_equal((x + shift) - shift, x)
    got = _pf_outputs(
        x + shift, time + tshift, event, Q + shift, None, case, times=(2.0 + tshift, 5.0 + tshift)
    )
    assert isinstance(got, dict), got
    _assert_same(base, got)
