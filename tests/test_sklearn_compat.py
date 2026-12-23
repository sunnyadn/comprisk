"""sklearn drop-in compatibility surface tests.

Verifies CompetingRiskForest is a true sklearn-compatible estimator:

* ``Surv.from_arrays(event, time)`` builds the structured y the same way
  scikit-survival does, so users can swap libraries without rewiring data.
* ``fit(X, y)`` and ``score(X, y)`` accept the structured y form, equivalent
  to the legacy three-argument ``fit(X, time, event)`` / ``score(X, time, event)``.
* ``predict(X)`` is a sklearn alias for ``predict_risk(X, cause=1)``.
* ``cross_val_score`` and ``clone`` work without a wrapper.
* every public estimator is a ``BaseEstimator`` (get_params / set_params / clone).
* ``feature_names_in_`` follows SLEP007.
* ``check_estimator`` fails only for reasons inherent to survival estimators.
"""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from comprisk import (
    CauseSpecificCox,
    CompetingRiskForest,
    FineGrayRegression,
    PenalizedFineGrayRegression,
    Surv,
)


def _toy_cr(n: int = 200, p: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    time = rng.exponential(1.0, n) + 0.1
    event = rng.choice([0, 1, 2], size=n, p=[0.4, 0.3, 0.3]).astype(np.int8)
    return X, time, event


# ---------------------------------------------------------------------------
# Surv.from_arrays
# ---------------------------------------------------------------------------


def test_surv_from_arrays_returns_structured():
    _, time, event = _toy_cr()
    y = Surv.from_arrays(event=event, time=time)
    assert y.dtype.names == ("event", "time")
    assert y.shape == (len(time),)
    np.testing.assert_array_equal(y["time"], time)
    np.testing.assert_array_equal(y["event"], event)


def test_surv_from_arrays_accepts_lists():
    y = Surv.from_arrays(event=[0, 1, 2, 0], time=[1.0, 2.0, 3.0, 0.5])
    np.testing.assert_array_equal(y["event"], [0, 1, 2, 0])
    np.testing.assert_array_equal(y["time"], [1.0, 2.0, 3.0, 0.5])


def test_surv_from_arrays_reads_mixed_integer_types_exactly():
    # NumPy gives [np.uint64(1), 2] a float dtype; each code is read as an int.
    y = Surv.from_arrays(event=[np.uint64(1), 2, np.int8(0)], time=[1.0, 2.0, 3.0])
    assert y["event"].tolist() == [1, 2, 0]
    big = 2**53 + 1
    y = Surv.from_arrays(event=[np.uint64(big), 0], time=[1.0, 2.0])
    assert y["event"].tolist() == [big, 0]
    with pytest.raises(ValueError, match="64-bit"):
        Surv.from_arrays(event=[np.uint64(2**63), 0], time=[1.0, 2.0])
    with pytest.raises(TypeError, match="integer-typed"):
        Surv.from_arrays(event=[1, 2.0], time=[1.0, 2.0])


def test_surv_from_arrays_length_mismatch():
    with pytest.raises(ValueError, match="same length"):
        Surv.from_arrays(event=[0, 1], time=[1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# fit / score with structured y
# ---------------------------------------------------------------------------


def test_fit_with_structured_y_equivalent_to_three_arg():
    X, time, event = _toy_cr()
    y = Surv.from_arrays(event=event, time=time)
    f1 = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    f2 = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, y)
    np.testing.assert_array_equal(f1.predict_cif(X[:3]), f2.predict_cif(X[:3]))


def test_fit_accepts_reverse_field_order():
    """Match sksurv's (event, time) order AND any user-built (time, event)."""
    X, time, event = _toy_cr()
    # Build structured y with time-first field order (codebase internal convention).
    y_time_first = np.zeros(len(time), dtype=[("time", np.float64), ("event", np.int8)])
    y_time_first["time"] = time
    y_time_first["event"] = event
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, y_time_first)
    f_ref = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    np.testing.assert_array_equal(f.predict_cif(X[:3]), f_ref.predict_cif(X[:3]))


def test_fit_rejects_non_structured_y_when_event_omitted():
    X, time, _ = _toy_cr()
    f = CompetingRiskForest(n_estimators=3)
    with pytest.raises(TypeError, match="structured array"):
        f.fit(X, time)  # bare time array, no event -> ambiguous


def test_score_with_structured_y_equivalent():
    X, time, event = _toy_cr()
    y = Surv.from_arrays(event=event, time=time)
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    assert f.score(X, time, event, cause=1) == f.score(X, y, cause=1)


# ---------------------------------------------------------------------------
# predict() alias
# ---------------------------------------------------------------------------


def test_predict_alias_matches_predict_risk_cause1():
    X, time, event = _toy_cr()
    f = CompetingRiskForest(n_estimators=5, random_state=0).fit(X, time, event)
    np.testing.assert_array_equal(f.predict(X[:5]), f.predict_risk(X[:5], cause=1))


# ---------------------------------------------------------------------------
# clone + cross_val_score
# ---------------------------------------------------------------------------


def test_clone_preserves_constructor_params():
    f = CompetingRiskForest(n_estimators=42, max_depth=5, random_state=7)
    g = clone(f)
    assert g.n_estimators == 42
    assert g.max_depth == 5
    assert g.random_state == 7
    with pytest.raises(NotFittedError):
        g.predict_cif(np.zeros((3, 5)))


def test_cross_val_score_with_kfold():
    X, time, event = _toy_cr(n=120, p=4)
    y = Surv.from_arrays(event=event, time=time)
    f = CompetingRiskForest(n_estimators=8, random_state=0, n_jobs=1)
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(f, X, y, cv=cv, n_jobs=1)
    assert scores.shape == (3,)
    assert all(0.0 <= s <= 1.0 for s in scores)


# ---------------------------------------------------------------------------
# __init__ stores without validating (sklearn dev guide: validation belongs
# in fit, so set_params / clone / GridSearchCV never trip on a bad value)
# ---------------------------------------------------------------------------


def test_init_does_not_validate_device():
    # The matching "fit rejects it" half is in tests/test_forest_device_dispatch.py.
    f = CompetingRiskForest(device="nonsense")
    assert f.device == "nonsense"
    assert clone(f).device == "nonsense"
    f.set_params(device=-1)
    assert f.device == -1


# ---------------------------------------------------------------------------
# Every public estimator is a BaseEstimator: get_params / set_params / clone,
# so all four can go into Pipeline and GridSearchCV
# ---------------------------------------------------------------------------

ALL_ESTIMATORS = [
    CompetingRiskForest,
    PenalizedFineGrayRegression,
    FineGrayRegression,
    CauseSpecificCox,
]

# Keeps test fits fast and deterministic. Only the forest needs anything; the
# regressors have no such knobs. One table so nothing drifts.
_FIT_KWARGS = {CompetingRiskForest: {"n_estimators": 4, "random_state": 0}}


def _make(cls, **overrides):
    return cls(**{**_FIT_KWARGS.get(cls, {}), **overrides})


@pytest.mark.parametrize("cls", ALL_ESTIMATORS, ids=lambda c: c.__name__)
def test_estimator_is_base_estimator(cls):
    assert issubclass(cls, BaseEstimator)
    est = cls()
    params = est.get_params()
    # get_params must report exactly the __init__ signature
    expected = {p for p in inspect.signature(cls.__init__).parameters if p != "self"}
    assert set(params) == expected
    assert isinstance(clone(est), cls)


@pytest.mark.parametrize("cls", ALL_ESTIMATORS, ids=lambda c: c.__name__)
def test_set_params_changes_the_value(cls):
    # Every estimator takes `cause`; set it to something other than the default
    # so a no-op set_params would fail rather than pass vacuously.
    est = cls()
    assert est.get_params()["cause"] is (None if cls is CompetingRiskForest else 1)
    assert est.set_params(cause=2) is est
    assert est.get_params()["cause"] == 2
    assert est.cause == 2


@pytest.mark.parametrize("cls", [FineGrayRegression, CauseSpecificCox], ids=lambda c: c.__name__)
def test_regressor_in_pipeline_and_grid_search(cls):
    X, time, event = _toy_cr(n=150, p=3)
    y = Surv.from_arrays(event=event, time=time)
    pipe = Pipeline([("sc", StandardScaler()), ("m", cls())]).fit(X, y)
    assert hasattr(pipe[-1], "coef_")
    # GridSearchCV needs clone + set_params; `cause` exists on both estimators.
    gs = GridSearchCV(cls(), {"cause": [1, 2]}, cv=KFold(2), scoring=_coef_norm).fit(X, y)
    assert gs.best_params_["cause"] in (1, 2)


def _coef_norm(estimator, X, y):
    """Scorer standing in for a real metric — these estimators expose no score()."""
    return float(np.linalg.norm(estimator.coef_))


# ---------------------------------------------------------------------------
# feature_names_in_ (SLEP007)
# ---------------------------------------------------------------------------


def _toy_df(n=150, p=4, seed=0):
    X, time, event = _toy_cr(n=n, p=p, seed=seed)
    df = pd.DataFrame(X, columns=[f"feat{i}" for i in range(p)])
    return df, Surv.from_arrays(event=event, time=time)


@pytest.mark.parametrize("cls", ALL_ESTIMATORS, ids=lambda c: c.__name__)
def test_feature_names_recorded_from_dataframe(cls):
    df, y = _toy_df()
    assert list(_make(cls).fit(df, y).feature_names_in_) == list(df.columns)


@pytest.mark.parametrize("cls", ALL_ESTIMATORS, ids=lambda c: c.__name__)
def test_feature_names_absent_for_ndarray(cls):
    df, y = _toy_df()
    assert not hasattr(_make(cls).fit(df.to_numpy(), y), "feature_names_in_")


@pytest.mark.parametrize("cls", ALL_ESTIMATORS, ids=lambda c: c.__name__)
def test_predict_warns_on_feature_name_mismatch(cls):
    # Recording feature_names_in_ without reading it back would be worse than
    # not recording it: the attribute is visible, so users infer it is checked.
    df, y = _toy_df()
    est = _make(cls).fit(df, y)
    renamed = df.rename(columns={"feat0": "renamed"})
    predict = est.predict_cif if cls is CompetingRiskForest else est.predict
    with pytest.warns(UserWarning, match="feature names"):
        predict(renamed)
    with warnings.catch_warnings():  # matching names stay silent
        warnings.simplefilter("error")
        predict(df)


def test_shap_warns_on_feature_name_mismatch():
    # SHAP is per-feature attribution, so a silent misalignment is the most
    # damaging; it must warn like the predict path.
    df, y = _toy_df()
    f = _make(CompetingRiskForest).fit(df, y)
    with pytest.warns(UserWarning, match="feature names"):
        f.shap_values(df.rename(columns={"feat0": "renamed"}), times=f.unique_times_[[-1]])


def test_refit_on_ndarray_clears_feature_names():
    df, y = _toy_df()
    f = _make(CompetingRiskForest).fit(df, y)
    assert hasattr(f, "feature_names_in_")
    f.fit(df.to_numpy(), y)
    assert not hasattr(f, "feature_names_in_")


def test_feature_names_through_pipeline_match_sklearn_semantics():
    # A transformer emitting ndarray (sklearn's default) legitimately drops the
    # names, so the final estimator sees none -- sklearn's own estimators behave
    # identically. They propagate only under set_output(transform="pandas").
    df, y = _toy_df()
    plain = Pipeline([("sc", StandardScaler()), ("f", _make(CompetingRiskForest))]).fit(df, y)
    assert not hasattr(plain[-1], "feature_names_in_")

    named = Pipeline(
        [
            ("sc", StandardScaler().set_output(transform="pandas")),
            ("f", _make(CompetingRiskForest)),
        ]
    ).fit(df, y)
    assert list(named[-1].feature_names_in_) == list(df.columns)


def test_non_string_columns_do_not_set_names():
    df, y = _toy_df()
    df.columns = range(df.shape[1])  # integer labels — ambiguous, so no names
    assert not hasattr(_make(CompetingRiskForest).fit(df, y), "feature_names_in_")


def test_importance_uses_dataframe_column_names():
    df, y = _toy_df(n=120, p=3)
    f = _make(CompetingRiskForest, samptype="swr").fit(df, y)
    assert set(f.compute_importance()["feature"]) == set(df.columns)


# ---------------------------------------------------------------------------
# check_estimator: the remaining failures must all be inherent to survival
# estimators, never a contract violation we could fix
# ---------------------------------------------------------------------------

# Checks that cannot pass for a competing-risks estimator. Measured against
# scikit-survival's RandomSurvivalForest on 2026-08-06 (sklearn 1.8.0): it fails
# this same family, so these are ecosystem-wide, not comprisk defects.
_TOLERATED_CHECKS = frozenset(
    {
        # -- structured y --------------------------------------------------
        # check_estimator feeds a plain numeric y; competing-risks data needs
        # both time and event. Guessing which column is which would be worse
        # than failing loudly, so fit raises and every check touching fit dies
        # with it.
        "check_complex_data",
        "check_dict_unchanged",
        "check_dont_overwrite_parameters",
        "check_dtype_object",
        "check_estimators_dtypes",
        "check_estimators_fit_returns_self",
        "check_estimators_overwrite_params",
        "check_estimators_pickle",
        "check_f_contiguous_array_estimator",
        "check_fit1d",
        "check_fit2d_1feature",
        "check_fit2d_1sample",
        "check_fit2d_predict1d",
        "check_fit_check_is_fitted",
        "check_fit_idempotent",
        "check_fit_score_takes_y",
        "check_methods_sample_order_invariance",
        "check_methods_subset_invariance",
        "check_n_features_in",
        "check_n_features_in_after_fitting",
        "check_pipeline_consistency",
        "check_readonly_memmap_input",
        # Same root cause: y is unpacked before X is validated, so these two
        # report missing X validation that in fact exists. Confirmed by direct
        # probe -- fit on a NaN-bearing X with a well-formed y raises
        # "X contains non-finite values", and empty X raises "X must have at
        # least one row".
        "check_estimators_empty_data_messages",
        "check_estimators_nan_inf",
        # -- sparse X not supported (sksurv fails these too) ----------------
        "check_estimator_sparse_array",
        "check_estimator_sparse_matrix",
        "check_estimator_sparse_tag",
        # -- negative X values ---------------------------------------------
        # sksurv fails this one as well; no user-facing benefit to chasing it.
        "check_positive_only_tag_during_fit",
        # -- array API (torch / cupy / array_api_strict namespaces) ---------
        # Added to the default suite in sklearn 1.9. The split kernels are
        # numba over numpy buffers, so a foreign array namespace cannot reach
        # them; supporting this would mean a second kernel implementation.
        "check_array_api_input",
    }
)

# A collapse detector, not a progress tracker: a subset assertion alone would
# call total breakage a success, since "no unexpected failures" is vacuously
# true when every check errors out. So this must be the MINIMUM across every
# supported scikit-learn, not the count on the newest one -- measured
# 2026-08-06 as 13 passing on 1.8.0 and 11 on 1.9.0 (1.9 adds array-API checks
# and re-groups others). Only raise it if the floor rises on the oldest
# supported version.
_MIN_PASSING_CHECKS = 10


@pytest.mark.parametrize(
    "cls", [CompetingRiskForest, PenalizedFineGrayRegression], ids=lambda c: c.__name__
)
def test_check_estimator_failures_are_all_expected(cls):
    from sklearn.utils.estimator_checks import check_estimator

    results = check_estimator(_make(cls), on_fail=None)
    failed = {r["check_name"] for r in results if r["status"] != "passed"}
    # Subset, not equality: a new sklearn release may add checks we already
    # pass, and pinning the exact set would break on every upgrade.
    unexpected = failed - _TOLERATED_CHECKS
    assert not unexpected, f"{cls.__name__} fails checks it should pass: {sorted(unexpected)}"
    assert len(results) - len(failed) >= _MIN_PASSING_CHECKS


@pytest.mark.parametrize(
    "est",
    [
        CompetingRiskForest(n_estimators=3, random_state=0),
        FineGrayRegression(),
        CauseSpecificCox(),
        PenalizedFineGrayRegression(n_lambda=5),
    ],
    ids=lambda e: type(e).__name__,
)
def test_fit_accepts_every_call_form(est):
    """Every estimator takes (X, time, event), time=/event= keywords, and a
    structured y positionally or as y=, with the same result."""
    X, time, event = _toy_cr(n=150, p=3)
    y = Surv.from_arrays(event=event, time=time)
    expected = clone(est).fit(X, time, event).predict(X)
    for fitted in (
        clone(est).fit(X, time=time, event=event),
        clone(est).fit(X, y),
        clone(est).fit(X, y=y),
    ):
        np.testing.assert_array_equal(fitted.predict(X), expected)
    with pytest.raises(ValueError, match="not both"):
        clone(est).fit(X, y, event)
    with pytest.raises(TypeError, match=r"\(X, time, event\)"):
        clone(est).fit(X, time)
    with pytest.raises(ValueError, match="integer-valued"):
        clone(est).fit(X, event, time)  # swapped


@pytest.mark.parametrize(
    "est",
    [
        FineGrayRegression(max_iter=1),
        CauseSpecificCox(max_iter=1),
        PenalizedFineGrayRegression(max_iter=1, lambdas=[0.001]),
    ],
    ids=lambda e: type(e).__name__,
)
def test_fit_warns_when_not_converged(est):
    X, time, event = _toy_cr()
    with pytest.warns(ConvergenceWarning, match="did not converge"):
        clone(est).fit(X, time, event)


def test_penalized_cv_warns_once_not_per_fold():
    X, time, event = _toy_cr()
    est = PenalizedFineGrayRegression(max_iter=1, lambdas=[0.001, 0.0005], cv=3, cv_random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est.fit(X, time, event)
    # one warning about the folds (not one per fold), one about the full-data path
    conv = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    assert sum("training fit of a valid fold" in m for m in conv) == 1
    assert sum("converged at no lambda" in m for m in conv) == 1
    assert len(conv) == 2


@pytest.mark.parametrize(
    "est",
    [
        CompetingRiskForest(n_estimators=5, random_state=0),
        FineGrayRegression(),
        CauseSpecificCox(),
        PenalizedFineGrayRegression(n_lambda=5),
    ],
    ids=lambda e: type(e).__name__,
)
def test_cross_val_score_without_scoring(est):
    """Every estimator has score(), so cross_val_score needs no scoring= argument."""
    X, time, event = _toy_cr()
    y = Surv.from_arrays(event=event, time=time)
    scores = cross_val_score(est, X, y, cv=KFold(3, shuffle=True, random_state=0))
    assert scores.shape == (3,) and np.all((scores >= 0) & (scores <= 1))


def test_every_score_path_uses_the_same_cindex():
    """score() on the forest and on a regression model, and oob_score(), are
    concordance_index_cr of the model's risk score: one estimator, one number."""
    from comprisk.metrics import concordance_index_cr

    X, time, event = _toy_cr()
    forest = CompetingRiskForest(n_estimators=10, samptype="swr", random_state=0).fit(
        X, time, event
    )
    assert forest.score(X, time, event) == concordance_index_cr(
        event, time, forest.predict_risk(X, cause=1), cause=1
    )
    risk = forest.predict_oob_risk(cause=1)
    ok = ~np.isnan(risk)
    assert forest.oob_score() == concordance_index_cr(event[ok], time[ok], risk[ok], cause=1)
    fg = FineGrayRegression().fit(X, time, event)
    assert fg.score(X, time, event) == concordance_index_cr(event, time, fg.predict(X), cause=1)


def test_regression_score_respects_cencode():
    X, time, event = _toy_cr()
    recoded = np.where(event == 0, 9, event)
    a = FineGrayRegression().fit(X, time, event).score(X, time, event)
    b = FineGrayRegression(cencode=9).fit(X, time, recoded).score(X, time, recoded)
    assert a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize(
    "make",
    [
        FineGrayRegression,
        CauseSpecificCox,
        lambda: PenalizedFineGrayRegression(penalty="ridge", lambdas=[0.075], standardize=False),
    ],
)
def test_score_does_not_depend_on_a_covariate_shift(make):
    """score ranked X @ coef_ on the scale of X. After an exact shift of
    (2**49, -2**50) two rows with distinct risks rounded to a tie, so the
    C-index of a concordant pair fell from 1.0 to 0.5. Columns of X far from
    zero now have their median subtracted before ranking."""
    X, time, event = _toy_cr(n=150, p=2, seed=5)
    X = np.round(X * 4) / 4
    shift = np.array([2.0**49, -(2.0**50)])
    a, b = make().fit(X, time, event), make().fit(X + shift, time, event)
    grid = np.array([(i / 4, j / 4) for i in range(-12, 13) for j in range(-12, 13)])
    order = np.argsort(a.predict(grid))
    lp = a.predict(grid[order])
    shifted = b.predict(grid[order] + shift)
    j = np.flatnonzero((np.diff(lp) > 0) & (np.diff(shifted) <= 0))[0]
    pair = grid[order[j : j + 2]][::-1]  # higher risk first: it has the event
    assert np.array_equal((pair + shift) - shift, pair)
    assert a.score(pair, [2.0, 5.0], [1, 0]) == 1.0
    assert b.score(pair + shift, [2.0, 5.0], [1, 0]) == 1.0
    # A third row censored at time 0 forms no comparable pair, so it must not
    # change the score, whether its covariates are missing or far away.
    for extra in ([np.nan, np.nan], [2.0**47, 2.0**47]):
        rows = np.vstack([pair, extra]) + shift
        assert b.score(rows, [2.0, 5.0, 0.0], [1, 0, 0]) == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert b.score(pair[:0], [], []) == 0.5


@pytest.mark.parametrize("cls", [FineGrayRegression, CauseSpecificCox])
def test_failed_refit_leaves_earlier_fit(cls):
    """A refit that raised replaced feature_names_in_ first, and one whose
    ConvergenceWarning was turned into an error left new coefficients behind."""
    import pickle

    X, time, event = _toy_cr(n=80, p=2, seed=3)
    m = cls().fit(pd.DataFrame(X, columns=["a", "b"]), time, event)

    def state():
        return {k: pickle.dumps(v) for k, v in vars(m).items() if k.endswith("_") or k == "_state"}

    before = state()
    with pytest.raises(ValueError):
        m.fit(pd.DataFrame(X, columns=["c", "d"]), time, np.zeros_like(event))
    assert state() == before
    m.set_params(max_iter=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.raises(ConvergenceWarning):
            m.fit(pd.DataFrame(X * 3, columns=["c", "d"]), time, event)
    assert state() == before


def test_score_keeps_equal_risks_tied():
    """Two rows with exactly equal risks (coefficients equal, covariates
    swapped) form the only comparable pair, so C is 0.5. Subtracting the column
    medians rounded them apart once a third, unpaired row moved the medians,
    and C became 1.0. Near-equal risks are now ordered by the exact dot product."""
    rng = np.random.default_rng(1)
    v = rng.integers(-2, 3, (35, 2))
    x = np.stack([v, v[:, ::-1]], axis=1).reshape(-1, 2).astype(float)
    t = np.repeat(rng.integers(1, 9, len(v)), 2).astype(float)
    e = np.repeat(rng.choice([0, 1, 2], len(v)), 2)
    m = FineGrayRegression().fit(x, t, e)
    assert m.coef_[0] == m.coef_[1] != 0
    q = np.array([[0.0, 1.0], [1.0, 0.0], [0.1, 0.2]])
    assert m.score(q[:2], [1.0, 4.0], [1, 0]) == 0.5
    assert m.score(q, [1.0, 4.0, 0.0], [1, 0, 0]) == 0.5


def test_score_orders_rows_floating_point_cannot_separate():
    """Rows with different rounding-error bounds: a wide interval can cover
    several rows while two neighbouring narrow ones do not overlap. Splitting
    groups between neighbours ordered a row whose first and third terms cancel
    exactly below one with a quarter of its risk (C 0, exact 1). Ranks must
    equal the ranks of the exact dot products, also for finite rows whose
    floating-point sums overflow."""
    from fractions import Fraction

    from comprisk._sklearn_compat import _exact_linear_ranks

    def exact_ranks(q, beta):
        vals = [
            sum(Fraction(float(a)) * Fraction(float(v)) for a, v in zip(r, beta, strict=True))
            for r in q
        ]
        order = {v: i for i, v in enumerate(sorted(set(vals)))}
        return np.asarray([order[v] for v in vals], dtype=float)

    rng = np.random.default_rng(613)
    x = rng.normal(size=(90, 3))
    t = rng.integers(1, 18, 90).astype(float)
    e = np.resize([1, 2, 1, 0, 2], 90)
    m = FineGrayRegression().fit(x, t, e)
    b = m.coef_
    for scale in (1.0, 2.0**48):
        for k in range(-70, -42):
            h = np.copysign(2.0**k * scale, b[1])
            q = np.array(
                [[scale * b[2], h, -scale * b[0]], [0.0, h / 4, 0.0], [0.0, h / 2, 0.0]]
                + [[0.0, 0.0, 0.0]] * 4
            )
            np.testing.assert_array_equal(m._concordance_risk(q), exact_ranks(q, b))
    q = np.array([[1.7e308], [1.6e308]])
    np.testing.assert_array_equal(_exact_linear_ranks(q, np.array([0.5])), [1.0, 0.0])


def test_score_keeps_infinite_and_missing_rows_as_predict_does():
    """Rows with an infinite covariate keep their infinite risk (ordered above
    or below every finite row, as before); rows with a missing one stay NaN."""
    from comprisk.metrics import concordance_index_cr

    X, time, event = _toy_cr(n=150, p=2, seed=5)
    m = FineGrayRegression().fit(X, time, event)
    q = np.array([[np.inf, 0.0], [0.0, 0.0], [-np.inf, 0.0], [np.nan, 1.0], [0.5, 0.5]])
    t, e = np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([1, 1, 1, 1, 0])
    ranks = m._concordance_risk(q)
    assert np.isnan(ranks[3]) and np.isinf(ranks[0]) and np.isinf(ranks[2])
    assert m.score(q, t, e) == concordance_index_cr(e, t, m.predict(q))


def test_score_and_predict_agree_on_a_zero_coefficient_column():
    """A missing or infinite value in a column whose coefficient is 0 makes
    ``predict`` NaN (0 * inf and 0 * NaN are NaN); ``score`` leaves that row
    out with a warning instead of ranking it (pre-release check)."""
    from comprisk.metrics import concordance_index_cr

    X, time, event = _toy_cr(n=150, p=2, seed=5)
    m = FineGrayRegression().fit(X, time, event)
    m.coef_ = np.array([m.coef_[0], 0.0])
    q = np.array([[1.0, np.inf], [0.0, np.nan], [2.0, 0.0], [-1.0, 0.0]])
    with np.errstate(invalid="ignore"):
        pred = m.predict(q)
    assert np.isnan(pred[:2]).all() and np.isfinite(pred[2:]).all()
    risk = m._concordance_risk(q)
    assert np.isnan(risk[:2]).all() and np.isfinite(risk[2:]).all()
    t, e = [1.0, 2.0, 3.0, 4.0], [1, 1, 1, 0]
    with pytest.warns(UserWarning, match="2 of 4 rows have no defined risk"):
        s = m.score(q, t, e)
    assert s == concordance_index_cr(np.array(e[2:]), np.array(t[2:]), pred[2:])
