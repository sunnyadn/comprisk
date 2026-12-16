"""Tests for input validation at fit-time."""

import warnings
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from comprisk._validation import check_inputs


def _valid_inputs():
    X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1, 0, 2, 1])
    return X, time, event


def test_accepts_valid_inputs():
    X, time, event = _valid_inputs()
    X_out, time_out, event_out, n_causes = check_inputs(X, time, event)
    assert X_out.dtype == np.float64
    assert time_out.dtype == np.float64
    assert event_out.dtype == np.int64
    assert n_causes == 2


def test_rejects_wrong_X_ndim():
    _, time, event = _valid_inputs()
    with pytest.raises(ValueError, match="X must be 2-D"):
        check_inputs(np.array([1.0, 2.0, 3.0, 4.0]), time, event)


def test_rejects_length_mismatch():
    X, time, event = _valid_inputs()
    with pytest.raises(ValueError, match="length"):
        check_inputs(X, time[:3], event)


def test_rejects_negative_times():
    X, time, event = _valid_inputs()
    time[0] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        check_inputs(X, time, event)


def test_rejects_nan_times():
    X, time, event = _valid_inputs()
    time[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        check_inputs(X, time, event)


def test_rejects_inf_times():
    X, time, event = _valid_inputs()
    time[0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        check_inputs(X, time, event)


def test_rejects_non_integer_events():
    X, time, _ = _valid_inputs()
    with pytest.raises(ValueError, match="integer"):
        check_inputs(X, time, np.array([1.5, 0.0, 2.0, 1.0]))


def test_rejects_negative_non_integer_float_event():
    # Both "integer-valued" and "non-negative" checks fail; integer check
    # must fire first.
    X, time, _ = _valid_inputs()
    with pytest.raises(ValueError, match="integer"):
        check_inputs(X, time, np.array([-1.5, 0.0, 2.0, 1.0]))


def test_rejects_negative_events():
    X, time, _ = _valid_inputs()
    with pytest.raises(ValueError, match="non-negative"):
        check_inputs(X, time, np.array([-1, 0, 2, 1]))


def test_rejects_all_censored():
    X, time, _ = _valid_inputs()
    with pytest.raises(ValueError, match="at least one event"):
        check_inputs(X, time, np.array([0, 0, 0, 0]))


def test_rejects_non_contiguous_causes():
    X, time, _ = _valid_inputs()
    # causes {1, 3} — missing 2
    with pytest.raises(ValueError, match="contiguous"):
        check_inputs(X, time, np.array([1, 0, 3, 1]))


def test_accepts_single_cause():
    X = np.zeros((3, 2))
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([1, 0, 1])
    _, _, _, n_causes = check_inputs(X, time, event)
    assert n_causes == 1


def test_rejects_empty_inputs():
    X = np.empty((0, 2))
    time = np.array([], dtype=np.float64)
    event = np.array([], dtype=np.int64)
    with pytest.raises(ValueError, match="at least one row"):
        check_inputs(X, time, event)


def test_nan_in_X_rejected():
    X, time, event = _valid_inputs()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        check_inputs(X, time, event)


def test_fit_raises_on_too_many_causes() -> None:
    """n_causes > 255 raises ValueError at fit (δ.3 uint8 cause dtype cap)."""
    from comprisk import CompetingRiskForest

    n = 200
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, 3))
    time = rng.uniform(0.1, 10.0, size=n)
    # 300 distinct positive event codes.
    event = rng.integers(1, 301, size=n)
    forest = CompetingRiskForest(n_estimators=2, random_state=0)
    with pytest.raises(ValueError, match=r"competing causes|n_causes"):
        forest.fit(X, time=time, event=event)


def test_fit_raises_on_too_many_time_bins() -> None:
    """time_grid > 65_535 raises ValueError at fit (δ.3 uint16 time-index cap)."""
    from comprisk import CompetingRiskForest

    n = 200
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, 3))
    time = rng.uniform(0.1, 10.0, size=n)
    event = rng.integers(0, 3, size=n)
    forest = CompetingRiskForest(n_estimators=2, time_grid=70_000, random_state=0)
    with pytest.raises(ValueError, match=r"time_grid|time bins"):
        forest.fit(X, time=time, event=event)


# ---------------------------------------------------------------------------
# One time/event validator for every public entry point (pyOpenSci #340, round 3)
# ---------------------------------------------------------------------------


# Every public function or method that takes follow-up times and event codes,
# called as ENTRY_POINTS[name](ctx, time, event) with ctx from the fixture below.
ENTRY_POINTS = {
    "CumulativeIncidence.fit": lambda c, t, e: c.CumulativeIncidence().fit(t, e),
    "FineGrayRegression.fit": lambda c, t, e: c.FineGrayRegression().fit(c.X, t, e),
    "PenalizedFineGrayRegression.fit": lambda c, t, e: c.PenalizedFineGrayRegression(
        n_lambda=3
    ).fit(c.X, t, e),
    "CauseSpecificCox.fit": lambda c, t, e: c.CauseSpecificCox().fit(c.X, t, e),
    "CompetingRiskForest.fit": lambda c, t, e: c.CompetingRiskForest(n_estimators=3).fit(c.X, t, e),
    "fit(X, y)": lambda c, t, e: c.FineGrayRegression().fit(c.X, _structured_y(t, e)),
    "FineGrayRegression.score": lambda c, t, e: c.fitted.score(c.X, t, e),
    "PenalizedFineGrayRegression.score": lambda c, t, e: c.fitted_pfg.score(c.X, t, e),
    "CauseSpecificCox.score": lambda c, t, e: c.fitted_csc.score(c.X, t, e),
    "CompetingRiskForest.score": lambda c, t, e: c.forest.score(c.X, t, e),
    "CompetingRiskForest.compute_importance": lambda c, t, e: c.forest.compute_importance(
        c.X, _structured_y(t, e), n_repeats=1
    ),
    "gray_test": lambda c, t, e: c.gray_test(t, e, c.group),
    "concordance_index_cr": lambda c, t, e: c.concordance_index_cr(e, t, c.est),
    "concordance_index_uno_cr": lambda c, t, e: c.concordance_index_uno_cr(e, t, c.est, cause=1),
    "concordance_index_ci": lambda c, t, e: c.concordance_index_ci(e, t, c.est),
    "concordance_index_delta_ci": lambda c, t, e: c.concordance_index_delta_ci(e, t, c.est, -c.est),
    "score_cr": lambda c, t, e: c.score_cr(c.pred, t, e, [1.0, 2.0]),
    "calibration_cr": lambda c, t, e: c.calibration_cr(c.pred, t, e, [1.0, 2.0]),
}


def _structured_y(time, event):
    # Built by hand: Surv.from_arrays already refuses float event codes.
    y = np.zeros(len(time), dtype=[("event", np.float64), ("time", np.float64)])
    y["event"], y["time"] = event, time
    return y


def _good_time_event():
    time = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
    event = np.array([1, 2, 0, 1, 1, 0, 2, 1, 0, 1, 2, 1])
    return time, event


@pytest.fixture(scope="module")
def entry_points():
    import comprisk

    ctx = SimpleNamespace(**{name: getattr(comprisk, name) for name in comprisk.__all__})
    rng = np.random.default_rng(0)
    ctx.X = rng.normal(size=(12, 2))
    ctx.est = ctx.X[:, 0]
    ctx.group = np.tile([0, 1], 6)
    ctx.pred = {"m": np.full((12, 2), 0.3)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ctx.fitted = comprisk.FineGrayRegression().fit(ctx.X, *_good_time_event())
        ctx.fitted_pfg = comprisk.PenalizedFineGrayRegression(n_lambda=3).fit(
            ctx.X, *_good_time_event()
        )
        ctx.fitted_csc = comprisk.CauseSpecificCox().fit(ctx.X, *_good_time_event())
        ctx.forest = comprisk.CompetingRiskForest(n_estimators=3, random_state=0).fit(
            ctx.X, *_good_time_event()
        )
    return {name: partial(call, ctx) for name, call in ENTRY_POINTS.items()}


@pytest.mark.parametrize("name", list(ENTRY_POINTS))
def test_every_entry_point_accepts_valid_codes(entry_points, name):
    """0 for censoring and whole-number floats such as 1.0 remain valid, also
    as Python numbers in an object array (``df.to_numpy()`` on a frame of
    mixed types), which 0.11.0 accepted."""
    time, event = _good_time_event()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        entry_points[name](time, event)
        entry_points[name](time, event.astype(float))
        entry_points[name](time, event.astype(object))
        entry_points[name](time, event.astype(float).astype(object))


@pytest.mark.parametrize("name", list(ENTRY_POINTS))
@pytest.mark.parametrize(
    "bad, match",
    [
        ("negative_code", "non-negative integers"),
        ("fractional_code", "integer-valued"),
        ("negative_time", "time values must be non-negative"),
    ],
)
def test_every_entry_point_rejects_invalid_time_or_event(entry_points, name, bad, match):
    time, event = _good_time_event()
    event = event.astype(float)
    if bad == "negative_code":
        event[0] = -1
    elif bad == "fractional_code":
        event[0] = 1.5
    else:
        time[0] = -1.0
    with pytest.raises(ValueError, match=match):
        entry_points[name](time, event)


def test_cumulative_incidence_reviewer_examples():
    """pyOpenSci #340, round 3: -1 and 1.5 were accepted as event codes, and a
    negative time gave 25% cumulative incidence at time zero."""
    from comprisk import CumulativeIncidence

    times = [1, 2, 3, 4]
    for code in (-1, 1.5):
        with pytest.raises(ValueError):
            CumulativeIncidence().fit(times, [code, 1, 2, 0])
    with pytest.raises(ValueError, match="non-negative"):
        CumulativeIncidence().fit([-1, 2, 3, 4], [1, 1, 2, 0])
    # 1 and 1.0 are the same cause; time zero is valid.
    a = CumulativeIncidence().fit(times, [1, 1, 2, 0]).timepoints([0, 2])[0]
    b = CumulativeIncidence().fit(times, [1.0, 1.0, 2.0, 0.0]).timepoints([0, 2])[0]
    np.testing.assert_array_equal(a, b)
    CumulativeIncidence().fit([0, 2, 3, 4], [1, 1, 2, 0])


def test_negative_censoring_code_is_allowed_with_cencode():
    """A user-chosen negative cencode is the one negative code that stays valid."""
    from comprisk import FineGrayRegression

    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 2))
    time = rng.exponential(1.0, 60)
    event = rng.integers(0, 3, 60)
    ref = FineGrayRegression().fit(X, time, event)
    recoded = np.where(event == 0, -1, event)
    fit = FineGrayRegression(cencode=-1).fit(X, time, recoded)
    np.testing.assert_allclose(fit.coef_, ref.coef_)
    assert fit.score(X, time, recoded) == pytest.approx(ref.score(X, time, event))
    with pytest.raises(ValueError, match="non-negative"):
        FineGrayRegression().fit(X, time, recoded)
    # The cause of interest coded 0 with censoring coded -1.
    usual = np.where(event == 1, 0, np.where(event == 0, -1, event))
    zero_cause = FineGrayRegression(cause=0, cencode=-1).fit(X, time, usual)
    np.testing.assert_allclose(zero_cause.coef_, ref.coef_)
    assert zero_cause.score(X, time, usual) == pytest.approx(ref.score(X, time, event))


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan, 1e300])
def test_event_codes_are_checked_before_the_integer_cast(bad):
    """An infinite or huge float code used to be cast to int64 first: the
    cumulative incidence then had a 'cause 9223372036854775807'. Fine-Gray and
    the C-index functions accepted it too."""
    from comprisk import (
        CumulativeIncidence,
        FineGrayRegression,
        concordance_index_cr,
        concordance_index_uno_cr,
    )

    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1.0, bad, 0.0, 1.0])
    X = np.arange(4.0)[:, None]
    calls = [
        lambda: CumulativeIncidence().fit(time, event),
        lambda: FineGrayRegression().fit(X, time, event),
        lambda: concordance_index_cr(event, time, X[:, 0]),
        lambda: concordance_index_uno_cr(event, time, X[:, 0], cause=1),
    ]
    for call in calls:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # no cast warning first
            with pytest.raises(ValueError, match=r"finite|64-bit"):
                call()


def test_unsigned_codes_must_fit_int64():
    from comprisk import CumulativeIncidence, Surv

    big = np.array([1, 0, np.iinfo(np.uint64).max], dtype=np.uint64)
    with pytest.raises(ValueError, match="64-bit"):
        CumulativeIncidence().fit([1.0, 2.0, 3.0], big)
    # Surv.from_arrays used to wrap it into -1, which could pass as a negative cencode.
    with pytest.raises(ValueError, match="64-bit"):
        Surv.from_arrays(event=big, time=[1.0, 2.0, 3.0])
    ok = Surv.from_arrays(event=np.array([1, 0, 2], dtype=np.uint64), time=[1.0, 2.0, 3.0])
    np.testing.assert_array_equal(ok["event"], [1, 0, 2])


def test_negative_cencode_relabels_without_overflow():
    """With cause 0 and cencode -3, the raw label 0 needs a positive internal code.
    Taking the largest code plus one overflowed for a competing cause coded
    2**63 - 1 and left no target events."""
    from comprisk import FineGrayRegression

    time = np.arange(1.0, 8.0)
    x = np.array([1.4, -0.1, 0.7, 1.2, -1.5, 0.2, 1.5])[:, None]
    base = np.array([0, 2, -3, 0, 2, -3, 0])
    large = np.where(base == 2, np.iinfo(np.int64).max, base)
    a = FineGrayRegression(cause=0, cencode=-3, max_iter=100, gtol=1e-10).fit(x, time, base)
    b = FineGrayRegression(cause=0, cencode=-3, max_iter=100, gtol=1e-10).fit(x, time, large)
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_object_event_codes_are_checked_element_by_element():
    """Each number in an object array is checked and converted on its own: an
    integer code above 2**53 is kept exactly (a common dtype would round it to
    a float), NumPy bools are read as 0/1, and strings, None, fractions and
    NaN are rejected."""
    from comprisk._validation import check_event_codes

    codes = check_event_codes(
        np.array([0, 1.0, 2**53 + 1, np.bool_(True), np.int32(2)], dtype=object)
    )
    assert codes.tolist() == [0, 1, 2**53 + 1, 1, 2]
    from fractions import Fraction

    near_one = Fraction(2**54 + 1, 2**54)  # rounds to 1.0 as a float
    for bad in (["0", "1"], [0, None], [0, 1.5], [0, float("nan")], [0, 2**64], [0, near_one]):
        with pytest.raises(ValueError):
            check_event_codes(np.array(bad, dtype=object))


# ---------------------------------------------------------------------------
# Non-finite covariates at fit
# ---------------------------------------------------------------------------

# The reviewer's six subjects; the NaN row is a target event.
_NONFINITE_X = np.array([[np.nan], [1.0], [-1.0], [-1.0], [1.0], [-1.0]])
_NONFINITE_T = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_NONFINITE_E = np.array([1, 1, 1, 0, 2, 0])

_FITS_ON_X = {
    "FineGrayRegression": lambda c, X, t, e: c.FineGrayRegression().fit(X, t, e),
    "CauseSpecificCox": lambda c, X, t, e: c.CauseSpecificCox().fit(X, t, e),
    "PenalizedFineGrayRegression": lambda c, X, t, e: c.PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[0.05]
    ).fit(X, t, e),
    "PenalizedFineGrayRegression(cv=2)": lambda c, X, t, e: c.PenalizedFineGrayRegression(
        penalty="ridge", lambdas=[0.05, 0.01], cv=2, cv_random_state=0
    ).fit(X, t, e),
    "CompetingRiskForest": lambda c, X, t, e: c.CompetingRiskForest(n_estimators=2).fit(X, t, e),
}


@pytest.mark.parametrize("name", list(_FITS_ON_X))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_every_fit_rejects_non_finite_covariates(name, bad):
    """A NaN or infinite covariate raises at fit, with the forest's message.
    The penalized fit dropped such a column (its scale was not finite) and
    reported coefficient 0 with ``converged_`` True, and its cumulative
    incidence depended on the row order (0.259, 0.283 or 0.313 for the same
    data); the other two returned coefficient 0 with ``converged_`` False."""
    import comprisk

    X = _NONFINITE_X.copy()
    X[0, 0] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=r"X contains non-finite values \(NaN or inf\)"):
            _FITS_ON_X[name](comprisk, X, _NONFINITE_T, _NONFINITE_E)
    # the same fit on finite covariates runs
    X[0, 0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _FITS_ON_X[name](comprisk, X, _NONFINITE_T, _NONFINITE_E)


def test_non_finite_covariate_of_a_subject_outside_every_risk_set_raises():
    """A subject censored before the first target event enters no risk set and
    changes no estimate, but a NaN there is still a data error."""
    import comprisk

    X = np.array([[np.nan], [1.0], [-1.0], [-1.0], [1.0], [-1.0], [0.5]])
    t = np.array([0.5, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0])
    e = np.array([0, 1, 1, 0, 2, 0, 1])
    for name, fit in _FITS_ON_X.items():
        if name == "CompetingRiskForest":
            continue
        with pytest.raises(ValueError, match="non-finite"):
            fit(comprisk, X, t, e)


def test_a_list_of_mixed_numbers_keeps_large_codes_apart():
    """[2**53, 2**53 + 1, 1, 0.0] took a common float dtype, which rounded
    2**53 + 1 to 2**53 and merged two causes (one incidence of 0.5 at time 2
    instead of two of 0.25). Each value is now checked as given."""
    from comprisk import CumulativeIncidence

    big = 2**53
    fitted = CumulativeIncidence().fit([1, 2, 3, 4], [big, big + 1, 1, 0.0])
    assert {k for _, k in fitted.curves_} == {1, big, big + 1}
    for k in (big, big + 1):
        cif, _ = fitted.curves_[(None, k)].evaluate([2.0])
        np.testing.assert_allclose(cif, [0.25])
    with pytest.raises(ValueError, match="integer-valued"):
        CumulativeIncidence().fit([1, 2, 3], [1, 1.5, 0])


def test_float_censor_does_not_merge_adjacent_integer_causes():
    from comprisk import concordance_index_cr, gray_test

    c = 2**53
    time = [1, 2, 3, 4]
    event = [c, c + 1, 2, 0.0]
    assert concordance_index_cr(event, time, [2, 3, 0, 1], cause=c) == pytest.approx(2 / 3)
    group = [0, 1, 1, 0]
    expected = gray_test(time, [1, 2, 2, 0], group)
    assert gray_test(time, event, group, cause=c).stat == pytest.approx(expected.stat)
