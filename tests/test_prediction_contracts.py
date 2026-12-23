"""Invariants of the public prediction, scoring and archive interfaces."""

import pickle
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import comprisk as cr
from comprisk._splits import bin_times, cause_specific_log_rank_statistic


def forest(mode, **kwargs):
    return cr.CompetingRiskForest(
        mode=mode,
        splitrule="logrank",
        n_estimators=1,
        sampsize=1.0,
        nsplit=0,
        n_jobs=1,
        random_state=242012,
        **kwargs,
    )


def two_groups():
    return (
        np.repeat([0.0, 10.0], 4)[:, None],
        np.array([1, 2, 2, 2, 2, 2, 2, 10.0]),
        np.array([1, 2, 2, 2, 1, 1, 1, 0]),
    )


@pytest.mark.parametrize("scale", [1.0, 1e-7, 1e-250, 1e250])
def test_weight_units_leave_split_statistic_and_predictions_unchanged(scale):
    x = np.repeat([0.0, 10.0], 3)[:, None]
    t = np.arange(1.0, 7.0)
    e = np.array([1, 1, 1, 2, 2, 2])
    w = [2 * scale, scale]
    stat = cause_specific_log_rank_statistic(bin_times(t, e), x[:, 0] == 0, weights=w, n_causes=2)
    assert stat == pytest.approx(1.85**2 / 0.6775)
    fit = forest("reference", cause_weights=w).fit(x, t, e)
    np.testing.assert_array_equal(fit.predict_cif(x, [3])[:, 0, 0], e == 1)


def test_large_weight_on_a_cause_with_no_variance():
    tb = bin_times(np.arange(1.0, 7.0), np.array([1, 1, 1, 2, 2, 2]))
    left = np.arange(6) < 3
    assert cause_specific_log_rank_statistic(
        tb, left, weights=[1e-250, 1e250], n_causes=2
    ) == pytest.approx(1.85**2 / 0.6775)
    assert cause_specific_log_rank_statistic(tb, left, weights=[0, 1], n_causes=2) == 0
    with pytest.raises(ValueError, match="cause_weights"):
        forest("reference", cause_weights=[1, np.inf]).fit(*two_groups())


@pytest.mark.parametrize("mode", ["default", "reference"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_forest_rejects_missing_inputs_before_routing(mode, sign):
    x, t, e = two_groups()
    fit = forest(mode).fit(sign * x, t, e)
    y = cr.Surv.from_arrays(e, t)
    q = sign * x
    np.testing.assert_array_equal(fit.predict_cif(q[[0, -1]], [2])[:, 0, 0], [0.25, 0.75])
    for fun in [fit.predict_cif, fit.predict_chf, fit.shap_values]:
        with pytest.raises(ValueError, match="NaN"):
            fun(q, times=[1, np.nan, 2])
    q[1, 0] = np.nan
    for fun in [fit.predict, fit.predict_risk, fit.predict_cif, fit.predict_chf, fit.shap_values]:
        with pytest.raises(ValueError, match="NaN"):
            fun(q)
    for fun in [fit.score, fit.compute_importance]:
        with pytest.raises(ValueError, match="NaN"):
            fun(q, y)


@pytest.mark.parametrize("mode", ["default", "reference"])
@pytest.mark.parametrize("lo", [1.0, 2.0**52 + 1, 1.1e308, -1.1e308, 0.0])
def test_adjacent_values_always_have_a_cut(mode, lo):
    hi = np.nextafter(lo, np.inf)
    x = np.repeat([lo, hi], 3)[:, None]
    fit = forest(mode).fit(x, np.arange(1, 7), [1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(fit.predict_cif(x[[0, -1]], [3])[:, 0, 0], [1, 0])


def test_missing_query_time_does_not_select_the_last_jump():
    x, t, e = two_groups()
    aj = cr.CumulativeIncidence().fit(t, e)
    with pytest.raises(ValueError, match="NaN"):
        aj.timepoints([1, np.nan, 10])
    # All censored: no curves, and NaN is still refused.
    with pytest.raises(ValueError, match="NaN"):
        cr.CumulativeIncidence().fit([2, 3], [0, 0]).timepoints([np.nan])
    for fit in [cr.FineGrayRegression(), cr.PenalizedFineGrayRegression(lambdas=[0.04], n_jobs=1)]:
        fit.fit(x, t, e)
        with pytest.raises(ValueError, match="NaN"):
            fit.predict_cumulative_incidence(x, [1, np.nan, 10])
        p = fit.predict_cumulative_incidence(x, [0, 10, 12])
        np.testing.assert_array_equal(p[:, 0], 0)
        np.testing.assert_array_equal(p[:, 1], p[:, 2])


@pytest.mark.parametrize("code", [7, np.int64(7), np.uint64(7), 7.0])
def test_exact_cause_labels_survive_scalar_conversion(code):
    j = 2**53
    e = np.array([j, j, j + 1, 7])
    x = np.array([[1.0], [0.0], [0.0], [1.0]])
    fit = cr.CauseSpecificCox(cause=j, cencode=code, max_iter=80, gtol=1e-10)
    t = np.arange(1, 5)
    fit.fit(x, t, e)
    assert np.exp(fit.coef_[0]) == pytest.approx(np.sqrt(2))
    assert fit.score(x, t, e) == cr.CauseSpecificCox().fit(x, t, [1, 1, 2, 0]).score(
        x, t, [1, 1, 2, 0]
    )
    np.testing.assert_array_equal(e, [j, j, j + 1, 7])


@pytest.mark.parametrize(
    "cls", [cr.FineGrayRegression, cr.CauseSpecificCox, cr.PenalizedFineGrayRegression]
)
@pytest.mark.parametrize("code", [0.2, -0.2, np.nan, np.inf, -np.inf, 2**63])
def test_invalid_censoring_code_in_fit_and_score(cls, code):
    model = cls(cencode=code)
    for fun in (model.fit, model.score):
        with pytest.raises(ValueError, match="cencode"):
            fun(*two_groups())


@pytest.mark.parametrize("unit", [1.0, 1e-9, 1e9])
def test_calibration_matches_prediction_and_observation_together(unit):
    grid = np.array([0.3, 0.300001]) * unit
    t = np.repeat([grid[1], grid[1] * 3], 3)
    y = [1, 1, 1, 2, 2, 2]

    def calibrate(q):
        return cr.score_cr(
            {"m": np.tile([0.0, 0.5], (6, 1))},
            t,
            y,
            grid,
            metrics=("brier",),
            n_jobs=1,
            calibration_at=[q],
            calibration_n_bins=2,
        ).calibration

    for j in (0, 1):
        for direction in (-np.inf, np.inf):
            row = calibrate(np.nextafter(grid[j], direction)).iloc[0]
            assert row["times"] == grid[j]
            assert row["predicted_decile"] == row["observed_freq"] == 0.5 * j
    with pytest.raises(ValueError, match="not in eval_times"):
        calibrate(grid.mean())


def test_calibration_prefers_exact_grid_point_and_rejects_ambiguous_queries():
    from comprisk.evaluation import _calibration_columns

    lo = 0.3
    mid = 0.1 + 0.2
    hi = np.nextafter(mid, np.inf)
    assert _calibration_columns(np.array([lo, mid, hi]), [mid]).item() == 1
    with pytest.raises(ValueError, match="not in eval_times"):
        _calibration_columns(np.array([lo, hi]), [mid])


@pytest.mark.parametrize("fn", [cr.score_cr, cr.calibration_cr])
@pytest.mark.parametrize("bad", [-0.01, 1.01, 25.0])
def test_evaluation_requires_probabilities(fn, bad):
    _, t, e = two_groups()
    with pytest.raises(ValueError, match="probabilities"):
        fn({"bad": np.full((len(e), 1), bad)}, t, e, [2.0])


def test_named_outcomes_keep_roles_after_slicing():
    x, t, e = two_groups()
    y = cr.Surv.from_arrays(e, t, name_event="status", name_time="days")
    assert y.dtype.names == ("status", "days")
    order = np.arange(len(t))[::-1]
    fit = forest("default").fit(x[order], y[order])
    np.testing.assert_array_equal(fit.predict_cif(x[[0, -1]], [2])[:, 0, 0], [0.25, 0.75])
    with pytest.raises(ValueError, match="reserved"):
        cr.Surv.from_arrays(e, t, name_event="time", name_time="event")


def test_archive_requires_all_split_baseline_arrays(tmp_path):
    x = np.array([2.0**53, 2.0**53, 1, 0, 1, 0, 0, 0, 0, 0])[:, None]
    t = [0, 0, 1, 1, 2, 2, 2, 2, 2, 2]
    e = [1, 0, 1, 1, 2, 0, 0, 2, 0, 0]
    model = cr.FineGrayRegression(gtol=1e-8, max_iter=100).fit(x, t, e)
    path = tmp_path / "model.crm"
    model.save(path)
    assert cr.load(path).predict_cumulative_incidence(x[:1], [0]).item() == pytest.approx(
        1 - np.exp(-0.5)
    )
    with ZipFile(path) as src:
        for field in (
            "log_cum_hazard",
            "log_cum_hazard_offset",
            "log_cum_hazard_rel",
            "offset_x",
            "offset_at",
        ):
            buf = BytesIO()
            with ZipFile(buf, "w") as dst:
                for name in src.namelist():
                    if name != f"arrays/state_baseline_{field}.npy":
                        dst.writestr(name, src.read(name))
            buf.seek(0)
            with pytest.raises(ValueError, match=field):
                cr.load(buf)


@pytest.mark.parametrize("names", [("", "t"), ("t", "t"), ("x", "event"), ("time", "x")])
def test_field_names_have_distinct_roles(names):
    with pytest.raises(ValueError):
        cr.Surv.from_arrays([1], [2], name_event=names[0], name_time=names[1])


def test_area_keeps_ties_across_batch_sizes():
    from comprisk._importance import _left_riemann

    rng = np.random.default_rng(242012)
    grid = np.sort(rng.uniform(0, 5, 37))
    curves = np.sort(rng.uniform(size=(23, len(grid))), axis=1)
    single = np.array([_left_riemann(row, grid) for row in curves])
    np.testing.assert_array_equal(_left_riemann(curves, grid), single)
    np.testing.assert_array_equal(_left_riemann(curves[::-1], grid), single[::-1])


def test_version_two_requires_log_baseline(tmp_path):
    import json

    x, t, e = two_groups()
    model = cr.FineGrayRegression().fit(x, t, e)
    path = tmp_path / "model.crm"
    model.save(path)
    buf = BytesIO()
    with ZipFile(path) as src, ZipFile(buf, "w") as dst:
        meta = json.loads(src.read("meta.json"))
        assert meta["format_version"] == 4
        # As 0.12.0 wrote it: version 2, no list of absent fields.
        meta["format_version"] = 2
        del meta["absent_state"]
        dst.writestr("meta.json", json.dumps(meta))
        for name in src.namelist():
            if name not in ("meta.json", "arrays/state_baseline_log_cum_hazard.npy"):
                dst.writestr(name, src.read(name))
    buf.seek(0)
    with pytest.raises(ValueError, match="baseline_log_cum_hazard"):
        cr.load(buf)


def test_forest_checks_sparse_codes_without_expanding_the_label_range(monkeypatch):
    from comprisk import _validation

    def bounded_range(*args):
        result = range(*args)
        assert len(result) < 1000
        return result

    # A regression must fail the test before it can exhaust memory.
    monkeypatch.setattr(_validation, "range", bounded_range, raising=False)
    x, t, e = two_groups()
    e[e == 2] = 2**53 + 1
    with pytest.raises(ValueError, match="contiguous"):
        forest("default").fit(x, t, e)


@pytest.mark.parametrize("mode", ["default", "reference"])
def test_oob_predictions_keep_the_validated_rows(mode):
    x, t, e = two_groups()
    x, t, e = (np.tile(x, (8, 1)), np.tile(t, 8), np.tile(e, 8))
    fit = cr.CompetingRiskForest(
        mode=mode, n_estimators=12, n_jobs=1, random_state=242012, splitrule="logrank"
    ).fit(x, t, e)
    before = fit.predict_oob_risk()
    assert np.nanmax(before) > np.nanmin(before)
    x[:] = np.nan
    np.testing.assert_array_equal(fit.predict_oob_risk(), before)


@pytest.mark.parametrize("mode", ["default", "reference"])
@pytest.mark.parametrize("n", [7, 49])
def test_forest_boundary_cif_can_be_scored(mode, n):
    # Two subjects in one leaf have different causes. The remaining subjects
    # all reach cause 1. The two leaves therefore end at 1/2 and 1.
    x = np.ones((n, 1))
    x[:2] = 0
    t = np.arange(1, n + 1, dtype=float)
    e = np.ones(n, dtype=int)
    e[0] = 2
    fit = forest(mode, min_samples_split=2, min_samples_leaf=1, max_depth=1).fit(x, t, e)
    grid = t[-2:]
    cif = fit.predict_cif(x, grid)
    assert np.all((cif >= 0) & (cif <= 1))
    assert np.all(np.diff(cif, axis=-1) >= 0)
    assert np.all(cif.sum(axis=1) <= 1 + n * np.finfo(float).eps)
    np.testing.assert_array_equal(cif[2:, 0, -1], 1.0)
    assert fit.predict_chf(x, grid)[-1, 0, -1] > 1
    assert fit.predict_risk(x)[-1] > 1
    pred = {"forest": cif[:, 0, :]}
    score = cr.score_cr(pred, t, e, grid, metrics=("brier",), n_jobs=1)
    assert score.brier["Brier"].iloc[-1] == pytest.approx(0.5 / n)
    assert not cr.calibration_cr(pred, t, e, grid, n_bins=2).empty


def test_cif_guard_preserves_valid_values_and_rejects_invalid_results():
    from comprisk._estimators import _finish_cif

    valid = np.array([0.0, 0.2, np.nextafter(1.0, 0.0), 1.0])
    np.testing.assert_array_equal(_finish_cif(valid.copy(), 4), valid)
    for bad in [-1e-16, 1.01, np.inf, -np.inf, np.nan]:
        with pytest.raises(FloatingPointError):
            _finish_cif(np.array([0.0, bad]), 100)


def test_old_leaf_table_roundoff_checked_at_prediction(monkeypatch):
    x, t, e = two_groups()
    fit = forest("default").fit(x, t, e)
    # Query a single point from a legacy table with a full grid's roundoff.
    value = 1 + 8 * np.finfo(float).eps
    monkeypatch.setattr(fit, "_predict_quantity", lambda *args: np.full((len(x), 1, 1), value))
    assert np.all(fit.predict_cif(x, [10]) == 1)
    assert np.all(fit.predict_chf(x, [10]) == value)
    value = 1.01
    with pytest.raises(FloatingPointError):
        fit.predict_cif(x, [10])


def test_pure_cause_with_censoring_and_empty_tail():
    from comprisk._estimators import aalen_johansen_from_counts, aalen_johansen_from_counts_batched

    counts = np.array([[1, 1, 1, 1, 1, 0, 0], [0] * 7])
    at_risk = np.array([5, 4, 3, 2, 1, 0, 0])
    a = aalen_johansen_from_counts(counts, at_risk, 2)
    b = aalen_johansen_from_counts_batched(counts[None], at_risk[None], 2)[0]
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[0, 4:], 1.0)
    # If one additional subject is censored later, the CIF must stay below 1.
    t = np.arange(1.0, 7.0)
    fit = cr.CumulativeIncidence().fit(t, [1] * 5 + [0])
    cif, _ = fit.curves_[(None, 1)].evaluate([5, 6, 7])
    np.testing.assert_allclose(cif, [5 / 6, 5 / 6, np.nan])


def one_split(**kwargs):
    return forest("reference", max_depth=1, min_samples_split=2, min_samples_leaf=1, **kwargs)


def cancelling_split(weights, sign):
    # At time 3 the causes contribute 1/2, 1/2 and -1/2 to the numerator.
    x = sign * np.array([-2.0, -2.0, 4.0, 4.0])[:, None]
    t = [3.0, 3.0, 3.0, 8.0]
    e = [1, 2, 3, 0]
    stat = cause_specific_log_rank_statistic(
        bin_times(np.array(t), np.array(e)), x[:, 0] < 0, weights=weights, n_causes=3
    )
    return x, stat, one_split(cause_weights=weights).fit(x, t, e)


@pytest.mark.parametrize(
    "weights",
    [
        [1.0, 2.0, 3.0],
        [0.25, 0.5, 0.75],
        [2.0**-40, 2.0**-39, 3 * 2.0**-40],
        [2.0**-1070, 2.0**-1069, 3 * 2.0**-1070],
    ],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_weighted_numerators_that_cancel_give_no_split(weights, sign):
    # w1 + w2 = w3 exactly in binary, so the weighted numerator is exactly 0.
    assert Fraction(weights[0]) + Fraction(weights[1]) == Fraction(weights[2])
    x, stat, fit = cancelling_split(weights, sign)
    assert stat == 0
    assert fit.trees_[0].is_leaf
    np.testing.assert_array_equal(fit.predict_cif(x, [3])[:, 0, 0], 0.25)


@pytest.mark.parametrize("sign", [-1, 1])
def test_decimal_weights_that_cancel_only_in_decimal_split(sign):
    # 0.1 + 0.2 is not 0.3 in binary, so these weights do not cancel.
    weights = [0.1, 0.2, 0.3]
    assert Fraction(weights[0]) + Fraction(weights[1]) != Fraction(weights[2])
    _, stat, fit = cancelling_split(weights, sign)
    assert stat > 0
    assert not fit.trees_[0].is_leaf


@pytest.mark.parametrize(
    "unit", [1.0, 0.75, 1.25, 3.0, 13.0, 2.0**-40, 1e-322, 2.0**-1074, 2.0**1000]
)
def test_weight_units_keep_the_tie_rule(unit):
    # Both features give the statistic 55/107 at weights 5:1. A tie goes to
    # the lower feature index whatever the units, as long as the weights are
    # exactly 5:1 in binary. [0.35, 0.07] is not: 0.35 is not five times 0.07.
    weights = [5 * unit, unit]
    assert Fraction(weights[0]) == 5 * Fraction(unit)
    x = np.array([[0, 0], [1, 0]] + [[0, 1]] * 5 + [[1, 0]] * 4 + [[1, 1]], dtype=float)
    t = [3.0] * 7 + [8.0] * 5
    e = [1, 1] + [2] * 5 + [0] * 5
    fit = one_split(cause_weights=weights, max_features=None).fit(x, t, e)
    assert fit.trees_[0].feature == 0


@pytest.mark.parametrize("tag", ["cold", "warm"])
def test_reference_forest_saved_by_0_12_0_uses_its_counts(tag):
    # Saved by comprisk 0.12.0 before (cold) and after (warm) a prediction,
    # which stored the leaf tables of that version in the warm file. 0.12.0
    # gives risks [14.000000000000004, 14] from either file:
    #   X = np.repeat([0.0, 1.0], [10, 8])[:, None]
    #   t = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5] + [1] * 7 + [17]
    #   e = [1] * 17 + [2]
    #   CompetingRiskForest(mode="reference", device="cpu", n_jobs=1, n_estimators=1,
    #       max_depth=1, min_samples_split=2, min_samples_leaf=1, sampsize=1.0, nsplit=0,
    #       random_state=13, splitrule="logrank").fit(X, t, e)
    path = Path(__file__).parent / "fixtures" / f"reference_forest_0_12_0_{tag}.pkl"
    fit = pickle.loads(path.read_bytes())
    q = np.array([[0.0], [1.0]])
    # Leaf areas are 1/5 + 2/5 + 3/5 + 4/5 + 12 = 14 and (7/8) * 16 = 14.
    np.testing.assert_array_equal(fit.predict_cif(q)[:, 0, -1], [1.0, 0.875])
    np.testing.assert_array_equal(fit.predict_risk(q), [14.0, 14.0])
    assert fit.score(q, [2, 4], [1, 2]) == 0.5
    y = cr.Surv.from_arrays([1, 2], [2, 4])
    vimp = fit.compute_importance(q, y, causes=[1], n_jobs=1, n_repeats=1, random_state=0)
    np.testing.assert_array_equal(vimp.cause_1_vimp, [0.0])
    values, base = fit.shap_values(q, time_aggregate="integrated_cif", n_jobs=1)
    np.testing.assert_array_equal(values, 0.0)
    # The SHAP base sums the same areas in another order; Linux ends 1 ulp low.
    np.testing.assert_allclose(base, [14.0, 0.0], rtol=4 * np.finfo(float).eps, atol=0)
    again = pickle.loads(pickle.dumps(fit))
    assert again.trees_[0].left._cif is None and again.trees_[0]._flat is None


@pytest.mark.parametrize("mode", ["default", "reference"])
def test_cause_that_empties_the_leaf_ends_at_exactly_one(mode):
    # Every subject has cause 1 and nobody is censored, so both leaves end at
    # exactly 1 and the two subjects are tied.
    x = np.repeat([0.0, 1.0], [10, 3])[:, None]
    t = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 12, 12]
    fit = forest(mode, max_depth=1, min_samples_split=2, min_samples_leaf=1).fit(x, t, [1] * 13)
    q = np.array([[0.0], [1.0]])
    np.testing.assert_array_equal(fit.predict_cif(q, [12])[:, 0, 0], [1.0, 1.0])
    assert fit.score(q, [4, 13], [1, 2], kind="cif_last") == 0.5


def test_exact_one_needs_counts_that_prove_it():
    from comprisk._estimators import aalen_johansen_from_counts

    # Survival reaches 0 at the last time, but two causes have occurred.
    counts = np.array([[1, 0, 1], [0, 1, 0]])
    cif = aalen_johansen_from_counts(counts, np.array([3, 2, 1]), 2)
    np.testing.assert_allclose(cif[:, -1], [2 / 3, 1 / 3])
    assert cif[0, -1] < 1


@pytest.mark.parametrize("weights", [[1.0, 1.0], [1e308, 1e308]])
def test_composite_importance_with_large_weights(weights):
    x = np.array([[0.0], [0.0], [1.0], [1.0]])
    fit = one_split(cause_weights=weights).fit(x, [2, 2, 4, 4], [1, 1, 2, 2])
    y = cr.Surv.from_arrays([1, 2], [2, 4])
    vimp = fit.compute_importance(
        np.array([[0.0], [1.0]]), y, n_jobs=1, n_repeats=1, random_state=0
    )
    np.testing.assert_array_equal(vimp.composite_vimp, [0.5])


def test_masked_entries_are_rejected():
    x, t, e = two_groups()
    fit = forest("reference").fit(x, t, e)
    with pytest.raises(ValueError, match="masked"):
        fit.predict_cif(np.ma.array(x, mask=True))
    with pytest.raises(ValueError, match="masked"):
        fit.predict_cif(x, np.ma.array([1.0, 2.0], mask=[0, 1]))
    with pytest.raises(ValueError, match="masked"):
        forest("reference").fit(x, np.ma.array(t, mask=t > 5), e)
    with pytest.raises(ValueError, match="masked"):
        cr.CumulativeIncidence().fit(t, e).timepoints(np.ma.array([1.0], mask=[1]))
    fg = cr.FineGrayRegression()
    with pytest.raises(ValueError, match="masked"):
        fg.fit(np.ma.array(x, mask=x > 5), t, e)
    fg.fit(x, t, e)
    with pytest.raises(ValueError, match="masked"):
        fg.predict_cumulative_incidence(np.ma.array(x[:2], mask=True), [2.0])
    # Masked arrays inside a list lose their mask in a plain conversion.
    for model in (fit, forest("default").fit(x, t, e)):
        with pytest.raises(ValueError, match="masked"):
            model.predict_cif([np.ma.array([3.0], mask=True)], [2.0])
    # A masked array with nothing masked is ordinary data.
    np.testing.assert_array_equal(fit.predict_cif(np.ma.array(x)), fit.predict_cif(x))


@pytest.mark.parametrize("unit", [1.0, 0.6, 0.7, 1.5, 2.0**-30, 3e-170, 7e200])
def test_weights_that_differ_slightly_are_not_a_tie(unit):
    # The two weights differ by a relative 4 * 2^-40. Feature 1 is then
    # strictly better, so it must win in any units, also with weights this
    # close to each other.
    x = np.ones((12, 2))
    x[[0, 3, 4], 0] = 0
    x[[0, 1, 3], 1] = 0
    t = [2.0, 2, 6, 2, 2, 6] + [6.0] * 6
    e = [1, 1, 0, 2, 2, 0] + [0] * 6
    a = 1 + 4 * 2.0**-40
    fit = one_split(cause_weights=[unit * a, unit], max_features=None).fit(x, t, e)
    assert fit.trees_[0].feature == 1
    np.testing.assert_allclose(fit.predict_cif(x[[1, 4]], [2])[:, 0, 0], [2 / 3, 0])
    # One cause 1 event on the left and one cause 2 event on the right at the
    # same time: equal weights cancel exactly, and weights 1 + 2^-39 and 1
    # do not, so only they give a split.
    xc = np.repeat([0.0, 1.0], 3)[:, None]
    tc = [2.0, 6, 6, 2, 6, 6]
    ec = [1, 0, 0, 2, 0, 0]
    assert one_split(cause_weights=[unit, unit]).fit(xc, tc, ec).trees_[0].is_leaf
    fit = one_split(cause_weights=[unit * (1 + 2.0**-39), unit]).fit(xc, tc, ec)
    assert not fit.trees_[0].is_leaf


@pytest.mark.parametrize("mode", ["default", "reference"])
def test_importance_cached_by_an_earlier_release_is_dropped_on_load(mode):
    x, t, e = two_groups()
    fit = forest(mode).fit(x, t, e)
    fit.compute_importance(x, cr.Surv.from_arrays(e, t), n_jobs=1, n_repeats=1, random_state=0)
    again = pickle.loads(pickle.dumps(fit))
    assert again.feature_importances_.equals(fit.feature_importances_)
    # Files from 0.12.0 have no version mark, and their trees now predict
    # with this release, so the importance they cached is stale.
    state = fit.__getstate__()
    del state["_pickle_version"]
    old = cr.CompetingRiskForest.__new__(cr.CompetingRiskForest)
    old.__setstate__(state)
    with pytest.raises(AttributeError, match="compute_importance"):
        _ = old.feature_importances_


def test_risk_integration_does_not_depend_on_memory_layout():
    from comprisk._importance import _left_riemann

    rng = np.random.default_rng(0)
    grid = np.cumsum(rng.random(200))
    values = rng.random((7, 200))
    expected = np.array([_left_riemann(row, grid) for row in values])
    for layout in (values, np.asfortranarray(values), values[::-1][::-1], values.T.copy().T):
        np.testing.assert_array_equal(_left_riemann(layout, grid), expected)


@pytest.mark.parametrize("mode", ["reference", "default"])
def test_equal_integrated_risks_stay_tied(mode):
    """Both leaves integrate to exactly 0.6; a float sum gave 0.6000000000000001."""
    X = np.array([[0.0]] * 10 + [[3.0]] * 5)
    t = [1, 3] + [7] * 8 + [6] * 3 + [7] * 2
    e = [1] + [2] * 9 + [1] * 3 + [2] * 2
    f = cr.CompetingRiskForest(
        mode=mode,
        splitrule="logrank",
        n_estimators=1,
        n_jobs=1,
        nsplit=0,
        max_features=None,
        random_state=19,
        sampsize=1.0,
        max_depth=1,
        min_samples_split=2,
        min_samples_leaf=1,
    ).fit(X, t, e)
    q = X[[0, 10]]
    y = cr.Surv.from_arrays([1, 1], [2, 5])
    risk = f.predict_risk(q)
    assert risk[0] == risk[1] == 0.6
    assert f.score(q, y) == 0.5
    imp = f.compute_importance(q, y, causes=[1], n_jobs=1, n_repeats=1, random_state=0)
    assert imp.cause_1_vimp.tolist() == [0.0]


@pytest.mark.parametrize("mode", ["reference", "default"])
def test_equal_forest_means_stay_tied(mode, tmp_path):
    """Exact risks 2/20 + 5/25 and 3/10 + 0 both average to 3/20 over the two
    trees; rounding each tree's value first gave 0.15000000000000002 and 0.15."""
    X = np.array([[0.0, 0.0]] * 15 + [[0.0, 1.0]] * 5 + [[1.0, 0.0]] * 10)
    t = [2, 2] + [3] * 18 + [1, 2] + [3] * 8
    e = [1 if z < 3 else 2 for z in t]
    f = cr.CompetingRiskForest(
        mode=mode,
        device="cpu",
        n_estimators=2,
        n_jobs=1,
        random_state=42,
        sampsize=1.0,
        max_depth=1,
        max_features=1,
        nsplit=0,
        min_samples_leaf=1,
        min_samples_split=2,
        n_bins=5,
        splitrule="logrank",
    ).fit(X, t, e)
    q = np.array([[0.0, 0.0], [1.0, 1.0]])
    y = cr.Surv.from_arrays([1, 1], [1, 2])
    models = [f, pickle.loads(pickle.dumps(f))]
    if mode == "default":  # save() writes default-mode forests only
        f.save(tmp_path / "f.crm")
        models.append(cr.load(tmp_path / "f.crm"))
    for model in models:
        assert model.predict_risk(q).tolist() == [0.15, 0.15]
        assert model.score(q, y) == 0.5
        imp = model.compute_importance(q, y, causes=[1], n_jobs=1, n_repeats=1, random_state=0)
        assert sorted(imp.cause_1_vimp.tolist()) == [-0.5, 0.5]


def _exact_forest_risk(f, X, cause=1, trees=None):
    """Oracle: each row's exact leaf areas summed over ``trees`` as fractions,
    divided by their number and rounded once."""
    from fractions import Fraction

    from comprisk._binning import apply_bins
    from comprisk._estimators import integrated_cif_exact_fractions
    from comprisk._importance import _integrated_leaf_flat, _leaf_counts
    from comprisk._tree_flat import predict_leaf_indices

    X_in = apply_bins(X, f.bin_edges_) if f.mode == "default" else X
    trees = range(len(f.trees_)) if trees is None else trees
    sums = [Fraction(0)] * len(X)
    for i in trees:
        tree = f.trees_[i]
        leaves = predict_leaf_indices(_integrated_leaf_flat(tree, f.unique_times_), X_in)
        for r, leaf in enumerate(leaves.tolist()):
            counts = _leaf_counts(tree, leaf)
            sums[r] += integrated_cif_exact_fractions(*counts, f.unique_times_)[cause - 1]
    return [float(x / len(trees)) for x in sums]


@pytest.mark.parametrize("mode", ["reference", "default"])
@pytest.mark.parametrize("seed", range(4))
def test_forest_risk_is_the_exact_mean_rounded_once(mode, seed):
    rng = np.random.default_rng(seed)
    n = 60
    X = rng.integers(0, 4, size=(n, 3)).astype(float)
    t = rng.integers(1, 9, size=n).astype(float)
    e = rng.integers(0, 3, size=n)
    f = cr.CompetingRiskForest(
        mode=mode, n_estimators=7, n_jobs=1, random_state=seed, min_samples_leaf=3, max_depth=3
    ).fit(X, t, e)
    risk = f.predict_risk(X)
    assert risk.tolist() == _exact_forest_risk(f, X)
    order = rng.permutation(n)
    np.testing.assert_array_equal(f.predict_risk(X[order]), risk[order])
    np.testing.assert_array_equal([f.predict_risk(X[[i]])[0] for i in range(n)], risk)


@pytest.mark.parametrize("mode", ["reference", "default"])
def test_out_of_bag_risk_is_the_exact_mean_over_its_trees(mode):
    rng = np.random.default_rng(7)
    n = 50
    X = rng.integers(0, 3, size=(n, 2)).astype(float)
    t = rng.integers(1, 7, size=n).astype(float)
    e = rng.integers(0, 3, size=n)
    f = cr.CompetingRiskForest(
        mode=mode, n_estimators=9, sampsize=0.6, n_jobs=1, random_state=3, min_samples_leaf=3
    ).fit(X, t, e)
    got = f.predict_oob_risk()
    for r in range(n):
        trees = [i for i, oob in enumerate(f.oob_indices_) if r in set(oob.tolist())]
        if not trees:
            assert np.isnan(got[r])
        else:
            assert got[r] == _exact_forest_risk(f, X[[r]], trees=trees)[0]


def _two_parts(r):
    hi = r.numerator / r.denominator
    p, q = hi.as_integer_ratio()
    return hi, (r.numerator * q - p * r.denominator) / (r.denominator * q)


@pytest.mark.parametrize("n_terms", [1, 2, 3, 50, 501])
def test_rounding_from_two_parts_matches_exact_division(n_terms):
    """The double-double sum and its error bound decide the rounding of most
    means; the ones they leave undecided are within the bound of a midpoint.
    Cases aimed at midpoints between floats are included."""
    import math
    from fractions import Fraction
    from itertools import pairwise

    from comprisk._importance import _dd_add, _round_mean

    rng = np.random.default_rng(n_terms)
    rows = []
    for j in range(300):
        if j % 3 == 0:
            terms = [
                Fraction(int(rng.integers(0, 60)), int(rng.choice([20, 10, 7, 3])))
                for _ in range(n_terms)
            ]
        elif j % 3 == 1:
            c = float(rng.uniform(0.01, 50))
            mid = (Fraction(c) + Fraction(math.nextafter(c, math.inf))) / 2
            target = mid + Fraction(int(rng.integers(-1, 2)), 10 ** int(rng.integers(17, 40)))
            terms = [target] * n_terms
        else:
            terms = [
                Fraction(int(rng.integers(0, 2**62)), int(rng.integers(1, 2**62)))
                for _ in range(n_terms)
            ]
        rows.append(terms)
    hi = np.zeros((1, len(rows)))
    lo = np.zeros((1, len(rows)))
    nonzero = np.zeros((1, len(rows)), dtype=np.int64)
    for k in range(n_terms):
        h, low = np.array([[_two_parts(r[k]) for r in rows]]).transpose(2, 0, 1)
        hi, lo = _dd_add(hi, lo, h, low)
        nonzero += h != 0
    mean, unsure = _round_mean(hi, lo, np.full(len(rows), n_terms), nonzero)
    decided = 0
    for j, terms in enumerate(rows):
        exact = sum(terms, Fraction(0)) / n_terms
        if unsure[0, j]:
            c = float(exact)
            neighbours = [math.nextafter(c, -math.inf), c, math.nextafter(c, math.inf)]
            gap = min(abs(exact - (Fraction(a) + Fraction(b)) / 2) for a, b in pairwise(neighbours))
            assert gap <= Fraction(2) ** -40 * exact
        else:
            decided += 1
            assert mean[0, j] == float(exact)
    assert decided >= 200


def test_exact_integrated_cif_matches_a_rational_oracle():
    from fractions import Fraction

    from comprisk._estimators import integrated_cif_exact_leaves

    rng = np.random.default_rng(3)
    for _ in range(200):
        n_times = int(rng.integers(1, 9))
        grid = np.sort(rng.choice(rng.random(20) * 10, n_times, replace=False))
        per_time = rng.integers(0, 4, size=n_times)
        events = np.zeros((2, n_times), dtype=np.int64)
        for j, m in enumerate(per_time):
            events[:, j] = np.bincount(rng.integers(0, 3, m), minlength=3)[1:]
        at_risk = np.cumsum((per_time + rng.integers(0, 2, n_times))[::-1])[::-1]
        surv, cif = Fraction(1), [Fraction(0), Fraction(0)]
        curve = []
        for j in range(n_times):
            n, d = int(at_risk[j]), int(events[:, j].sum())
            if n:
                cif = [c + surv * int(events[k, j]) / n for k, c in enumerate(cif)]
                surv *= Fraction(n - d, n)
            curve.append(cif)
        if n_times == 1:
            want = curve[0]
        else:
            want = [
                sum(
                    curve[q][k] * (Fraction(grid[q + 1]) - Fraction(grid[q]))
                    for q in range(n_times - 1)
                )
                for k in range(2)
            ]
        got = integrated_cif_exact_leaves(events[None], at_risk[None], grid)[0]
        assert got.tolist() == [float(w) for w in want]


@pytest.mark.parametrize("mode", ["reference", "default"])
def test_out_of_bag_data_changed_after_the_fit_are_refused(mode):
    # comprisk 0.12.0 kept the caller's array for out-of-bag scoring, so
    # setting it to NaN after the fit reached the forest and its files.
    X = np.array([[-2.0]] * 5 + [[5.0]] * 5)
    t, e = [2] * 5 + [5] * 5, [1] * 5 + [2] * 5
    f = cr.CompetingRiskForest(
        mode=mode, n_estimators=1, sampsize=0.6, n_jobs=1, random_state=11, max_depth=1
    ).fit(X, t, e)
    X[:] = np.nan
    assert np.isfinite(f.predict_oob_risk()).any()
    f._X_train_oob_[0, 0] = np.nan  # what a 0.12.0 file holds
    f = pickle.loads(pickle.dumps(f))
    with pytest.raises(ValueError, match="changed after the fit"):
        f.predict_oob_risk()
    with pytest.raises(ValueError, match="changed after the fit"):
        f.oob_score()
    with pytest.raises(ValueError, match="changed after the fit"):
        f.compute_importance(n_jobs=1)


@pytest.mark.parametrize("scale", [1.0, 2.0**-950, 2.0**-1000, 2.0**900])
@pytest.mark.parametrize("mode", ["default", "reference"])
def test_integrated_risk_at_extreme_time_units_under_strict_errstate(mode, scale):
    x = np.array([[2.0], [2.0], [6.0], [6.0], [6.0]])
    f = forest(mode, max_depth=1, min_samples_split=10).fit(
        x, np.array([2, 2, 4, 2, 5]) * scale, [1, 1, 2, 2, 0]
    )
    end = 5 if mode == "reference" else 4  # last time of the grid
    with np.errstate(all="raise"):
        risk = f.predict_risk(x)
    # One leaf: cause 1 has a cumulative incidence of 2/5 from time 2 on.
    np.testing.assert_array_equal(risk, float(Fraction(2 * (end - 2), 5) * Fraction(scale)))
