"""Invariants of the public prediction, scoring and archive interfaces."""

from io import BytesIO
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
        assert json.loads(src.read("meta.json"))["format_version"] == 2
        for name in src.namelist():
            if name != "arrays/state_baseline_log_cum_hazard.npy":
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
