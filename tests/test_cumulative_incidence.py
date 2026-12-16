"""Tests for ``comprisk.CumulativeIncidence`` (cmprsk::cuminc parity)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from comprisk import CumulativeIncidence
from comprisk.cumulative_incidence import _cif_interval

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_cuminc_fixture(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES_DIR / f"cuminc_{name}_fit.csv")


def test_cuminc_synth_matches_cmprsk_grouped():
    """Two-group synthetic dataset; CIF + variance bit-identical to cmprsk."""
    df = pd.read_csv(FIXTURES_DIR / "cuminc_synth_data.csv")
    expected = _load_cuminc_fixture("synth")

    ci = CumulativeIncidence().fit(
        time=df["time"].to_numpy(),
        event=df["event"].to_numpy(),
        group=df["group"].to_numpy(),
    )
    est, var = ci.timepoints([0.5, 1.0, 2.0])
    keys = ci._timepoints_keys_

    for i, (g, c) in enumerate(keys):
        ek = f"{g} {c}"
        rows = expected[expected.curve == ek].sort_values("t")
        np.testing.assert_allclose(est[i], rows["est"].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(var[i], rows["var"].to_numpy(), atol=1e-9)


def test_cuminc_follic_matches_cmprsk_no_groups():
    df = pd.read_csv(FIXTURES_DIR / "cmprsk_follic_data.csv")
    expected = _load_cuminc_fixture("follic")

    ci = CumulativeIncidence().fit(
        time=df["time"].to_numpy(),
        event=df["status"].to_numpy(),
    )
    est, var = ci.timepoints([2.0, 5.0, 10.0])
    keys = ci._timepoints_keys_

    for i, (_g, c) in enumerate(keys):
        # cmprsk labels single-group output as "1 {cause}"
        ek = f"1 {c}"
        rows = expected[expected.curve == ek].sort_values("t")
        np.testing.assert_allclose(est[i], rows["est"].to_numpy(), atol=1e-9)
        np.testing.assert_allclose(var[i], rows["var"].to_numpy(), atol=1e-9)


def test_cif_monotone_nondecreasing():
    rng = np.random.default_rng(0)
    n = 200
    time = rng.exponential(1.0, size=n)
    event = rng.choice([0, 1, 2], size=n, p=[0.4, 0.4, 0.2])
    ci = CumulativeIncidence().fit(time=time, event=event)
    for curve in ci.curves_.values():
        assert np.all(np.diff(curve.cif) >= -1e-12)
        assert np.all(curve.cif >= 0) and np.all(curve.cif <= 1)


def test_evaluate_outside_range():
    rng = np.random.default_rng(0)
    time = rng.exponential(1.0, size=100)
    event = rng.choice([0, 1], size=100)
    ci = CumulativeIncidence().fit(time=time, event=event)
    curve = next(iter(ci.curves_.values()))
    cif, var = curve.evaluate(np.asarray([-1.0, curve.last_time, 1e9]))
    assert cif[0] == 0 and var[0] == 0  # below first event
    assert cif[1] == curve.cif[-1]  # at the last observed time: last jump value
    assert np.isnan(cif[2]) and np.isnan(var[2])  # beyond follow-up, as cmprsk


def test_restricted_cause_codes_matches_full_fit_repro():
    """SUN-71: restricting ``cause_codes`` must not drop competing events
    from the at-risk dynamics. The cause-1 CIF here is exactly 2/13."""
    time = np.array(
        [533, 708, 877, 1212, 1328, 1434, 1639, 1783, 2332, 2403, 3468, 3707, 4079],
        dtype=float,
    )
    event = np.array([2, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1])

    restricted = CumulativeIncidence(cause_codes=[1]).fit(time=time, event=event)
    full = CumulativeIncidence().fit(time=time, event=event)

    t = np.array([1825.0])
    r_cif, r_var = restricted.curves_[(None, 1)].evaluate(t)
    f_cif, f_var = full.curves_[(None, 1)].evaluate(t)
    np.testing.assert_allclose(r_cif, f_cif, atol=1e-12)
    np.testing.assert_allclose(r_var, f_var, atol=1e-12)
    np.testing.assert_allclose(r_cif, [2.0 / 13.0], atol=1e-12)


def test_restricted_cause_codes_matches_full_fit_random():
    """SUN-71: point estimate *and* variance under ``cause_codes=[k]`` agree
    with reading cause ``k`` off an all-cause fit, on noisier data."""
    rng = np.random.default_rng(7)
    n = 300
    time = rng.exponential(2.0, size=n)
    event = rng.choice([0, 1, 2, 3], size=n, p=[0.3, 0.3, 0.25, 0.15])
    grid = np.array([0.5, 1.0, 2.0, 4.0])

    full = CumulativeIncidence().fit(time=time, event=event)
    for k in (1, 2, 3):
        restricted = CumulativeIncidence(cause_codes=[k]).fit(time=time, event=event)
        r_cif, r_var = restricted.curves_[(None, k)].evaluate(grid)
        f_cif, f_var = full.curves_[(None, k)].evaluate(grid)
        np.testing.assert_allclose(r_cif, f_cif, atol=1e-12)
        np.testing.assert_allclose(r_var, f_var, atol=1e-12)


def test_restricted_cause_not_present_is_empty():
    """A requested cause with no events in the data yields an empty curve."""
    time = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    event = np.array([1, 0, 2, 1])
    ci = CumulativeIncidence(cause_codes=[3]).fit(time=time, event=event)
    curve = ci.curves_[(None, 3)]
    assert curve.times.size == 0 and curve.cif.size == 0


def test_restricted_cause_codes_grouped_matches_full():
    """SUN-71 with stratification: per-(group, cause) agreement holds."""
    rng = np.random.default_rng(11)
    n = 240
    time = rng.exponential(1.5, size=n)
    event = rng.choice([0, 1, 2], size=n, p=[0.4, 0.35, 0.25])
    group = rng.choice(["a", "b"], size=n)
    grid = np.array([0.5, 1.0, 2.0])

    full = CumulativeIncidence().fit(time=time, event=event, group=group)
    restricted = CumulativeIncidence(cause_codes=[1]).fit(time=time, event=event, group=group)
    for g in ("a", "b"):
        r_cif, r_var = restricted.curves_[(g, 1)].evaluate(grid)
        f_cif, f_var = full.curves_[(g, 1)].evaluate(grid)
        np.testing.assert_allclose(r_cif, f_cif, atol=1e-12)
        np.testing.assert_allclose(r_var, f_var, atol=1e-12)


def _ci_fixture_data(dataset: str, group: str) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "follic":
        df = pd.read_csv(FIXTURES_DIR / "cmprsk_follic_data.csv")
        return df["time"].to_numpy(float), df["status"].to_numpy(int)
    if dataset == "synth":
        df = pd.read_csv(FIXTURES_DIR / "cuminc_synth_data.csv")
        df = df[df["group"] == group]
        return df["time"].to_numpy(float), df["event"].to_numpy(int)
    if dataset == "review_full":
        return np.repeat([1.0, 2.0], [50, 50]), np.repeat([1, 0], [50, 50])
    if dataset == "review_early":
        return np.repeat([0.5, 1.0, 2.0], [90, 5, 5]), np.repeat([0, 1, 0], [90, 5, 5])
    raise KeyError(dataset)


_CI_REF = pd.read_csv(FIXTURES_DIR / "cuminc_ci.csv", keep_default_na=False, na_values=["NA"])


@pytest.mark.parametrize(
    "row",
    _CI_REF.to_dict("records"),
    ids=lambda r: f"{r['dataset']}{r['group']}-c{r['cause']}-t{r['t']}",
)
def test_cif_interval_matches_tidycmprsk(row):
    """Default interval equals tidycmprsk::tidy(cuminc(...)) conf.low/conf.high
    (tests/cross_check_cuminc_ci.R); the conservative one equals the R qbeta
    limits in the same fixture."""
    time, event = _ci_fixture_data(row["dataset"], row["group"])
    t, cause = float(row["t"]), int(row["cause"])

    est, lo, hi = _cif_interval(time, event, t, cause=cause)
    if np.isnan(row["estimate"]):  # t beyond the last observed time
        assert np.isnan(est)
    else:
        assert est == pytest.approx(row["estimate"], abs=1e-9)
    if np.isnan(row["conf.low"]):
        assert np.isnan(lo) and np.isnan(hi)
    else:
        assert lo == pytest.approx(row["conf.low"], abs=1e-9)
        assert hi == pytest.approx(row["conf.high"], abs=1e-9)

    est_c, lo_c, hi_c = _cif_interval(time, event, t, cause=cause, method="conservative")
    np.testing.assert_equal(est_c, est)
    assert lo_c == pytest.approx(row["cons.low"], abs=1e-9)
    assert hi_c == pytest.approx(row["cons.high"], abs=1e-9)


def test_cif_interval_widens_under_early_censoring():
    """pyOpenSci review #340, item 1: the same 50% estimate with 90 of 100
    censored before any event has a much wider interval than with complete
    follow-up, under both methods."""
    full = _ci_fixture_data("review_full", "")
    early = _ci_fixture_data("review_early", "")
    for method in ("loglog", "conservative"):
        est_f, lo_f, hi_f = _cif_interval(*full, 1.5, method=method)
        est_e, lo_e, hi_e = _cif_interval(*early, 1.5, method=method)
        assert est_f == pytest.approx(0.5) and est_e == pytest.approx(0.5)
        assert hi_e - lo_e > 2.5 * (hi_f - lo_f)


def test_cif_interval_rejects_unknown_method():
    with pytest.raises(ValueError, match="method"):
        _cif_interval(np.ones(3), np.ones(3, dtype=int), 1.0, method="wilson")


@pytest.mark.parametrize("n", range(2, 12))
def test_cif_is_exactly_one_when_every_subject_has_the_target_event(n):
    """Target events on n distinct days: the running sum reaches 1 only up to
    rounding (cmprsk gives 1.0000000000000002 for n = 5 and 0.9999999999999999
    for n = 6). The estimate must be exactly 1, so the default interval is NaN
    rather than [0, 1] or a value above 1."""
    time, event = np.arange(1.0, n + 1), np.ones(n, dtype=int)
    est, lo, hi = _cif_interval(time, event, float(n))
    assert est == 1.0
    assert np.isnan(lo) and np.isnan(hi)
    # Censoring before the events does not change this.
    est, _, _ = _cif_interval(np.append(0.5, time), np.append(0, event), float(n))
    assert est == 1.0


def test_timepoints_is_nan_beyond_last_follow_up_like_cmprsk():
    """cmprsk::timepoints returns NA after the last observed time of a group."""
    time = np.array([1.0, 2.0, 3.0, 4.0, 2.0, 5.0])
    event = np.array([1, 2, 0, 1, 1, 0])
    group = np.array(["a", "a", "a", "a", "b", "b"])
    ci = CumulativeIncidence().fit(time=time, event=event, group=group)
    est, var = ci.timepoints([3.0, 4.5, 6.0])
    keys = ci._timepoints_keys_
    for i, (g, _c) in enumerate(keys):
        last = 4.0 if g == "a" else 5.0
        beyond = np.array([3.0, 4.5, 6.0]) > last
        assert np.all(np.isnan(est[i][beyond])) and np.all(np.isnan(var[i][beyond]))
        assert np.all(np.isfinite(est[i][~beyond]))


def test_variance_does_not_depend_on_how_competing_causes_are_split():
    """Six subjects, all followed to the end: four competing events at time 1,
    two target events at time 2. The cause-1 estimate is 1/3 whether the
    competing events carry one code or two, and so is its variance,
    p(1 - p)/(n - 1) = 2/45 (cmprsk::cuminc gives 0.0444444 for both codings).
    Each competing cause was tie-corrected on its own count, which gave 0.0889
    when they were split."""
    t = [1, 1, 1, 1, 2, 2]
    for e in ([2, 2, 3, 3, 1, 1], [2, 2, 2, 2, 1, 1]):
        cif, var = CumulativeIncidence([1]).fit(t, e).curves_[(None, 1)].evaluate([2.0])
        np.testing.assert_allclose(cif, [1 / 3], rtol=1e-15)
        np.testing.assert_allclose(var, [2 / 45], rtol=1e-14)


def test_variance_with_tied_competing_causes_matches_cmprsk():
    """Three causes, censoring and ties among the causes at every time.
    Reference: cmprsk 2.2-12, ``timepoints(cuminc(t, e), 1:5)$var``."""
    t = [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5]
    e = [1, 2, 2, 3, 0, 2, 3, 3, 1, 1, 0, 2, 3, 1, 0, 2]
    ref = {
        1: [0.0039062499999999991, 0.0079610020661157015, 0.0112425419547984452,
            0.0162880050651458795, 0.0162880050651458795],
        2: [0.0072916666666666685, 0.0107351928374655684, 0.0134141156462585023,
            0.0134141156462585023, 0.0201396428922809151],
    }  # fmt: skip
    fitted = CumulativeIncidence().fit(t, e)
    for k, want in ref.items():
        _, var = fitted.curves_[(None, k)].evaluate(np.arange(1.0, 6.0))
        np.testing.assert_allclose(var, want, rtol=1e-13)


@pytest.mark.parametrize("seed", range(5))
def test_splitting_a_competing_cause_leaves_the_target_unchanged(seed):
    rng = np.random.default_rng(seed)
    n = 60
    t = rng.integers(1, 6, n).astype(float)
    e = rng.choice([0, 1, 2], n, p=[0.2, 0.4, 0.4])
    split = e.copy()
    split[(e == 2) & (rng.random(n) < 0.5)] = 3
    grid = np.arange(1.0, 6.0)
    a = CumulativeIncidence([1]).fit(t, e).curves_[(None, 1)].evaluate(grid)
    b = CumulativeIncidence([1]).fit(t, split).curves_[(None, 1)].evaluate(grid)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1], rtol=1e-13)
