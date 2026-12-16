"""Tests for cause-specific concordance index."""

from pathlib import Path

import numpy as np
import pytest

from comprisk.metrics import concordance_index_cr, concordance_index_uno_cr


def test_perfect_ordering_returns_one():
    # All cause-1 events; risk is perfectly anti-correlated with time
    event = np.array([1, 1, 1, 1])
    time = np.array([1.0, 2.0, 3.0, 4.0])
    risk = np.array([4.0, 3.0, 2.0, 1.0])  # higher risk = earlier event
    assert concordance_index_cr(event, time, risk, cause=1) == 1.0


def test_perfect_anti_ordering_returns_zero():
    event = np.array([1, 1, 1, 1])
    time = np.array([1.0, 2.0, 3.0, 4.0])
    risk = np.array([1.0, 2.0, 3.0, 4.0])  # higher risk = later event (wrong)
    assert concordance_index_cr(event, time, risk, cause=1) == 0.0


def test_all_tied_returns_half():
    event = np.array([1, 1, 1, 1])
    time = np.array([1.0, 2.0, 3.0, 4.0])
    risk = np.array([0.5, 0.5, 0.5, 0.5])
    assert concordance_index_cr(event, time, risk, cause=1) == 0.5


def test_competing_event_before_index_time_is_a_comparator():
    """Wolbers et al. (2014): a subject with a competing event never has the
    event of interest, so it is compared with every case after it."""
    event = np.array([1, 0, 2])
    time = np.array([3.0, 5.0, 1.0])
    risk = np.array([0.5, 0.1, 0.9])
    # (0, 1): 3 < 5 and 0.5 > 0.1, concordant. (0, 2): competing at 1 <= 3 and
    # 0.5 < 0.9, discordant.
    assert concordance_index_cr(event, time, risk, cause=1) == 0.5


def test_random_risk_close_to_half():
    rng = np.random.default_rng(0)
    n = 500
    event = rng.integers(0, 3, n)  # {0, 1, 2}
    time = rng.uniform(0.5, 10.0, n)
    risk = rng.uniform(size=n)
    if not np.any(event == 1):
        event[0] = 1
    c = concordance_index_cr(event, time, risk, cause=1)
    assert 0.4 < c < 0.6


def test_cause_without_events_warns_whatever_the_numbering():
    """No events of the cause: 0.5 with a warning, for a code above the
    largest one and for one below it alike (pyOpenSci review #340)."""
    time = np.array([1.0, 2.0, 3.0, 4.0])
    risk = np.array([0.1, 0.2, 0.3, 0.4])
    for event, cause in ((np.array([1, 0, 1, 0]), 2), (np.array([2, 0, 2, 0]), 1)):
        with pytest.warns(RuntimeWarning, match=f"no events of cause {cause}"):
            assert concordance_index_cr(event, time, risk, cause=cause) == 0.5


@pytest.mark.parametrize("missing", ["time", "event"])
def test_missing_time_or_event_raises_as_everywhere_else(missing):
    """A NaN time or event code used to drop the row silently (the C-index of
    time [1, 2, nan, 4] was 0.0), while CumulativeIncidence.fit and gray_test
    raise. Every C-index entry point now validates them with check_time_event."""
    from comprisk import (
        CumulativeIncidence,
        concordance_index_ci,
        concordance_index_delta_ci,
        gray_test,
    )

    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1.0, 0.0, 1.0, 0.0])
    group = np.array([0, 0, 1, 1])
    risk = np.array([0.4, 0.3, 0.2, 0.1])
    if missing == "time":
        time[2] = np.nan
    else:
        event[2] = np.nan
    calls = [
        lambda: concordance_index_cr(event, time, risk),
        lambda: concordance_index_uno_cr(event, time, risk, cause=1),
        lambda: concordance_index_ci(event, time, risk),
        lambda: concordance_index_delta_ci(event, time, risk, risk[::-1]),
        lambda: CumulativeIncidence().fit(time, event),
        lambda: gray_test(time, event, group),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="finite"):
            call()
    # even where the estimate is NaN too (a row the C-index would drop)
    risk[2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        concordance_index_cr(event, time, risk)


def test_rows_with_missing_estimate_are_dropped():
    time = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    event = np.array([1, 0, 2, 1, 0])
    risk = np.array([0.9, 0.1, 0.5, 0.6, 0.2])
    full = concordance_index_uno_cr(event, time, risk, cause=1)
    with_nan = concordance_index_uno_cr(
        np.append(event, 1), np.append(time, 2.5), np.append(risk, np.nan), cause=1
    )
    assert with_nan == full


# ---- IPCW C-index: simple cases --------------------------------------------


@pytest.mark.parametrize(
    "risk, expected",
    [([4.0, 3.0, 2.0, 1.0], 1.0), ([1.0, 2.0, 3.0, 4.0], 0.0), ([0.5, 0.5, 0.5, 0.5], 0.5)],
    ids=["perfect", "anti", "all-tied"],
)
def test_concordance_index_uno_cr_simple_rankings(risk, expected):
    event = np.array([1, 1, 1, 1])
    time = np.array([1.0, 2.0, 3.0, 4.0])
    assert concordance_index_uno_cr(event, time, np.array(risk), cause=1) == expected


def test_concordance_index_uno_cr_no_events_returns_nan():
    event = np.array([2, 2, 0, 0])
    time = np.array([1.0, 2.0, 3.0, 4.0])
    risk = np.array([0.1, 0.2, 0.3, 0.4])
    with pytest.warns(RuntimeWarning, match="no events of cause 1"):
        assert np.isnan(concordance_index_uno_cr(event, time, risk, cause=1))


def test_concordance_index_uno_cr_single_row_returns_nan():
    assert np.isnan(concordance_index_uno_cr([1], [1.0], [0.5], cause=1))


# ---------------------------------------------------------------------------
# Wolbers et al. (2014) estimator: pec reference and one source for every path
# ---------------------------------------------------------------------------

_PEC_DATA = Path(__file__).parent / "fixtures" / "pec_cindex_data.csv"
_PEC_REF = Path(__file__).parent / "fixtures" / "pec_cindex.csv"


def _pec_rows():
    import pandas as pd

    data = pd.read_csv(_PEC_DATA)
    return data, pd.read_csv(_PEC_REF).to_dict("records")


@pytest.mark.parametrize(
    "row", _pec_rows()[1], ids=lambda r: f"{r['dataset']}-c{r['cause']}-t{r['tau']:.3g}"
)
def test_ipcw_cindex_matches_pec(row):
    """pec::cindex(cause=, cens.model="marginal") from tests/cross_check_pec_cindex.R,
    on continuous and tied times, tied scores, no censoring and heavy censoring."""
    data, _ = _pec_rows()
    d = data[data["dataset"] == row["dataset"]]
    args = (d["status"].to_numpy(), d["time"].to_numpy(), d["risk"].to_numpy())
    kwargs = dict(cause=int(row["cause"]), tau=float(row["tau"]))
    if np.isnan(row["C"]):
        # pec gives NaN when a case's censoring survival is 0; that case is left out here.
        with pytest.warns(RuntimeWarning, match="zero estimated censoring survival"):
            c = concordance_index_uno_cr(*args, **kwargs)
        assert np.isfinite(c)
    else:
        c = concordance_index_uno_cr(*args, **kwargs)
        assert c == pytest.approx(row["C"], abs=1e-12)


def test_cindex_invariant_to_relabelling_causes():
    """pyOpenSci review #340, reviewer 2: recoding events 1 -> 2 (and cause=1
    -> cause=2) changes nothing."""
    data, _ = _pec_rows()
    d = data[data["dataset"] == "heavy_censoring"]
    t, e, r = d["time"].to_numpy(), d["status"].to_numpy(), d["risk"].to_numpy()
    swapped = np.where(e == 1, 2, np.where(e == 2, 1, e))
    for fn in (
        lambda ev, c: concordance_index_cr(ev, t, r, cause=c),
        lambda ev, c: concordance_index_uno_cr(ev, t, r, cause=c),
    ):
        assert fn(e, 1) == pytest.approx(fn(swapped, 2), abs=1e-14)


def test_no_censoring_ipcw_equals_unweighted():
    """With nothing censored every weight is 1, so both estimators agree."""
    data, _ = _pec_rows()
    d = data[data["dataset"] == "no_censoring"]
    t, e, r = d["time"].to_numpy(), d["status"].to_numpy(), d["risk"].to_numpy()
    for cause in (1, 2):
        assert concordance_index_uno_cr(e, t, r, cause=cause) == pytest.approx(
            concordance_index_cr(e, t, r, cause=cause), abs=1e-14
        )


def test_crux_four_person_example():
    """Competing, case, competing, case; scores 0.5, 0.8, 0.9, 0.1: five usable
    pairs, two concordant (Wolbers 0.40)."""
    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.array([2, 1, 2, 1])
    r = np.array([0.5, 0.8, 0.9, 0.1])
    assert concordance_index_cr(e, t, r, cause=1) == pytest.approx(0.4)
    assert concordance_index_uno_cr(e, t, r, cause=1) == pytest.approx(0.4)


def test_case_with_zero_censoring_survival_is_left_out_with_a_warning():
    """A case at the time where everyone left is censored has an infinite
    weight: pec returns NaN, comprisk leaves the case out and says so."""
    time = np.array([1.0, 2.0, 3.0, 3.0, 3.0])
    event = np.array([1, 2, 1, 0, 0])
    risk = np.array([0.9, 0.2, 0.5, 0.1, 0.3])
    with pytest.warns(RuntimeWarning, match="zero estimated censoring survival"):
        c = concordance_index_uno_cr(event, time, risk, cause=1)
    assert np.isfinite(c)


def test_large_integer_cause_codes_are_not_merged():
    """Codes above 2**53 stay distinct (no float round trip; pyOpenSci review #340)."""
    time = np.arange(1.0, 7.0)
    event = np.array([1, 2, 1, 0, 2, 1], dtype=np.int64)
    risk = np.array([0.3, 0.9, 0.6, 0.8, 0.5, 0.2])
    big = np.where(event == 1, 2**53, np.where(event == 2, 2**53 + 1, 0)).astype(np.int64)
    for fn in (concordance_index_uno_cr, concordance_index_cr):
        assert fn(big, time, risk, cause=2**53) == pytest.approx(
            fn(event, time, risk, cause=1), abs=1e-15
        )


@pytest.mark.parametrize("cause", [0, -1])
@pytest.mark.parametrize("fn", [concordance_index_cr, concordance_index_uno_cr])
def test_cause_must_be_a_positive_event_code(fn, cause):
    """0 is censoring, so ``cause=0`` asked for the concordance of the
    censored subjects and returned a number (0.8333 on this example), where
    ``score_cr`` raises. Also with no rows (the empty shortcut)."""
    with pytest.raises(ValueError, match="cause must be a positive event code"):
        fn([0, 1, 1], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0], cause=cause)
    with pytest.raises(ValueError, match="cause must be a positive event code"):
        fn([], [], [], cause=cause)


def test_concordance_index_cr_checks_inputs_before_the_empty_shortcut():
    """No events returned 0.5 before time was checked, so a NaN time or a
    length mismatch with no event codes passed; an estimate of the wrong
    length or shape is an error too, also when it has no values."""
    with pytest.raises(ValueError, match="non-finite"):
        concordance_index_cr([], [np.nan], [0.1])
    with pytest.raises(ValueError, match="estimate must be 1-D"):
        concordance_index_cr([1, 0], [1.0, 2.0], [0.3])
    with pytest.raises(ValueError, match="estimate must be 1-D"):
        concordance_index_cr([], [], np.empty((2, 0)))
    assert concordance_index_cr([], [], []) == 0.5
