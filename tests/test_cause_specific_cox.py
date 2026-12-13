"""Tests for ``comprisk.CauseSpecificCox`` (R survival::coxph parity)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from comprisk import CauseSpecificCox
from tests._fg_data import dominant_subject_data

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _strip_prefix(s: str) -> str:
    return s.replace("X_mat", "")


@pytest.mark.parametrize(
    ("name", "cov_cols", "event_col"),
    [
        ("pbc", ["age", "edema", "bili", "albumin", "protime", "stage"], "event"),
        ("follic", ["age", "hgb", "clinstg", "ch"], "status"),
    ],
)
def test_csc_coef_matches_coxph_breslow(name, cov_cols, event_col):
    df = pd.read_csv(FIXTURES_DIR / f"cmprsk_{name}_data.csv")
    fit_df = pd.read_csv(FIXTURES_DIR / f"csc_{name}_fit.csv")
    coefs = fit_df[~fit_df.feature.str.startswith("__")].copy()
    coefs["feature"] = coefs["feature"].map(_strip_prefix)
    coefs = coefs.set_index("feature")

    X = df[cov_cols].to_numpy(dtype=float)
    time = df["time"].to_numpy(dtype=float)
    event = df[event_col].to_numpy(dtype=int)

    cs = CauseSpecificCox(cause=1).fit(X, time=time, event=event)
    expected = np.asarray([coefs.loc[c, "coef"] for c in cov_cols])
    assert np.allclose(cs.coef_, expected, atol=1e-6)
    expected_se = np.asarray([coefs.loc[c, "se"] for c in cov_cols])
    assert np.allclose(cs.se_, expected_se, atol=1e-6)
    cmprsk_ll = float(fit_df.loc[fit_df.feature == "__loglik__", "coef"].iloc[0])
    assert abs(cs.log_likelihood_ - cmprsk_ll) < 1e-6


def test_no_cause_events_raises():
    rng = np.random.default_rng(0)
    n = 100
    X = rng.normal(size=(n, 2))
    time = rng.exponential(1.0, size=n)
    event = rng.choice([0, 2], size=n, p=[0.6, 0.4])  # no cause-1
    with pytest.raises(ValueError, match="cause-1"):
        CauseSpecificCox(cause=1).fit(X, time=time, event=event)


def _early_censored_data(value):
    # Subject 0 is censored before every event, so it enters no risk set.
    rng = np.random.default_rng(0)
    n = 80
    x = rng.normal(size=n)
    time = rng.exponential(np.exp(-0.5 * x)) + 0.1
    event = rng.choice([1, 2], size=n, p=[0.6, 0.4])
    event[rng.random(n) < 0.2] = 0
    time[0], event[0], x[0] = 0.01, 0, value
    return x[:, None], time, event


@pytest.mark.parametrize("value", [2000.0, 3000.0, 1e4, 1e6])
def test_subject_outside_every_risk_set_does_not_change_the_fit(value):
    """The risk-set sums were offset by the largest linear predictor of all
    subjects, so a large covariate of a subject censored before every event
    underflowed them: coef 0.364 (2000) down to 0.0007 (1e6), converged False.
    They now share the Fine-Gray offset over risk-set members only."""
    reference = CauseSpecificCox().fit(*_early_censored_data(0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = CauseSpecificCox().fit(*_early_censored_data(value))
    assert m.converged_
    np.testing.assert_allclose(m.coef_, reference.coef_, rtol=1e-12)  # 0.8656481
    np.testing.assert_allclose(m.se_, reference.se_, rtol=1e-10)
    assert m.log_likelihood_ == pytest.approx(reference.log_likelihood_, rel=1e-12)


def test_risk_sets_far_apart_use_the_log_scale():
    """A subject at risk only up to the first event, with a linear predictor
    5000 above the rest, left the later risk sums at 0 with one offset. Checked
    against a direct log-sum-exp over each risk set."""
    from comprisk.cause_specific_cox import _cox_breslow_pl

    x, time, event = _early_censored_data(0.0)
    is_event = (event == 1).astype(np.int64)
    first = np.argmin(np.where(is_event == 1, time, np.inf))
    x[first] += 1e4
    beta = np.array([0.5])
    eta = x @ beta
    events = np.flatnonzero(is_event)
    expected = -sum(eta[i] - np.logaddexp.reduce(eta[time >= time[i]]) for i in events)
    nll, score, info = _cox_breslow_pl(beta, x, time, is_event)
    assert nll == pytest.approx(expected, rel=1e-12)
    assert np.all(np.isfinite(score)) and np.all(np.isfinite(info))


def test_separation_warns():
    """x = 1 exactly for the cause-1 events: the partial likelihood increases
    for ever, as coxph warns ("beta may be infinite"). The fit stops with a
    huge coefficient and standard error and converged_ True, now with a warning."""
    _, time, event = _early_censored_data(0.0)
    x = (event == 1).astype(float)[:, None]
    with pytest.warns(ConvergenceWarning, match="as under separation"):
        m = CauseSpecificCox().fit(x, time, event)
    assert m.coef_[0] > 10.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CauseSpecificCox().fit(*_early_censored_data(0.0))


def test_information_with_a_subject_that_dominates_its_risk_set():
    """Subject 0 dominates its risk set, so S2/S0 - xbar^2 cancelled: at log 4
    the information was 1.403 (x = 1e5, SE 6.8% high) and -2.76 (x = 3e5, fit
    not converged, SE 0), and the gradient 1e-6 to 7e-6. Risk-set moments are
    now centred per risk set."""
    from comprisk.cause_specific_cox import _cox_breslow_pl

    x, time, event = dominant_subject_data(3e5)
    _, score, info = _cox_breslow_pl(np.array([np.log(4.0)]), x, time, event)
    assert abs(score[0]) < 1e-9
    assert info[0, 0] == pytest.approx(1.6, rel=1e-12)
    for big in (1e5, 3e5):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = CauseSpecificCox().fit(*dominant_subject_data(big))
        assert m.converged_
        assert m.coef_[0] == pytest.approx(np.log(4.0), rel=1e-7)
        assert m.se_[0] == pytest.approx(0.79056942, rel=1e-7)
