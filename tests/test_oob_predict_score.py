"""Public API tests for forest.predict_oob_risk() and forest.oob_score()."""

from __future__ import annotations

import numpy as np
import pytest

from comprisk import CompetingRiskForest
from comprisk.metrics import concordance_index_cr


def _toy(n=200, p=4, seed=0, n_causes=2):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, p)
    time = rng.uniform(0.1, 10, n)
    event = rng.randint(0, n_causes + 1, n).astype(np.int64)
    return X, time, event


def _fit(n=200, p=4, n_estimators=20, samptype="swr", sampsize=None, seed=0):
    X, time, event = _toy(n=n, p=p, seed=seed)
    forest = CompetingRiskForest(
        n_estimators=n_estimators,
        max_depth=4,
        min_samples_leaf=10,
        samptype=samptype,
        sampsize=sampsize,
        random_state=seed,
        n_jobs=1,
    )
    forest.fit(X, time, event)
    return forest, X, time, event


def test_predict_oob_risk_shape_and_dtype():
    forest, X, _time, _event = _fit()
    risk = forest.predict_oob_risk(cause=1)
    assert risk.shape == (X.shape[0],)
    assert risk.dtype == np.float64
    finite = np.isfinite(risk)
    # All training rows should be OOB for at least one tree at n_estimators=20,
    # so every entry is finite.
    assert finite.all(), f"non-finite OOB risks: {(~finite).sum()} rows"


def test_predict_oob_risk_requires_oob():
    forest, _X, _time, _event = _fit(samptype="swor", sampsize=1.0)
    with pytest.raises(ValueError, match="out-of-bag rows"):
        forest.predict_oob_risk(cause=1)


def test_predict_oob_risk_cause_validation():
    forest, _X, _time, _event = _fit()
    n_causes = forest.n_causes_
    with pytest.raises(ValueError, match="cause"):
        forest.predict_oob_risk(cause=0)
    with pytest.raises(ValueError, match="cause"):
        forest.predict_oob_risk(cause=n_causes + 1)


def test_oob_score_matches_external_concordance():
    """oob_score(cause=k) == concordance_index_cr(event, time, predict_oob_risk(k))."""
    forest, _X, time, event = _fit(seed=2)
    for cause in range(1, forest.n_causes_ + 1):
        risk = forest.predict_oob_risk(cause=cause)
        expected = concordance_index_cr(event, time, risk, cause=cause)
        actual = forest.oob_score(cause=cause)
        assert actual == pytest.approx(expected, rel=0, abs=1e-12)


def test_oob_score_uses_only_rows_with_an_oob_prediction():
    """With few trees some rows are in-bag in every tree. They have no OOB
    prediction (NaN), and oob_score must not count them as risk 0."""
    from comprisk.metrics import concordance_index_cr

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    time = rng.exponential(1.0, 200) + 0.1
    event = rng.integers(0, 3, 200)
    forest = CompetingRiskForest(n_estimators=3, samptype="swr", random_state=0).fit(X, time, event)
    risk = forest.predict_oob_risk(cause=1)
    never_oob = np.isnan(risk)
    assert never_oob.any()
    ok = ~never_oob
    expected = concordance_index_cr(event[ok], time[ok], risk[ok], cause=1)
    assert forest.oob_score(cause=1) == pytest.approx(expected, abs=1e-12)


def test_oob_score_defaults_to_the_forests_cause():
    forest, *_ = _fit()
    forest.set_params(cause=2)  # scoring only reads it
    assert forest.oob_score() == forest.oob_score(cause=2)
    assert forest.oob_score() != forest.oob_score(cause=1)
