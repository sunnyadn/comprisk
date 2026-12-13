"""The APIs deprecated in 0.11.0 were removed in 0.12.0 and must stay gone."""

from __future__ import annotations

import numpy as np
import pytest

import comprisk
from comprisk import metrics


def test_compute_uno_weights_is_gone():
    assert not hasattr(comprisk, "compute_uno_weights")
    assert not hasattr(metrics, "compute_uno_weights")


def _data():
    rng = np.random.default_rng(0)
    return rng.integers(0, 3, 50), rng.exponential(size=50), rng.normal(size=50)


def test_uno_cr_weights_argument_is_gone():
    e, t, r = _data()
    with pytest.raises(TypeError, match="weights"):
        comprisk.concordance_index_uno_cr(e, t, r, cause=1, weights=np.ones(50))


@pytest.mark.parametrize("kwarg", ["gmin", "ess_frac", "ess_min", "eps", "eps_keep"])
def test_ci_truncation_arguments_are_gone(kwarg):
    e, t, r = _data()
    with pytest.raises(TypeError, match=kwarg):
        comprisk.concordance_index_ci(e, t, r, cause=1, **{kwarg: 0.1})
    with pytest.raises(TypeError, match=kwarg):
        comprisk.concordance_index_delta_ci(e, t, r, -r, cause=1, **{kwarg: 0.1})
