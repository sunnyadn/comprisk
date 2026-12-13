"""Small Fine-Gray data sets and helpers shared by the regression tests."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from comprisk._risk_sets import RiskSetContext
from comprisk.fine_gray import _build_event_time_grid, _km_censoring_left_limit


def ipcw(time, event, cg=None):
    """``(cg, event_times, G at event times, G at subject times)`` for cause 1."""
    n = len(time)
    cg = np.zeros(n, dtype=np.int64) if cg is None else cg
    et = _build_event_time_grid(time, event, 1)
    g_e = _km_censoring_left_limit(time, event, cg, et)
    g_s = np.empty(n)
    for k in range(g_e.shape[1]):
        g_s[cg == k] = _km_censoring_left_limit(time, event, cg, time[cg == k])[:, k]
    return cg, et, g_e, g_s


def risk_sets(time, event, cg, et, g_e, g_s):
    """The :class:`RiskSetContext` of cause 1 (no design centred)."""
    return RiskSetContext.build(time, event, cg, 1, et, g_e, g_s, X=None)


def far_apart_data():
    """One subject with x = 2000 has the first target event and leaves; the next
    risk set (x in {0, 1}) is far below it. No censoring, competitors last."""
    x = np.r_[2000.0, np.ones(8), np.zeros(2), np.ones(2), np.zeros(8)]
    time = np.r_[1.0, np.full(10, 2.0), np.full(10, 3.0)]
    event = np.r_[np.ones(11, int), np.full(10, 2)]
    return x, time, event


def oracle_loglik(b, x, time, event):
    """Log partial likelihood by log-sum-exp over each risk set (no censoring)."""
    return sum(b * x[i] - logsumexp(b * x[time >= time[i]]) for i in np.flatnonzero(event == 1))


def separation_data():
    """x = 1 for four subjects who all have the target event, x = -1 for the rest."""
    x = np.r_[np.ones(4), -np.ones(8)]
    time = np.arange(1.0, 13.0)
    event = np.array([1, 1, 1, 1, 2, 0, 0, 2, 0, 2, 0, 2])
    return x, time, event


def two_group_data():
    """40 subjects: 20 target events at t = 1 (15 with x = 1, 5 with x = 0) and 20
    competing events at t = 2 (5 and 15). beta = log 3, and the CIF at t = 1 is
    1 - exp(-1/4) for x = 0 and 1 - exp(-3/4) for x = 1."""
    x = np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)]
    return x, np.repeat([1.0, 2.0], 20), np.repeat([1, 2], 20)


TWO_GROUP_CIF = -np.expm1(-np.array([0.25, 0.75]))  # 0.22119922, 0.52763345


def fg_and_ridge():
    """The unpenalized fit and a nearly unpenalized ridge fit, as used in the
    numerical-range tests."""
    from comprisk import FineGrayRegression, PenalizedFineGrayRegression

    return [
        FineGrayRegression(gtol=1e-8, max_iter=100),
        PenalizedFineGrayRegression(penalty="ridge", lambdas=[1e-4], standardize=False, tol=1e-9),
    ]


def dominant_subject_data(big):
    """21 subjects, one covariate, no competing events: subject 0 has a target
    event at t = 1 with x = big, ten target events at t = 2 (x: eight 1s, two
    0s), ten censored at t = 3 (two 1s, eight 0s). The maximum is beta = log 4
    with information 1.6 (SE 0.79056942)."""
    x = np.r_[big, [1.0] * 8 + [0.0] * 2, [1.0] * 2 + [0.0] * 8]
    time = np.r_[1.0, np.full(10, 2.0), np.full(10, 3.0)]
    event = np.r_[1, np.ones(10, dtype=int), np.zeros(10, dtype=int)]
    return x[:, None], time, event
