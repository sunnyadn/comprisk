"""Risk sets (RiskSetContext) checked against direct per-risk-set computations,
with each data set's own Kaplan-Meier censoring weights (all data or a fold)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from comprisk import FineGrayRegression, PenalizedFineGrayRegression
from comprisk._risk_sets import RiskSetContext, _risk_set_members
from tests._fg_data import ipcw

# ---------------------------------------------------------------------------
# Direct computations, one risk set at a time
# ---------------------------------------------------------------------------


def _km_left(time, event, cg, k, t):
    """``G_k(t-)``: product-limit censoring survival of stratum ``k`` over the
    times before ``t``; 0 past the stratum's last observed time."""
    m = cg == k
    if t > time[m].max():
        return 0.0
    g = 1.0
    for u in np.unique(time[m & (event == 0)]):
        if u < t:
            g *= 1.0 - np.sum(m & (time == u) & (event == 0)) / np.sum(m & (time >= u))
    return g


def _weights(time, event, cg, t):
    """Each subject's weight in the risk set of a target event at ``t``."""
    w = (time >= t).astype(float)
    for i in np.flatnonzero((event != 0) & (event != 1) & (time < t)):
        gi = _km_left(time, event, cg, cg[i], time[i])
        w[i] = _km_left(time, event, cg, cg[i], t) / gi if gi > 0 else 0.0
    return w


def _direct(beta, x, time, event, cg):
    """Log partial likelihood, score, information and the score residuals with
    the weights held fixed (``eta_i`` of Fine & Gray 1999), by risk set."""
    n, p = x.shape
    eta = x @ beta
    loglik, score, info = 0.0, np.zeros(p), np.zeros((p, p))
    resid = np.zeros((n, p))
    for i in np.flatnonzero(event == 1):
        w = _weights(time, event, cg, time[i]) * np.exp(eta)
        s0 = w.sum()
        xbar = w @ x / s0
        loglik += eta[i] - np.log(s0)
        score += x[i] - xbar
        d = x - xbar
        info += (d * w[:, None]).T @ d / s0
        resid[i] += x[i] - xbar
        resid -= (w / s0)[:, None] * d
    return loglik, score, info, resid


def _direct_fit(x, time, event, cg):
    """Newton's method on the direct partial likelihood."""
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        _, score, info, _ = _direct(beta, x, time, event, cg)
        step = np.linalg.solve(info, score)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-13:
            break
    _, _, info, resid = _direct(beta, x, time, event, cg)
    inv = np.linalg.inv(info)
    return beta, np.sqrt(np.diag(inv)), np.sqrt(np.diag(inv @ resid.T @ resid @ inv))


# ---------------------------------------------------------------------------
# Membership needs the strata and G
# ---------------------------------------------------------------------------


def test_membership_requires_strata_and_censoring_weights():
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([2, 1, 0])
    cg, et, g_e, g_s = ipcw(time, event)
    with pytest.raises(TypeError):
        _risk_set_members(time, event, 1, et)  # no strata, no G
    with pytest.raises(TypeError):
        _risk_set_members(time, event, 1, et, cg)  # no G
    with pytest.raises(TypeError):
        RiskSetContext.build(time, event, cg, 1, et, g_e, g_s)  # X (or None) not given
    ctx = RiskSetContext.build(time, event, cg, 1, et, g_e, g_s, X=None)
    assert ctx.members.tolist() == [True, True, True] and ctx.centre is None


# ---------------------------------------------------------------------------
# Control example: one early competing-event subject
# ---------------------------------------------------------------------------

# Subject 0 has a competing event at t = 1, before every target event.
_X_REST = np.array([0.5, -1.0, 1.2, 0.0, -0.4, 0.9, -1.5, 0.3, 1.0, -0.2, 0.7, -0.8, 0.1, -0.6])
_T_REST = np.arange(2.0, 16.0)
_E_UNCENSORED = np.array([1, 2, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 2, 1])
_E_CENSORED = np.array([1, 0, 1, 2, 1, 0, 1, 2, 0, 1, 1, 0, 2, 1])


def _control(x0, events, own_stratum):
    """The data with subject 0 at covariate ``x0``. In its own censoring
    stratum, which ends at t = 1, it has zero weight at every target event;
    in the stratum of everyone else it keeps a positive weight."""
    x = np.r_[x0, _X_REST][:, None]
    time = np.r_[1.0, _T_REST]
    event = np.r_[2, events]
    cg = np.r_[1 if own_stratum else 0, np.zeros(len(_T_REST), dtype=int)]
    return x, time, event, cg


def _robust(x, time, event, cg):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return FineGrayRegression(robust_se=True, gtol=1e-12, max_iter=100).fit(
            x, time, event, cengroup=cg
        )


@pytest.mark.parametrize("events", [_E_UNCENSORED, _E_CENSORED], ids=["uncensored", "censored"])
def test_a_zero_weight_subject_does_not_move_the_robust_se(events):
    """Zero weight: its covariate (0 or 4) changes nothing, and the fit is the
    fit without it. Positive weight: the same change moves the robust SE."""
    zero = [_robust(*_control(v, events, own_stratum=True)) for v in (0.0, 4.0)]
    pos = [_robust(*_control(v, events, own_stratum=False)) for v in (0.0, 4.0)]
    x, time, event, cg = _control(0.0, events, own_stratum=True)
    without = _robust(x[1:], time[1:], event[1:], cg[1:])
    for m in zero:
        np.testing.assert_allclose(m.coef_, without.coef_, rtol=1e-12)
        np.testing.assert_allclose(m.se_, without.se_, rtol=1e-10)
        assert m.log_likelihood_ == pytest.approx(without.log_likelihood_, rel=1e-13)
    np.testing.assert_allclose(zero[1].se_, zero[0].se_, rtol=1e-10)
    np.testing.assert_allclose(zero[1].coef_, zero[0].coef_, rtol=1e-12)
    assert abs(pos[1].se_[0] - pos[0].se_[0]) > 0.02 * pos[0].se_[0]
    assert abs(pos[1].coef_[0] - pos[0].coef_[0]) > 0.02


@pytest.mark.parametrize("own_stratum", [True, False], ids=["zero_weight", "positive_weight"])
@pytest.mark.parametrize("x0", [0.0, 4.0])
def test_control_fit_matches_a_direct_per_risk_set_computation(x0, own_stratum):
    """Without censoring the censoring-weight term of the robust variance is 0,
    so the coefficient, model SE and robust SE follow from the risk sets alone."""
    x, time, event, cg = _control(x0, _E_UNCENSORED, own_stratum)
    beta, se, robust = _direct_fit(x, time, event, cg)
    m = _robust(x, time, event, cg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = FineGrayRegression(gtol=1e-12, max_iter=100).fit(x, time, event, cengroup=cg)
    np.testing.assert_allclose(m.coef_, beta, rtol=1e-10)
    np.testing.assert_allclose(model.se_, se, rtol=1e-10)
    np.testing.assert_allclose(m.se_, robust, rtol=1e-10)
    assert m.log_likelihood_ == pytest.approx(_direct(beta, x, time, event, cg)[0], rel=1e-12)


# ---------------------------------------------------------------------------
# Cross-validation: each training fold has its own weights and members
# ---------------------------------------------------------------------------

_CV, _CV_SEED = 3, 0
_LAMBDAS = [0.02]


def _fold_of(n, k=_CV, seed=_CV_SEED):
    """The fold of each row (the recipe of PenalizedFineGrayRegression._cross_validate)."""
    fold_of = np.tile(np.arange(k), n // k + 1)[:n]
    np.random.default_rng(seed).shuffle(fold_of)
    return fold_of


def _fold_data():
    """Stratum 1: early competing subject ``c`` and ``f``, followed past every
    target event. ``c`` has weight 1 in all the data, 0 in the training part
    of ``f``'s fold (stratum 1 ends at t = 1 there)."""
    rng = np.random.default_rng(11)
    n = 45
    fold_of = _fold_of(n)
    f = int(np.flatnonzero(fold_of == 0)[0])
    c = int(np.flatnonzero(fold_of == 1)[0])
    x = rng.normal(size=(n, 2)).round(2)
    time = rng.permutation(np.arange(2.0, n + 2.0))
    event = rng.choice([0, 1, 1, 2], n)
    cg = np.zeros(n, dtype=int)
    x[c] = [5.0, -5.0]
    time[c], event[c], cg[c] = 1.0, 2, 1
    time[f], event[f], cg[f] = 30.0 + n, 0, 1
    return x, time, event, cg, fold_of, c, f


def _direct_loglik(beta, x, time, event, cg):
    return _direct(beta, x, time, event, cg)[0]


def test_each_training_fold_estimates_its_own_weights_and_members():
    x, time, event, cg, fold_of, c, f = _fold_data()
    train = fold_of != fold_of[f]
    # c enters every risk set of all the data, and none of the training part.
    w_full = [_weights(time, event, cg, t)[c] for t in np.unique(time[event == 1])]
    w_train = [
        _weights(time[train], event[train], cg[train], t)[np.flatnonzero(train) == c][0]
        for t in np.unique(time[train & (event == 1)])
    ]
    assert min(w_full) == 1.0 and max(w_train) == 0.0
    est = PenalizedFineGrayRegression(
        penalty="ridge", lambdas=_LAMBDAS, standardize=False, tol=1e-12, max_iter=5000
    )
    full = est._path(x, time, event, cg)["ctx"]
    fold = est._path(x[train], time[train], event[train], cg[train])["ctx"]
    assert full.members[c] and not fold.members[np.flatnonzero(train) == c][0]
    np.testing.assert_array_equal(
        fold.members,
        _risk_set_members(time[train], event[train], 1, fold.event_times, fold.cg_index, fold.g_e),
    )
    assert not np.array_equal(fold.members, full.members[train])


def test_cv_scores_each_training_part_with_its_own_context(monkeypatch):
    """The context the CV scores a training part with has that part's members
    and censoring weights, not those of all the data."""
    import comprisk.penalized_fine_gray as pfg

    x, time, event, cg, fold_of, c, f = _fold_data()
    seen = []
    plain = pfg._psh_working
    monkeypatch.setattr(pfg, "_psh_working", lambda eta, ctx: seen.append(ctx) or plain(eta, ctx))
    pfg.PenalizedFineGrayRegression(
        penalty="ridge", lambdas=_LAMBDAS, standardize=False, cv=_CV, cv_random_state=_CV_SEED
    ).fit(x, time, event, cengroup=cg)
    train = fold_of != fold_of[f]
    scored = [ctx for ctx in seen if ctx.n == train.sum() and np.array_equal(ctx.time, time[train])]
    assert scored
    _, et, g_e, _ = ipcw(time[train], event[train], cg[train])
    direct = _risk_set_members(time[train], event[train], 1, et, cg[train], g_e)
    assert not direct[np.flatnonzero(train) == c][0]
    for ctx in scored:
        np.testing.assert_array_equal(ctx.members, direct)
        np.testing.assert_array_equal(ctx.g_e, g_e)


def test_cv_deviance_matches_a_direct_per_fold_computation():
    """Fold k scores b_{-k} by l(b_{-k}) - l_{-k}(b_{-k}), each data set with its
    own censoring weights; the full data's weights in the training part would
    give a deviance this detects."""
    x, time, event, cg, fold_of, _, _ = _fold_data()
    kw = dict(penalty="ridge", lambdas=_LAMBDAS, standardize=False, tol=1e-12, max_iter=5000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = PenalizedFineGrayRegression(cv=_CV, cv_random_state=_CV_SEED, **kw).fit(
            x, time, event, cengroup=cg
        )
    dev, dev_full_weights = [], []
    for k in range(_CV):
        tr = fold_of != k
        b = PenalizedFineGrayRegression(**kw).fit(x[tr], time[tr], event[tr], cengroup=cg[tr])
        b = b.coef_
        full = _direct_loglik(b, x, time, event, cg)
        dev.append(-2.0 * (full - _direct_loglik(b, x[tr], time[tr], event[tr], cg[tr])))
        # the training part's risk sets with the weights of all the data
        lt = 0.0
        for i in np.flatnonzero(tr & (event == 1)):
            w = (_weights(time, event, cg, time[i]) * np.exp(x @ b))[tr]
            lt += x[i] @ b - np.log(w.sum())
        dev_full_weights.append(-2.0 * (full - lt))
    dev, dev_full_weights = np.array(dev), np.array(dev_full_weights)
    np.testing.assert_allclose(m.cv_deviance_, [dev.sum()], rtol=1e-9)
    np.testing.assert_allclose(m.cv_deviance_se_, [np.sqrt(_CV) * dev.std(ddof=1)], rtol=1e-7)
    assert abs(dev_full_weights.sum() - dev.sum()) > 1e-6 * abs(dev.sum())


def test_context_and_its_index_form_no_reference_cycle():
    # The cached index must not refer back to the context that caches it, or a
    # dropped fit is freed only by the cyclic collector (memory grows across
    # repeated fits and folds until a collection runs).
    import gc
    import weakref

    from comprisk._risk_sets import RiskSetContext

    rng = np.random.default_rng(3)
    n = 50
    time = rng.exponential(1.0, n)
    event = rng.choice([0, 1, 2], n)
    event_times = np.unique(time[event == 1])
    g_e = np.ones((event_times.size, 1))
    g_s = np.ones(n)
    ctx = RiskSetContext.build(
        time, event, np.zeros(n, dtype=np.intp), 1, event_times, g_e, g_s, X=None
    )
    _ = ctx.along
    ref = weakref.ref(ctx)
    gc.disable()
    try:
        del ctx
        assert ref() is None
    finally:
        gc.enable()
