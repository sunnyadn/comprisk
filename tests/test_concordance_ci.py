"""Tests for the influence-function concordance CI (concordance_index_ci /
concordance_index_delta_ci)."""

import numpy as np
import pytest

from comprisk import (
    ConcordanceCI,
    DeltaConcordanceCI,
    concordance_index_ci,
    concordance_index_delta_ci,
    concordance_index_uno_cr,
)


def _gen(n, seed, signal=1.2, grid=None):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=n)
    t1 = rng.exponential(1.0 / np.exp(signal * p))
    tc = rng.exponential(5.0, n)
    to = rng.exponential(2.0, n)
    t = np.minimum.reduce([t1, tc, to])
    e = np.where(t == t1, 1, np.where(t == to, 2, 0)).astype(int)
    if grid is not None:
        t = np.round(t / grid) * grid + grid
    return t, e, p


def test_point_estimate_matches_concordance_index_uno_cr():
    t, e, p = _gen(800, seed=1)
    res = concordance_index_ci(e, t, p, cause=1)
    c_ref = concordance_index_uno_cr(e, t, p, cause=1)
    assert res.estimate == pytest.approx(c_ref, abs=1e-12)
    assert isinstance(res, ConcordanceCI)


def test_ci_brackets_estimate_and_in_unit_interval():
    t, e, p = _gen(800, seed=2)
    res = concordance_index_ci(e, t, p, cause=1)
    assert res.ci_low < res.estimate < res.ci_high
    assert 0.0 <= res.ci_low < res.ci_high <= 1.0  # logit transform keeps it in [0,1]
    assert res.se > 0
    assert res.n == 800


def test_if_se_matches_bootstrap():
    """The IF standard error should agree with the nonparametric bootstrap to
    Monte-Carlo error; the bootstrap re-estimates the censoring weights."""
    t, e, p = _gen(700, seed=7)
    res = concordance_index_ci(e, t, p, cause=1)

    rng = np.random.default_rng(123)
    n, B = len(t), 1200
    boot = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        boot[b] = concordance_index_uno_cr(e[idx], t[idx], p[idx], cause=1)
    se_boot = np.nanstd(boot, ddof=1)
    assert res.se == pytest.approx(se_boot, rel=0.10)


def test_handles_tied_event_times():
    t, e, p = _gen(700, seed=11, grid=0.1)  # discrete -> many tied times
    res = concordance_index_ci(e, t, p, cause=1)
    c_ref = concordance_index_uno_cr(e, t, p, cause=1)
    assert res.estimate == pytest.approx(c_ref, abs=1e-12)
    assert np.isfinite(res.se) and res.se > 0


def test_transform_none_is_symmetric_wald():
    t, e, p = _gen(800, seed=3)
    res = concordance_index_ci(e, t, p, cause=1, transform="none")
    assert res.ci_low == pytest.approx(2 * res.estimate - res.ci_high, abs=1e-12)


def test_transform_invalid_raises():
    t, e, p = _gen(200, seed=4)
    with pytest.raises(ValueError, match="transform"):
        concordance_index_ci(e, t, p, cause=1, transform="probit")


def test_confidence_level_widens_interval():
    t, e, p = _gen(800, seed=5)
    w90 = concordance_index_ci(e, t, p, cause=1, confidence_level=0.90)
    w99 = concordance_index_ci(e, t, p, cause=1, confidence_level=0.99)
    assert (w99.ci_high - w99.ci_low) > (w90.ci_high - w90.ci_low)


def test_tau_truncation_changes_result():
    t, e, p = _gen(800, seed=6)
    full = concordance_index_ci(e, t, p, cause=1)
    trunc = concordance_index_ci(e, t, p, cause=1, tau=float(np.quantile(t, 0.7)))
    assert trunc.estimate != full.estimate
    assert trunc.n == full.n  # n reports all subjects; truncation acts via weights


def test_delta_identical_models_is_zero():
    t, e, p = _gen(600, seed=8)
    d = concordance_index_delta_ci(e, t, p, p, cause=1)
    assert isinstance(d, DeltaConcordanceCI)
    assert d.estimate == pytest.approx(0.0, abs=1e-12)
    assert d.se == pytest.approx(0.0, abs=1e-12)
    assert d.pvalue == pytest.approx(1.0)


def test_delta_better_model_is_positive_and_significant():
    t, e, p = _gen(1500, seed=9, signal=1.5)
    noise = np.random.default_rng(0).normal(size=len(p))
    d = concordance_index_delta_ci(e, t, p, noise, cause=1)  # signal vs pure noise
    assert d.estimate > 0
    assert d.ci_low > 0  # CI excludes 0
    assert d.pvalue < 0.001


def test_delta_paired_se_below_unpaired():
    """Paired delta SE should be <= sqrt(se_a^2+se_b^2) (positive covariance)."""
    t, e, p = _gen(1000, seed=10, signal=1.2)
    pb = p + np.random.default_rng(1).normal(scale=0.3, size=len(p))  # correlated
    a = concordance_index_ci(e, t, p, cause=1, transform="none")
    b = concordance_index_ci(e, t, pb, cause=1, transform="none")
    d = concordance_index_delta_ci(e, t, p, pb, cause=1)
    assert d.se < np.hypot(a.se, b.se)


def test_no_events_of_cause_returns_nan():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.array([0, 2, 0, 2])  # no cause-1 events
    p = np.array([0.1, 0.2, 0.3, 0.4])
    res = concordance_index_ci(e, t, p, cause=1)
    assert np.isnan(res.estimate)
    assert np.isnan(res.se)


# ---------------------------------------------------------------------------
# Validation of the influence function (pyOpenSci review #340, round 2)
# ---------------------------------------------------------------------------


def _weighted_cindex(t, e, r, cause, tau, w):
    """Pair-by-pair Wolbers C with subject weights ``w``: a weighted censoring
    Kaplan-Meier (events first) and pair weights ``w_i w_j W_ij``."""
    G, Gm, s = {}, {}, 1.0
    for u in np.unique(t):
        Gm[u] = s
        risk = w[t >= u].sum() - w[(t == u) & (e != 0)].sum()
        c = w[(t == u) & (e == 0)].sum()
        if c > 0:
            s = s * (1 - c / risk) if risk > 0 else 0.0
        G[u] = s
    num = den = 0.0
    for i in range(t.size):
        if e[i] != cause or (tau is not None and t[i] > tau) or Gm[t[i]] * G[t[i]] <= 0:
            continue
        for j in range(t.size):
            if j == i:
                continue
            if t[j] > t[i] or (t[j] == t[i] and e[j] == 0):
                W = 1 / (Gm[t[i]] * G[t[i]])
            elif e[j] != 0 and e[j] != cause and t[j] <= t[i]:
                W = 1 / (Gm[t[i]] * Gm[t[j]])
            else:
                continue
            q = 1.0 if r[i] > r[j] else (0.5 if r[i] == r[j] else 0.0)
            num += w[i] * w[j] * W * q
            den += w[i] * w[j] * W
    return num / den


def _empirical_influence(t, e, r, cause, tau=None, h=1e-6):
    """phi_k = n dC/dw_k at w = 1, by central differences: the influence of
    each subject on the estimator itself, censoring weights re-estimated."""
    n = t.size

    def c(w):
        return _weighted_cindex(t, e, r, cause, tau, w)

    phi = np.zeros(n)
    for k in range(n):
        wp, wm = np.ones(n), np.ones(n)
        wp[k] += h
        wm[k] -= h
        phi[k] = n * (c(wp) - c(wm)) / (2 * h)
    return c(np.ones(n)), phi


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("cause", [1, 2])
def test_influence_is_the_derivative_of_the_estimator(tied, cause):
    """The influence function equals the derivative of the full estimator,
    Kaplan-Meier re-estimation included, with respect to each subject's weight.
    Tied censoring times exercise the exact 1 / (r_c - d_cens) step."""
    from comprisk.metrics import _wolbers_influence

    t, e, p = _gen(60, seed=21, grid=0.25 if tied else None)
    p = np.round(p, 1) if tied else p
    tau = float(np.quantile(t, 0.8))  # keep every case's censoring survival above 0
    C0, phi0 = _empirical_influence(t, e, p, cause, tau)
    C1, phi1 = _wolbers_influence(t, e, p, cause, tau=tau)
    assert pytest.approx(C0, abs=1e-12) == C1
    np.testing.assert_allclose(phi1, phi0, atol=1e-6)


def test_tied_censoring_standard_error():
    """Five people censored at the same time (pyOpenSci review #340): the
    standard error is that of the exact derivative, 0.221535, not the
    continuous-time 0.233498."""
    t = np.array([1.0] + [2.0] * 5 + [3.0, 4.0])
    e = np.array([2] + [0] * 5 + [1, 2])
    r = np.array([0.1] + [0.3] * 5 + [0.5, 0.8])
    res = concordance_index_ci(e, t, r, cause=1, tau=3.0, transform="none")
    assert res.estimate == pytest.approx(2 / 9)
    assert res.se == pytest.approx(0.221535, abs=5e-7)
    d = concordance_index_delta_ci(e, t, r, -r, cause=1, tau=3.0)
    assert d.se == pytest.approx(0.443071, abs=5e-7)


def test_no_censoring_has_no_censoring_term():
    """Crux's four people: every outcome observed, so the standard error is the
    pair term alone, 0.2332 (five usable pairs, two concordant)."""
    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.array([2, 1, 2, 1])
    r = np.array([0.5, 0.8, 0.9, 0.1])
    res = concordance_index_ci(e, t, r, cause=1, transform="none")
    assert res.estimate == pytest.approx(0.4)
    assert res.se == pytest.approx(0.2332380757938, abs=1e-12)


def test_ci_and_delta_invariant_to_relabelling_causes():
    t, e, p = _gen(300, seed=5)
    q = p + np.random.default_rng(1).normal(size=300)
    sw = np.where(e == 1, 2, np.where(e == 2, 1, e))
    a, b = concordance_index_ci(e, t, p, cause=1), concordance_index_ci(sw, t, p, cause=2)
    assert (a.estimate, a.se, a.ci_low, a.ci_high) == pytest.approx(
        (b.estimate, b.se, b.ci_low, b.ci_high), abs=1e-13
    )
    da = concordance_index_delta_ci(e, t, p, q, cause=1)
    db = concordance_index_delta_ci(sw, t, p, q, cause=2)
    assert (da.estimate, da.se) == pytest.approx((db.estimate, db.se), abs=1e-13)


@pytest.mark.slow
def test_ci_coverage_by_simulation():
    """95% intervals cover the large-sample C(tau) in about 95% of 400 samples
    of 400 subjects with roughly 40% censoring."""
    rng = np.random.default_rng(0)

    def draw(n, cens):
        x = rng.normal(size=n)
        t1 = rng.exponential(np.exp(-x))
        t2 = rng.exponential(1.4, n)
        tc = rng.exponential(1 / cens, n) if cens > 0 else np.full(n, np.inf)
        t = np.minimum.reduce([t1, t2, tc])
        e = np.where((t1 <= t2) & (t1 <= tc), 1, np.where(t2 <= tc, 2, 0))
        return t, e, x + rng.normal(0, 0.5, n)

    tau = 1.5
    t0, e0, r0 = draw(200_000, 0)
    truth = concordance_index_uno_cr(e0, t0, r0, cause=1, tau=tau)
    hits = 0
    for _ in range(400):
        t, e, r = draw(400, 1.0)
        res = concordance_index_ci(e, t, r, cause=1, tau=tau)
        hits += res.ci_low <= truth <= res.ci_high
    assert 0.92 <= hits / 400 <= 0.98


def test_unknown_keyword_is_an_error_not_a_legacy_weight_argument():
    from comprisk import concordance_index_ci

    rng = np.random.default_rng(0)
    t, e, r = rng.exponential(size=50), rng.integers(0, 3, 50), rng.normal(size=50)
    with pytest.raises(TypeError, match="tua"):
        concordance_index_ci(e, t, r, cause=1, tua=1.0)


@pytest.mark.parametrize("cause", [0, -1])
def test_cause_must_be_a_positive_event_code(cause):
    """0 is censoring; ``cause=0`` returned an estimate and an interval for the
    censored subjects (0.8333 on this example), where ``score_cr`` raises."""
    event, time, est = [0, 1, 1], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]
    with pytest.raises(ValueError, match="cause must be a positive event code"):
        concordance_index_ci(event, time, est, cause=cause)
    with pytest.raises(ValueError, match="cause must be a positive event code"):
        concordance_index_delta_ci(event, time, est, est[::-1], cause=cause)
