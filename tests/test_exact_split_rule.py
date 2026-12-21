"""Every unweighted split search against an exact Fraction oracle over its own
candidates: a zero numerator or variance never splits, ties go to scan order."""

from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from comprisk import CompetingRiskForest
from comprisk._gpu_kernels import _choose_splits
from comprisk._hist_splits import (
    _node_histograms,
    _scan_feature,
    find_best_split_hist,
    find_best_split_hist_batched,
)
from comprisk._splits import find_best_split


def exact(time, event, left, rule, cause, n_causes):
    """Exact statistic, or None when zero. ``time`` < 0 is never at risk.
    Rule 0: composite, Lau-inclusive risk sets. Rule 1: one cause, standard."""
    observed = time >= 0
    num = var = Fraction(0)
    for k in range(1, n_causes + 1) if rule == 0 else [cause]:
        n_k = v_k = Fraction(0)
        for m in sorted(set(time[observed].tolist())):
            standard = observed & (time >= m)
            risk = standard
            if rule == 0:  # competing events before m stay at risk
                risk = standard | (observed & (time < m) & (event > 0) & (event != k))
            ar, arl = int(risk.sum()), int((risk & left).sum())
            dk = int(((time == m) & (event == k)).sum())
            dl = int(((time == m) & (event == k) & left).sum())
            if dk == 0:
                continue
            n_k += dl - Fraction(dk * arl, ar)
            if standard.sum() >= 2:
                v_k += Fraction(dk * arl * (ar - arl) * (ar - dk), ar * ar * (ar - 1))
        if rule == 1 and v_k == 0:
            return None
        num += n_k
        var += v_k
    if var == 0 or num == 0:
        return None
    return num * num / var


def first_best(found):
    """(ident, stat) of the first largest exact statistic, or None."""
    found = [c for c in found if c[1] is not None]
    if not found:
        return None
    top = max(c[1] for c in found)
    return next(c for c in found if c[1] == top)


def reference_oracle(X, time, event, rule, cause, n_causes, min_leaf=1):
    found = []
    for feat in range(X.shape[1]):
        values = np.unique(X[:, feat])
        for lo, hi in pairwise(values):
            left = X[:, feat] <= lo + (hi - lo) / 2
            if min(left.sum(), (~left).sum()) < min_leaf:
                continue
            found.append(((feat, left), exact(time, event, left, rule, cause, n_causes)))
    return first_best(found)


def histogram_oracle(Xb, t_idx, event, n_bins, rule, cause, n_causes, min_leaf=1):
    found = []
    for f in range(Xb.shape[1]):
        for b in range(n_bins - 1):
            left = Xb[:, f] <= b
            if min(left.sum(), (~left).sum()) < min_leaf:
                continue
            found.append(((f, b), exact(t_idx, event, left, rule, cause, n_causes)))
    best = first_best(found)
    if best is None:
        return None
    # Cuts with empty bins between them have the same left side; report the first.
    f, b = best[0]
    left = Xb[:, f] <= b
    while b > 0 and np.array_equal(Xb[:, f] <= b - 1, left):
        b -= 1
    return (f, b), best[1]


def reference_best(X, time, event, rule, cause, n_causes):
    splitrule = "logrankCR" if rule == 0 else "logrank"
    feat, t, _ = find_best_split(X, time, event, n_causes, 1, splitrule=splitrule, cause=cause)
    return None if feat < 0 else (feat, X[:, feat] <= t)


def check_reference(X, time, event, rule, cause, n_causes=2):
    expected = reference_oracle(X, time, event, rule, cause, n_causes)
    got = reference_best(X, time, event, rule, cause, n_causes)
    if expected is None:
        assert got is None
    else:
        assert got is not None
        assert got[0] == expected[0][0]
        np.testing.assert_array_equal(got[1], expected[0][1])


def histogram_results(Xb, t_idx, event, n_bins, n_time_bins, rule, cause, n_causes=2):
    splitrule = "logrankCR" if rule == 0 else "logrank"
    mtry = Xb.shape[1]
    out = []
    for batched in (False, True):
        f, b, _ = find_best_split_hist(
            Xb,
            t_idx,
            event,
            np.arange(mtry, dtype=np.int64),
            n_bins,
            n_causes,
            n_time_bins,
            1,
            splitrule=splitrule,
            cause=cause,
            use_batched=batched,
        )
        out.append(None if f < 0 else (f, b))
    f, b, _ = find_best_split_hist_batched(
        Xb,
        t_idx,
        event,
        n_bins,
        n_causes,
        n_time_bins,
        1,
        rule,
        cause,
        np.ones((mtry, n_bins - 1), dtype=np.bool_),
    )
    out.append(None if f < 0 else (f, b))
    return out


def check_histogram(Xb, t_idx, event, n_bins, n_time_bins, rule, cause, n_causes=2):
    expected = histogram_oracle(Xb, t_idx, event, n_bins, rule, cause, n_causes)
    want = None if expected is None else expected[0]
    for got in histogram_results(Xb, t_idx, event, n_bins, n_time_bins, rule, cause, n_causes):
        assert got == want


# Nodes whose every exact statistic is zero, while rounding leaves a residual.
CANCELLING_REFERENCE = [
    # rule, cause, left side, time, event
    (0, 1, [1, 1, 0, 0, 0], [1, 5, 2, 2, 1], [0, 1, 2, 2, 0]),
    (1, 1, [0, 1, 0, 0, 1, 0], [1, 1, 1, 4, 3, 2], [1, 1, 0, 2, 2, 1]),
    (1, 1, [1, 1, 0, 0, 0, 0], [2, 6, 4, 4, 5, 5], [1, 2, 0, 0, 1, 1]),
]
CANCELLING_HISTOGRAM = [
    # rule, bins, time index, event
    (0, [1, 0, 0, 1, 0, 0], [4, 1, 1, 1, 4, 1], [1, 0, 2, 2, 1, 1]),
    (0, [1, 0, 1, 1, 0, 1], [3, 1, 1, 1, 1, 3], [0, 0, 2, 1, 2, 0]),
    (1, [0, 0, 0, 0, 1, 1, 0, 1], [2, 1, 2, 2, 4, 4, 4, 1], [0, 2, 1, 2, 1, 2, 0, 2]),
    (1, [1, 0, 1, 0, 1, 1, 1], [0, 4, 4, 2, 3, 4, 2], [2, 0, 1, 1, 0, 1, 0]),
]


@pytest.mark.parametrize("rule,cause,left,time,event", CANCELLING_REFERENCE)
def test_reference_search_does_not_split_on_a_zero_statistic(rule, cause, left, time, event):
    X = 1.0 - np.array(left, dtype=float)[:, None]
    time, event = np.array(time, dtype=float), np.array(event)
    assert reference_oracle(X, time, event, rule, cause, 2) is None
    assert reference_best(X, time, event, rule, cause, 2) is None


@pytest.mark.parametrize("rule,bins,t_idx,event", CANCELLING_HISTOGRAM)
def test_histogram_searches_do_not_split_on_a_zero_statistic(rule, bins, t_idx, event):
    Xb = np.array(bins, dtype=np.uint8)[:, None]
    t_idx, event = np.array(t_idx, dtype=np.int32), np.array(event, dtype=np.int64)
    assert histogram_oracle(Xb, t_idx, event, 2, rule, 1, 2) is None
    assert histogram_results(Xb, t_idx, event, 2, 5, rule, 1) == [None, None, None]


def node(n_max, n_features, n_values):
    return st.integers(4, n_max).flatmap(
        lambda n: st.tuples(
            st.lists(
                st.lists(st.integers(0, n_values), min_size=n_features, max_size=n_features),
                min_size=n,
                max_size=n,
            ),
            st.lists(st.integers(0, 4), min_size=n, max_size=n),
            st.lists(st.integers(0, 2), min_size=n, max_size=n),
            st.lists(st.sampled_from(["copy", "mirror", "own"]), min_size=1, max_size=2),
        )
    )


def columns(rows, extra):
    """Features, with extra columns that copy or mirror the first: their splits
    tie the first column's exactly."""
    X = np.array(rows, dtype=np.int64)
    cols = [X]
    for kind in extra:
        if kind == "copy":
            cols.append(X[:, :1])
        elif kind == "mirror":
            cols.append(X[:, :1].max() - X[:, :1])
    return np.hstack(cols)


@settings(max_examples=300, deadline=None)
@given(node(12, 2, 2), st.sampled_from([(0, 1), (1, 1), (1, 2)]))
def test_reference_search_matches_exact_oracle(d, rule_cause):
    rows, time, event, extra = d
    X = columns(rows, extra).astype(float)
    check_reference(X, np.array(time, dtype=float), np.array(event), *rule_cause)


@settings(max_examples=300, deadline=None)
@given(node(12, 2, 3), st.sampled_from([(0, 1), (1, 1), (1, 2)]))
def test_histogram_searches_match_exact_oracle(d, rule_cause):
    rows, t_idx, event, extra = d
    Xb = columns(rows, extra).astype(np.uint8)
    t_idx = np.array(t_idx, dtype=np.int32) - 1  # -1: censored before the grid
    event = np.where(t_idx < 0, 0, np.array(event)).astype(np.int64)
    check_histogram(Xb, t_idx, event, 4, 4, *rule_cause)


def forest(mode, **kw):
    return CompetingRiskForest(
        mode=mode,
        device="cpu",
        n_estimators=1,
        max_depth=1,
        min_samples_leaf=1,
        min_samples_split=2,
        max_features=None,
        sampsize=1.0,
        nsplit=0,
        n_jobs=1,
        random_state=26,
        **kw,
    )


# The cold-room example: cause 1 has an exactly zero statistic at the only cut.
X6 = np.array([[-3.0], [-3.0], [2.0], [2.0], [2.0], [2.0]])
T6 = np.array([2, 6, 4, 4, 5, 5.0])
E6 = np.array([1, 2, 0, 0, 1, 1])


@pytest.mark.parametrize("weights", [None, [1.0, 0.0], [2.0**-35, 0.0], [3.0, 0.0]])
def test_one_cause_and_its_weight_vector_grow_the_same_tree(weights):
    fit = forest("reference", splitrule="logrank", cause=1, cause_weights=weights).fit(X6, T6, E6)
    cif = fit.predict_cif(X6[[0, 2]], [2, 5])
    # No split: both rows fall in the root leaf.
    np.testing.assert_array_equal(cif[0], cif[1])
    assert fit.predict_risk(X6[[0, 2]])[0] == fit.predict_risk(X6[[0, 2]])[1]


@pytest.mark.parametrize("cause", [1, 2])
def test_one_cause_equals_one_hot_weights_on_a_real_shaped_fit(cause):
    rng = np.random.default_rng(cause)
    X = rng.integers(0, 4, size=(60, 3)).astype(float)
    time = rng.integers(1, 8, size=60).astype(float)
    event = rng.integers(0, 3, size=60)
    weights = [0.0, 0.0]
    weights[cause - 1] = 0.375
    kw = {"n_estimators": 3, "max_depth": 4, "max_features": 2}
    base = dict(mode="reference", device="cpu", n_jobs=1, random_state=3, splitrule="logrank")
    a = CompetingRiskForest(**base, **kw, cause=cause).fit(X, time, event)
    b = CompetingRiskForest(**base, **kw, cause=cause, cause_weights=weights).fit(X, time, event)
    np.testing.assert_array_equal(a.predict_cif(X), b.predict_cif(X))


@pytest.mark.parametrize("mode", ["default", "reference"])
def test_zero_statistic_does_not_split_in_any_mode(mode):
    fit = forest(mode, splitrule="logrank", cause=1, n_bins=4).fit(X6, T6, E6)
    cif = fit.predict_cif(X6[[0, 2]], [2, 5])
    np.testing.assert_array_equal(cif[0], cif[1])


@settings(max_examples=100, deadline=None)
@given(st.lists(node(12, 2, 3), min_size=1, max_size=6), st.sampled_from([(0, 1), (1, 2)]))
def test_gpu_host_step_settles_undecided_nodes_exactly(nodes, rule_cause):
    # The GPU scan kernel's per-feature outputs, emulated with the CPU scan,
    # then the host step that combines features and settles undecided nodes.
    rule, cause = rule_cause
    data, outputs = [], []
    for rows, t_idx, event, _ in nodes:
        Xb = columns(rows, nodes[0][3]).astype(np.uint8)  # one launch shares mtry
        t_idx = np.array(t_idx, dtype=np.int32) - 1
        event = np.where(t_idx < 0, 0, np.array(event)).astype(np.int64)
        event_hist, at_risk, n_bin = _node_histograms(Xb, t_idx, event, 4, 2, 4)
        n_at = at_risk.astype(np.int64) - np.concatenate(
            [at_risk[..., 1:], np.zeros_like(at_risk[..., :1])], axis=-1
        )
        mask = np.ones((Xb.shape[1], 3), dtype=np.bool_)
        data.append((event_hist, n_at, n_bin, mask))
        outputs.append(
            [
                _scan_feature(event_hist[f], at_risk[f], n_bin[f], 1, mask[f], rule, cause)
                for f in range(Xb.shape[1])
            ]
        )
        expected = histogram_oracle(Xb, t_idx, event, 4, rule, cause, 2)
        data[-1] += (None if expected is None else expected[0],)
    mtry = len(outputs[0])
    pf = [np.zeros((len(nodes), mtry)) for _ in range(6)]
    for i, out in enumerate(outputs):
        for f, (b, stat, lo, hi, nz, ohi) in enumerate(out):
            for a, v in zip(pf, (b, stat, lo, hi, nz, ohi), strict=True):
                a[i, f] = v

    def fetch(i, rows):
        return tuple(a[rows] for a in data[i][:4])

    feat, bins, _ = _choose_splits(
        pf[0].astype(np.int32),
        pf[1],
        pf[2],
        pf[3],
        pf[4].astype(np.int32),
        pf[5],
        fetch,
        1,
        rule,
        cause,
    )
    for i in range(len(nodes)):
        got = None if feat[i] < 0 else (int(feat[i]), int(bins[i]))
        assert got == data[i][4]


def test_splits_that_differ_only_at_times_without_events_share_a_key():
    from comprisk._split_decision import side_key

    A = np.array([4, 3, 2, 1])  # at risk at times 0..3
    d = np.array([[1, 0, 1, 0], [0, 1, 0, 0]])  # [cause, time]; no event at time 3
    dl = np.array([[1, 0, 0, 0], [0, 0, 0, 0]])
    # The two splits differ only in the row censored at time 3.
    assert side_key(np.array([2, 1, 1, 1]), A, dl, d) == side_key(np.array([2, 1, 1, 0]), A, dl, d)
    # A split and its mirror share a key; a different count at an event time does not.
    mirror = side_key(A - np.array([2, 1, 1, 1]), A, d - dl, d)
    assert mirror == side_key(np.array([2, 1, 1, 1]), A, dl, d)
    assert side_key(np.array([2, 2, 1, 1]), A, dl, d) != side_key(np.array([2, 1, 1, 1]), A, dl, d)


@pytest.mark.parametrize("rule_cause", [(0, 1), (1, 1)])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_equal_counts_at_event_times_tie_without_exact_arithmetic(monkeypatch, rule_cause, order):
    # Feature A isolates rows 0 and 5, feature B rows 0 and 6. Rows 5 and 6 are
    # censored after the last event, so the two splits tie exactly.
    import comprisk._hist_splits as hs

    def refuse(*args):
        raise AssertionError("went to exact arithmetic")

    monkeypatch.setattr(hs, "_resolve_node", refuse)
    a = np.array([0, 1, 1, 1, 1, 0, 1], dtype=np.uint8)
    b = np.array([0, 1, 1, 1, 1, 1, 0], dtype=np.uint8)
    Xb = np.c_[(a, b)[order[0]], (a, b)[order[1]]]
    t_idx = np.array([0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    event = np.array([1, 2, 1, 2, 1, 0, 0], dtype=np.int64)
    mask = np.ones((2, 3), dtype=np.bool_)
    rule, cause = rule_cause
    f, b_, stat = find_best_split_hist_batched(Xb, t_idx, event, 4, 2, 4, 1, rule, cause, mask)
    assert (f, b_) == (0, 0)
    want = exact(t_idx, event, a == 0, rule, cause, 2)
    assert stat == pytest.approx(float(want), rel=1e-12)
