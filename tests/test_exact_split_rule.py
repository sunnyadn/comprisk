"""Every unweighted split search against an exact Fraction oracle over its own
candidates: a zero numerator or variance never splits, ties go to scan order."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from comprisk import CompetingRiskForest
from comprisk._gpu_kernels import _choose_splits
from comprisk._hist_splits import _node_histograms
from comprisk._splits import find_best_split
from tests._hist_search import batched_search, exact_search, scan_feature
from tests._split_oracles import exact, first_best, one_cause, reference_oracle


def weights_of(rule, cause, n_causes):
    return [1] * n_causes if rule == 0 else one_cause(cause, n_causes)


def histogram_oracle(Xb, t_idx, event, n_bins, rule, cause, n_causes, min_leaf=1):
    weights = weights_of(rule, cause, n_causes)
    found = []
    for f in range(Xb.shape[1]):
        for b in range(n_bins - 1):
            left = Xb[:, f] <= b
            if min(left.sum(), (~left).sum()) < min_leaf:
                continue
            found.append(((f, b), exact(t_idx, event, left, rule, weights)))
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
    expected = reference_oracle(X, time, event, rule, weights_of(rule, cause, n_causes))
    got = reference_best(X, time, event, rule, cause, n_causes)
    if expected is None:
        assert got is None
    else:
        assert got is not None
        (feat, threshold), _ = expected
        assert got[0] == feat
        np.testing.assert_array_equal(got[1], X[:, feat] <= threshold)


def histogram_results(Xb, t_idx, event, n_bins, n_time_bins, rule, cause, n_causes=2):
    out = []
    for search in (batched_search, exact_search):
        f, b, _ = search(Xb, t_idx, event, n_bins, n_causes, n_time_bins, 1, rule, cause)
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
    assert reference_oracle(X, time, event, rule, weights_of(rule, cause, 2)) is None
    assert reference_best(X, time, event, rule, cause, 2) is None


@pytest.mark.parametrize("rule,bins,t_idx,event", CANCELLING_HISTOGRAM)
def test_histogram_searches_do_not_split_on_a_zero_statistic(rule, bins, t_idx, event):
    Xb = np.array(bins, dtype=np.uint8)[:, None]
    t_idx, event = np.array(t_idx, dtype=np.int32), np.array(event, dtype=np.int64)
    assert histogram_oracle(Xb, t_idx, event, 2, rule, 1, 2) is None
    assert histogram_results(Xb, t_idx, event, 2, 5, rule, 1) == [None, None]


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
    # The GPU scan kernel's per-feature outputs, emulated on the CPU,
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
                scan_feature(event_hist[f], at_risk[f], n_bin[f], 1, mask[f], rule, cause)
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
    rule, cause = rule_cause
    f, b_, stat = batched_search(Xb, t_idx, event, 4, 2, 4, 1, rule, cause)
    assert (f, b_) == (0, 0)
    want = exact(t_idx, event, a == 0, rule, weights_of(rule, cause, 2))
    assert stat == pytest.approx(float(want), rel=1e-12)


def record_python_calls(monkeypatch):
    """Row counts of the nodes that the search hands to Python."""
    import comprisk._hist_splits as hs

    resolve, sizes = hs._resolve_node, []

    def record(X_binned, *args):
        sizes.append(len(X_binned))
        return resolve(X_binned, *args)

    monkeypatch.setattr(hs, "_resolve_node", record)
    return sizes


@pytest.mark.parametrize("rule_cause", [(0, 1), (0, 2), (1, 1), (1, 2)])
def test_close_splits_in_small_nodes_stay_in_compiled_code(monkeypatch, rule_cause):
    """Python's integers hold the GIL, so threads would wait for each other."""
    sizes = record_python_calls(monkeypatch)
    rng = np.random.default_rng(0)
    for n in [6, 8, 10] * 40 + [60, 200] * 10:
        # Binary features, one also inverted, then all with the rows shuffled.
        Xb = rng.integers(0, 2, (n, 3)).astype(np.uint8)
        Xb = np.hstack([Xb, 1 - Xb[:, :1], Xb[rng.permutation(n)]])
        t_idx = np.sort(rng.integers(0, 30, n)).astype(np.int32)
        event = rng.integers(0, 3, n).astype(np.int64)
        args = (Xb, t_idx, event, 2, 2, 30, 1, *rule_cause)
        assert batched_search(*args)[:2] == exact_search(*args)[:2]
    assert not [n for n in sizes if n <= 10]


@pytest.mark.parametrize("rule", [0, 1])
@pytest.mark.parametrize(("n_times", "in_python"), [(4, False), (13, True)])
def test_integers_that_might_not_fit_are_compared_in_python(monkeypatch, rule, n_times, in_python):
    """Two events among four rows leave at each time, so the risk sets are 4, 8,
    12, ... and their common denominators outgrow 64 bits. The last two features
    tie and beat the first."""
    sizes = record_python_calls(monkeypatch)
    # The last four rows to leave, the four before them, and all earlier ones.
    last, before = [[0, 1], [1, 1], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 0], [0, 0]]
    rows = np.array(last + before + [[0, 0], [1, 1], [0, 0], [1, 1]] * (n_times - 2))
    Xb = np.column_stack([np.arange(len(rows)) % 2, rows]).astype(np.uint8)
    t_idx = np.repeat(np.arange(n_times)[::-1], 4).astype(np.int32)
    event = np.tile([1, 1, 0, 0], n_times)
    args = (Xb, t_idx, event, 2, 1, n_times, 1, rule, 1)
    assert batched_search(*args)[:2] == exact_search(*args)[:2] == (1, 0)
    assert bool(sizes) == in_python
