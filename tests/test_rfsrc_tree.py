"""build_tree_rfsrc against a slow tree builder that writes the rules out."""

from __future__ import annotations

import math

import numpy as np
import pytest

from comprisk import CompetingRiskForest, _rfsrc_tree
from comprisk._aligned_rng import derive_per_tree_seeds, next_uniform, start_stream
from comprisk._rfsrc_tree import build_tree_rfsrc

M = 2**31 - 1


class Stream:
    """The generator in plain Python."""

    def __init__(self, seed):
        self.x = max(1, abs(seed))
        for _ in range(8):
            self._advance()
        self.table = [self._advance() for _ in range(32)][::-1]
        self.y = self.table[1]

    def _advance(self):
        self.x = 16807 * self.x % M
        return self.x

    def uniform(self):
        self._advance()
        j = self.y // 67108864
        self.y, self.table[j] = self.table[j], self.x
        return float(np.float32(min(self.y * (1 / M), 1 - 1.2e-7)))

    def draw(self, pool):
        k = min(max(math.ceil(self.uniform() * len(pool)), 1), len(pool)) - 1
        item, last = pool[k], pool.pop()
        if k < len(pool):
            pool[k] = last
        return item


def slow_statistic(left, time, event, weights, rule):
    n_total, s_total = 0.0, 0.0
    for q, w in enumerate(weights, start=1):
        if w == 0:
            continue
        for t in range(time.max() + 1):
            here = time >= t
            at_risk = here | ((event > 0) & (event != q) & (time < t) & (rule == "logrankCR"))
            dies = (event == q) & (time == t)
            y, yl, d, dl = (int(x.sum()) for x in (at_risk, at_risk & left, dies, dies & left))
            r = yl / y
            n_total += w * (dl - d * r)
            if here.sum() >= 2:
                s_total += w * w * d * r * (1 - r) * (y - d) / (y - 1)
    num, sd = abs(n_total), math.sqrt(s_total)
    if num <= 1e-9 and sd <= 1e-9:
        return 0.0
    return math.inf if sd == 0 else num / sd


def slow_tree(codes, time, event, *, seed, kw):
    """Nested tuples: (feature, cut, left, right) or the sorted rows of a leaf."""
    stream = Stream(seed)
    p = codes.shape[1]
    max_depth = math.inf if kw["max_depth"] is None else kw["max_depth"]
    mtry = p if kw["max_features"] is None else kw["max_features"]
    min_leaf = max(1, kw["min_samples_leaf"])

    def grow(rows, eligible, depth):
        t, e = time[rows], event[rows]
        leaf = tuple(rows.tolist())
        if len(rows) < kw["min_samples_split"] or depth >= max_depth or (e == 0).all():
            return leaf
        if (e == e[0]).all() and (t == t[0]).all():
            return leaf
        pool, eligible, best = sorted(eligible), set(eligible), None
        for _ in range(min(mtry, len(pool))):
            j = stream.draw(pool)
            x = codes[rows, j]
            cuts = np.unique(x).tolist()[:-1]
            if not cuts:
                eligible.discard(j)
            if 0 < kw["nsplit"] < len(cuts):
                cuts = sorted(stream.draw(cuts) for _ in range(kw["nsplit"]))
            here = None
            for c in cuts:
                left = x <= c
                if min(left.sum(), (~left).sum()) < min_leaf:
                    continue
                value = slow_statistic(left, t, e, kw["cause_weights"], kw["splitrule"])
                if here is None or value - here[0] > 1e-9:
                    here = (value, j, c)
            if here is not None and (best is None or here[0] - best[0] > 1e-9):
                best = here
        if best is None:
            return leaf
        _, j, c = best
        left = codes[rows, j] <= c
        a = grow(rows[left], eligible, depth + 1)
        return (j, c, a, grow(rows[~left], eligible, depth + 1))

    return grow(np.arange(len(time)), range(p), 0)


def as_tuples(node, codes, rows=None):
    rows = np.arange(len(codes)) if rows is None else rows
    if node.is_leaf:
        return tuple(rows.tolist())
    left = codes[rows, node.feature] <= node.bin_idx
    a, b = as_tuples(node.left, codes, rows[left]), as_tuples(node.right, codes, rows[~left])
    return (node.feature, node.bin_idx, a, b)


def fast_tree(codes, time, event, *, seed, kw):
    n_times = max(1, int(time.max()) + 1)
    return build_tree_rfsrc(
        codes,
        time,
        event,
        seed=seed,
        n_causes=len(kw["cause_weights"]),
        time_indices_full=time,
        n_time_bins_full=n_times,
        **kw,
    )


def random_case(rng, n, n_causes=2):
    n_times = int(rng.integers(1, 2 * n))
    time = rng.integers(-1, n_times, n).astype(np.int32)
    event = rng.integers(0, n_causes + 1, n)
    event[time < 0] = 0
    levels = [1, 2, 3, 7, n, 3 * n]
    codes = np.column_stack([rng.integers(0, k, n) for k in rng.permutation(levels)])
    # Ranks among the distinct values, as in the forest.
    codes = np.column_stack([np.unique(c, return_inverse=True)[1] for c in codes.T])
    codes = codes.astype(np.uint8 if codes.max() < 256 and rng.random() < 0.5 else np.int32)
    kw = dict(
        max_depth=[None, 3][rng.integers(2)],
        min_samples_split=int(rng.integers(0, 8)),
        min_samples_leaf=int(rng.integers(0, 5)),
        max_features=[None, 1, 2, 4][rng.integers(4)],
        nsplit=int(rng.choice([0, 1, 3, 10])),
        splitrule=["logrankCR", "logrank"][rng.integers(2)],
    )
    weights = rng.choice([0.0, 0.3, 1.0, 2.0], n_causes)
    kw["cause_weights"] = weights if weights.any() else np.ones(n_causes)
    return codes, time, event, kw


# 32 is the setting of the package; 0 sends every feature through the screen.
@pytest.mark.parametrize("direct_work", [32, 0])
@pytest.mark.parametrize("n", [6, 25, 90])
def test_same_tree_as_the_written_out_rules(n, direct_work, monkeypatch):
    monkeypatch.setattr(_rfsrc_tree, "_DIRECT_WORK", direct_work)
    rng = np.random.default_rng(n)
    for i in range(max(4, 600 // n)):
        codes, time, event, kw = random_case(rng, n, n_causes=1 + i % 3)
        got = as_tuples(fast_tree(codes, time, event, seed=-1 - i, kw=kw), codes)
        assert got == slow_tree(codes, time, event, seed=-1 - i, kw=kw), (i, kw)


@pytest.mark.parametrize("splitrule", ["logrankCR", "logrank"])
def test_screened_and_direct_search_agree_on_larger_data(splitrule, monkeypatch):
    rng = np.random.default_rng(5)
    n = 3000
    x = rng.normal(size=(n, 4))
    x[:, 3] = np.round(x[:, 3], 1)
    codes = np.column_stack([np.unique(c, return_inverse=True)[1] for c in x.T]).astype(np.int32)
    t = rng.exponential(np.exp(-x[:, 0]))
    event = rng.integers(0, 3, n)
    grid = np.unique(t[event > 0])
    time = (np.searchsorted(grid, t, side="right") - 1).astype(np.int32)
    kw = dict(max_depth=None, min_samples_split=20, min_samples_leaf=1, max_features=2, nsplit=0)
    kw.update(splitrule=splitrule, cause_weights=np.array([1.0, 0.5]))
    trees = []
    for direct_work in (0, 32, 10**9):
        monkeypatch.setattr(_rfsrc_tree, "_DIRECT_WORK", direct_work)
        trees.append(as_tuples(fast_tree(codes, time, event, seed=-9, kw=kw), codes))
    assert trees[0] == trees[1] == trees[2]


def test_stream_follows_the_generator_and_stays_below_one():
    for seed in (-1, -42, -(M - 1), 0):
        state, slow = start_stream(seed), Stream(seed)
        got = [next_uniform(state) for _ in range(2000)]
        assert got == [slow.uniform() for _ in range(2000)]
        assert min(got) > 0 and max(got) < 1


def test_leaves_hold_every_row_once_and_the_input_is_left_alone():
    codes, time, event, kw = random_case(np.random.default_rng(1), 60)
    before = codes.copy(), time.copy(), event.copy()
    kw.update(min_samples_split=2, max_depth=None)
    tree = fast_tree(codes, time, event, seed=int(derive_per_tree_seeds(1, 1)[0]), kw=kw)

    def leaves(node):
        return [node] if node.is_leaf else leaves(node.left) + leaves(node.right)

    assert sum(leaf.n_samples for leaf in leaves(tree)) == 60
    total = sum(leaf.event_counts_dense.astype(int) for leaf in leaves(tree))
    for q in range(2):
        want = np.bincount(time[event == q + 1], minlength=total.shape[1])
        np.testing.assert_array_equal(total[q], want)
    for a, b in zip(before, (codes, time, event), strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_tree_as_deep_as_the_data_needs_no_recursion():
    # Only the event row is ever at risk, so every cut scores 0 and the first wins.
    n = 5000
    event = np.zeros(n, dtype=np.int64)
    event[-1] = 1
    kw = dict(max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=None)
    kw.update(nsplit=0, splitrule="logrank", cause_weights=np.ones(1))
    time = np.where(event > 0, 0, -1).astype(np.int32)
    node = fast_tree(np.arange(n, dtype=np.int32)[:, None], time, event, seed=-1, kw=kw)
    depth = 0
    while not node.is_leaf:
        node, depth = node.right, depth + 1
    assert depth == n - 1


def test_unknown_splitrule_raises():
    codes, time, event, kw = random_case(np.random.default_rng(1), 10)
    kw["splitrule"] = "gini"
    with pytest.raises(ValueError, match="splitrule"):
        fast_tree(codes, time, event, seed=-1, kw=kw)


def test_cuts_under_the_zero_rule_all_score_zero():
    # Every numerator and deviation is below 1e-9, though their ratios are
    # large. All cuts score 0, the first one stays the best, and it leaves 66
    # rows on the right with 10 events of cause 1 by time 10.
    x = np.arange(67, dtype=float)[:, None]
    time, event = np.arange(67, 0, -1), [2] + [1] * 66
    weights = np.array([2.0**-35, 1.0])
    forest = CompetingRiskForest(
        n_jobs=1,
        n_estimators=1,
        max_depth=1,
        random_state=13,
        sampsize=1.0,
        nsplit=0,
        min_samples_leaf=1,
        splitrule="logrank",
        equivalence="rfsrc",
        cause_weights=weights / weights.sum(),
    )
    # With the last rows tied there are few cuts, and all are scored directly.
    cif = [forest.fit(z, time, event).predict_cif([[66.0]], [10]) for z in (x, np.minimum(x, 64))]
    np.testing.assert_array_equal(cif[0], cif[1])
    assert cif[0][0, 0, 0] == pytest.approx(10 / 66, rel=1e-15)


def test_a_cut_above_the_zero_rule_wins_over_cuts_under_it():
    # Only the last cut separates the two rows at risk at the event of cause 2.
    # Every other cut has cause 1 alone, with parts below 1e-9, and scores 0.
    n = 200
    event = np.ones(n, dtype=int)
    event[-2] = 2
    weights = np.array([2.0**-38, 1.0])
    rows = np.arange(n)
    screened, direct = best_cuts(rows, rows, event, weights / weights.sum(), subdist=False)
    assert screened == direct
    assert direct[1] == n - 1
    assert direct[0] == pytest.approx(1.0, abs=1e-6)
    zero = best_cuts(np.minimum(rows, n - 2), rows, event, weights / weights.sum(), subdist=False)
    assert zero[0] == zero[1] == (0.0, 1)


def fit_two_cuts_1e_9_apart(X, seed):
    # Rows 0 and 7 are alike for cause 1. The small weight of cause 2 makes the
    # cut that sets row 7 apart better than the one that sets row 0 apart, by
    # 1e-9 and part of a rounding unit. The sum of the smaller value and 1e-9 is
    # rounded up to the larger value.
    a = 1e-9 * math.sqrt(3 / 16)
    forest = CompetingRiskForest(
        n_jobs=1,
        n_estimators=1,
        max_depth=1,
        random_state=seed,
        sampsize=1.0,
        nsplit=0,
        max_features=None,
        min_samples_split=2,
        min_samples_leaf=1,
        splitrule="logrank",
        equivalence="rfsrc",
        cause_weights=[1 - a, a],
    )
    return forest.fit(X, [2.0] * 8, [2] + [1] * 6 + [0])


def test_the_difference_of_two_cuts_is_compared_with_the_tolerance():
    # randomForestSRC 3.6.2 and 3.10.0 take the second cut.
    x = np.array([0.0] + [1.0] * 6 + [2.0])[:, None]
    cif = fit_two_cuts_1e_9_apart(x, 17).predict_cif([[0.0], [1.0], [2.0]], [2.0])
    np.testing.assert_allclose(cif[:, 0, 0], [6 / 7, 6 / 7, 0.0], rtol=1e-15)


def test_the_difference_of_two_features_is_compared_with_the_tolerance():
    # The same two cuts, one per feature. The better one wins in either order.
    X = np.zeros((8, 2))
    X[1:, 0] = 1.0
    X[7, 1] = 1.0
    roots = [fit_two_cuts_1e_9_apart(X, seed).trees_[0].feature for seed in range(1, 13)]
    assert roots == [1] * 12


def best_cuts(x, time, event, weights, subdist):
    """(value, cut) of one feature from all cuts and from those the screen keeps.

    The rows must be in time order.
    """
    n, active = len(time), np.flatnonzero(weights > 0)
    slot = np.full(len(weights) + 1, -1, dtype=np.int32)
    slot[active + 1] = np.arange(len(active))
    tables = _rfsrc_tree._NodeTables(
        np.zeros(len(active) + 1, dtype=np.int64),
        *(np.empty(n) for _ in range(3)),
        np.empty((n, len(active)), dtype=np.int32),
        np.empty(n, dtype=np.int32),
    )
    rows, time, event = np.arange(n, dtype=np.int32), time.astype(np.int32), event.astype(np.int32)
    _rfsrc_tree._load_node(rows, time, event, slot, subdist, tables)
    order = np.argsort(x, kind="stable").astype(np.int32)
    cuts = np.flatnonzero(np.diff(x[order])) + 1
    if len(cuts) == 0:
        return None, None
    w = weights[active]
    direct = _rfsrc_tree._score(cuts, len(cuts), order, w, tables)
    kept = _rfsrc_tree._screen(cuts, len(cuts), order, w, tables, np.empty(n))
    return _rfsrc_tree._score(cuts, kept, order, w, tables), direct


def hard_case(rng, kind):
    """Rows in time order: time, event, weights."""
    n = int(rng.integers(5, 70))
    time = np.sort(rng.integers(-1, rng.choice([4, 2 * n]), n))
    event = rng.integers(0, 3, n)
    if kind == "zero rule":
        # Only cause 2 occurs, or nearly so, and its N or S is about 1e-9.
        event = np.where(rng.random(n) < 0.7, 2, 0)
        event[-1] = rng.integers(0, 2)
        small = 1e-9 * rng.choice([0.5, 1.0, 2.0, 4.0, 1 / rng.integers(1, n)])
        weights = np.array([1.0, small * (1 + rng.integers(-4, 5) * 2.0**-52)])
    elif kind == "infinite":
        # Cause 1 occurs once, with one row left, so it adds no variance.
        event = np.where(rng.random(n) < 0.3, 2, 0)
        event[-1], time[-1] = 1, time[-1] + 1
        weights = np.array([1.0, rng.choice([0.0, 10.0 ** rng.uniform(-170, -6)])])
    elif kind == "near ties":
        # Most rows are censored after the only event of cause 2. Each of them
        # moves the statistic by a very small step.
        time = np.r_[0, np.zeros(n, dtype=int), 1, 2, 3]
        event = np.r_[2, np.zeros(n, dtype=int), 1, 0, 0]
        weights = np.array([1.0, 10.0 ** rng.uniform(-9, -6)])
    else:
        weights = np.array([1.0, rng.choice([0.0, 10.0 ** rng.uniform(-16, 0)])])
        if rng.random() < 0.5:  # a node without the cause that has the weight
            event[event == 1] = 0
    event[time < 0] = 0
    return time, event, weights / weights.sum()


@pytest.mark.parametrize("kind", ["zero rule", "infinite", "near ties", "weights far apart"])
def test_the_screen_keeps_the_cut_that_direct_scoring_chooses(kind):
    rng = np.random.default_rng(3)
    values = []
    for i in range(1500):
        time, event, weights = hard_case(rng, kind)
        n = len(time)
        x = [rng.permutation(n), rng.integers(0, 5, n), np.arange(n), -np.arange(n)][i % 4]
        screened, direct = best_cuts(x, time, event, weights, subdist=i % 8 < 4)
        assert screened == direct, i
        values.append(direct and direct[0])
    assert kind != "zero rule" or 0.0 in values
    assert kind != "infinite" or math.inf in values


def test_the_screen_keeps_long_chains_of_near_ties():
    # Thousands of cuts, each better than the one before by less than 1e-9.
    # The first of a chain decides which later ones become the running best.
    rng = np.random.default_rng(4)
    for i in range(20):
        n = int(rng.integers(2500, 4000))
        time = np.r_[0, np.zeros(n, dtype=int), 1, 2, 3]
        event = np.r_[2, np.zeros(n, dtype=int), 1, 0, 0]
        x = np.empty(n + 4)
        x[np.r_[n + 2, 1 : n + 1, 0, n + 1, n + 3]] = np.arange(n + 4)
        weights = np.array([1.0, rng.uniform(0.3, 0.9) * 1e-9 * n * math.sqrt(2 / 9)])
        screened, direct = best_cuts(x, time, event, weights / weights.sum(), subdist=False)
        assert screened == direct, i


# Root cuts of randomForestSRC 3.6.2 ("3.2.3") and 3.10.0 for one feature with
# the values 1 .. 20001, and its root features for 5000 features with 12 values
# each (nsplit=1, mtry=1, nodedepth=1, ntree=1, bootstrap="none"), by seed. A
# deviate in double precision gives another cut or feature for each seed.
DRAWN_CUTS = {
    "3.10.0": {9917: 11058, 10209: 18277, 10301: 5991, 10671: 5456},
    "3.2.3": {3544: 13526, 5669: 12541, 6872: 18852, 11905: 14935},
}
DRAWN_FEATURES = {
    "3.10.0": {16420: 3899, 22319: 2233, 25250: 1789},
    "3.2.3": {81853: 1778, 105758: 3683, 127196: 2528},
}


@pytest.mark.parametrize("protocol", ["3.10.0", "3.2.3"])
def test_draws_from_a_large_pool_match_recorded_ones(protocol):
    def root(x, seed):
        n = len(x)
        forest = CompetingRiskForest(
            n_jobs=1,
            n_estimators=1,
            max_depth=1,
            random_state=seed,
            sampsize=1.0,
            nsplit=1,
            max_features=1,
            min_samples_split=2,
            min_samples_leaf=1,
            equivalence="rfsrc",
            rfsrc_rng_version=protocol,
        )
        time, event = np.resize([1, 2, 3, 2, 1, 3, 3], n), np.resize([1, 0, 2, 1, 2], n)
        return forest.fit(x, time, event).trees_[0]

    x = np.arange(1.0, 20002.0)[:, None]
    assert {s: root(x, s).bin_idx + 1 for s in DRAWN_CUTS[protocol]} == DRAWN_CUTS[protocol]
    x = np.repeat(np.arange(12.0)[:, None], 5000, axis=1)
    got = {s: root(x, s).feature + 1 for s in DRAWN_FEATURES[protocol]}
    assert got == DRAWN_FEATURES[protocol]
