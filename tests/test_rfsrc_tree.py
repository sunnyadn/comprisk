"""build_tree_rfsrc against a slow tree builder that writes the rules out."""

from __future__ import annotations

import math

import numpy as np
import pytest

from comprisk import _rfsrc_tree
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
        return min(self.y * (1 / M), 1 - 1.2e-7)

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
                if here is None or value > here[0] + 1e-9:
                    here = (value, j, c)
            if here is not None and (best is None or here[0] > best[0] + 1e-9):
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
        n_time_bins=n_times,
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
