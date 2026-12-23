"""Tree growth of ``equivalence="rfsrc"``.

:func:`build_tree_rfsrc` grows one tree that has the same nodes as the tree
randomForestSRC grows from the same rows, seed and settings. The rules are in
docs/equivalence-vs-rfsrc.md: which nodes stay leaves, how features and cuts
are drawn, the log-rank statistics, and which of nearly equal cuts wins.

How the search works. The rows of a node are kept in time order, so its event
times are found in one pass, however long the time grid is. For each drawn
feature the rows are sorted by code and then move from the right daughter to
the left one, cut by cut. There are two ways to score the cuts:

* Direct. Count the left rows per event time and add up the statistic over
  the event times. The cost is (cuts x event times).
* Screened, for many cuts. When one row moves, the numerator changes by a
  number that depends on the row alone, and the change of the variance is a
  prefix sum over the rows already on the left. A Fenwick tree gives it in
  O(log(event times)). The running sums carry rounding errors, so they only
  give bounds. The few cuts that can still win are scored directly.

Both ways return the same cut, because the direct score decides in both.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

from comprisk._aligned_rng import draw_from_pool, start_stream
from comprisk._hist_tree import HistTreeNode, _make_leaf

# A value replaces the best one when `value - best` is more than this. Testing
# `value > best + _TIE` is not the same: that sum is rounded at the size of best.
_TIE = 1e-9
# The statistic is 0 when its numerator and its standard deviation are both at
# most this.
_ZERO = 1e-9
_ROUNDOFF = 2.0**-53
# Score directly while cuts x event times <= this x rows x causes. Beyond it
# the Fenwick trees are faster (measured, the exact value matters little).
_DIRECT_WORK = 32


class _NodeTables(NamedTuple):
    """What the search needs to know about the rows of a node.

    Only times with an event of cause q add to the statistic of cause q. The
    block ``offset[q]:offset[q + 1]`` has one entry per such time. ``slot`` and
    ``last_time`` have one entry per row, in time order. The arrays are made
    once per tree and filled again for each node by :func:`_load_node`.
    """

    offset: np.ndarray  # (n_active + 1,)
    risk: np.ndarray  # number at risk Y
    haz: np.ndarray  # d / Y
    var: np.ndarray  # d (Y - d) / (Y^2 (Y - 1))
    last_time: np.ndarray  # [i, q]: last entry of block q with row i at risk, or -1
    slot: np.ndarray  # block of the row's own event, or -1


def build_tree_rfsrc(
    codes: np.ndarray,  # (n, p) uint8 or int32
    time_indices: np.ndarray,  # (n,) int32; -1 = left before the first grid time
    event: np.ndarray,  # (n,) 0 = censored, 1..n_causes
    *,
    seed: int,
    n_causes: int,
    time_indices_full: np.ndarray,
    n_time_bins_full: int,
    max_depth: int | None,
    min_samples_split: int,
    min_samples_leaf: int,
    max_features: int | None,
    nsplit: int,
    splitrule: str,
    cause_weights: np.ndarray,  # (n_causes,) float64
) -> HistTreeNode:
    """Grow one tree and return its root.

    ``time_indices`` drive the splits, ``time_indices_full`` the leaf counts.
    ``seed`` is a value of :func:`comprisk._aligned_rng.derive_per_tree_seeds`.
    """
    if splitrule not in ("logrankCR", "logrank"):
        raise ValueError(f"splitrule must be 'logrankCR' or 'logrank'; got {splitrule!r}")
    n, p = codes.shape
    time_indices = np.ascontiguousarray(time_indices, dtype=np.int32)
    weights = np.asarray(cause_weights, dtype=np.float64)
    active = np.flatnonzero(weights > 0)
    # cause_slot[k] is the place of event type k among the weighted causes.
    cause_slot = np.full(n_causes + 1, -1, dtype=np.int32)
    cause_slot[active + 1] = np.arange(len(active))

    rows, feature, cut, right, start, end = _grow(
        np.asfortranarray(codes),
        time_indices,
        np.ascontiguousarray(event, dtype=np.int32),
        np.argsort(time_indices, kind="stable").astype(np.int32),
        cause_slot,
        weights[active],
        splitrule == "logrankCR",
        int(seed),
        n if max_depth is None else int(max_depth),
        int(min_samples_split),
        max(1, int(min_samples_leaf)),
        p if max_features is None else int(max_features),
        int(nsplit),
        _DIRECT_WORK,  # an argument, because compiled code would not see a new value
    )

    # Nodes are in preorder, so both daughters exist before their parent when
    # we go backwards. This needs no recursion, and trees can be very deep.
    nodes: list[HistTreeNode] = [None] * len(feature)  # type: ignore[list-item]
    for i in range(len(feature) - 1, -1, -1):
        if feature[i] < 0:
            r = rows[start[i] : end[i]]
            nodes[i] = _make_leaf(time_indices_full[r], event[r], n_causes, n_time_bins_full)
        else:
            nodes[i] = HistTreeNode(
                feature=int(feature[i]),
                bin_idx=int(cut[i]),
                left=nodes[i + 1],
                right=nodes[right[i]],
            )
    return nodes[0]


@njit(cache=True, nogil=True)
def _grow(
    codes,  # (n, p) Fortran order
    time,
    event,
    rows,  # row numbers in time order; reordered in place, node by node
    cause_slot,
    weights,  # (n_active,) positive weights
    subdist,  # True: rows with an event of another cause stay at risk
    seed,
    max_depth,
    min_split,
    min_leaf,
    mtry,
    nsplit,
    direct_work,
):
    """Grow the tree in preorder and return it as flat arrays.

    Node ``i`` holds ``rows[start[i]:end[i]]``. ``feature`` is -1 for a leaf.
    The left daughter of ``i`` is ``i + 1``, the right one is ``right[i]``.
    """
    n, p = codes.shape
    n_active = len(weights)
    stream = start_stream(seed)

    max_nodes = max(1, 2 * n)
    feature = np.full(max_nodes, -1, dtype=np.int64)
    cut = np.zeros(max_nodes, dtype=np.int64)
    right = np.zeros(max_nodes, dtype=np.int64)
    start = np.zeros(max_nodes, dtype=np.int64)
    end = np.zeros(max_nodes, dtype=np.int64)

    # Nodes that wait for their turn: first row, last row + 1, depth, parent
    # (-1 for the root and for left daughters) and length of the trail.
    stack = np.empty((n + 2, 5), dtype=np.int64)

    # `trail` lists the features that are not eligible, in the order in which
    # they were switched off. Going back to an earlier branch cuts it short.
    eligible = np.ones(p, dtype=np.bool_)
    trail = np.empty(p, dtype=np.int64)
    n_trail = 0
    pool = np.empty(p, dtype=np.int64)

    tables = _NodeTables(
        offset=np.zeros(n_active + 1, dtype=np.int64),
        risk=np.empty(n, dtype=np.float64),
        haz=np.empty(n, dtype=np.float64),
        var=np.empty(n, dtype=np.float64),
        last_time=np.empty((n, n_active), dtype=np.int32),
        slot=np.empty(n, dtype=np.int32),
    )

    # Work space of the search in one feature.
    keys = np.empty(n, dtype=np.int32)
    order = np.empty(n, dtype=np.int32)
    keys_tmp = np.empty(n, dtype=np.int32)
    order_tmp = np.empty(n, dtype=np.int32)
    cuts = np.empty(n, dtype=np.int64)
    cut_pool = np.empty(n, dtype=np.int64)
    upper = np.empty(n, dtype=np.float64)

    stack[0] = (0, n, 0, -1, 0)
    n_stack = 1
    n_nodes = 0
    while n_stack > 0:
        n_stack -= 1
        lo, hi, depth, parent, keep = stack[n_stack]
        node = n_nodes
        n_nodes += 1
        start[node] = lo
        end[node] = hi
        if parent >= 0:
            right[parent] = node
        while n_trail > keep:
            n_trail -= 1
            eligible[trail[n_trail]] = True

        m = hi - lo
        node_rows = rows[lo:hi]
        if m < min_split or depth >= max_depth or _is_pure(node_rows, time, event):
            continue

        _load_node(node_rows, time, event, cause_slot, subdist, tables)
        n_pool = 0
        for j in range(p):
            if eligible[j]:
                pool[n_pool] = j
                n_pool += 1

        best = -1.0  # below every statistic: nothing found yet
        best_feature = -1
        best_code = 0
        for _ in range(min(mtry, n_pool)):
            j = draw_from_pool(stream, pool, n_pool)
            n_pool -= 1
            low, span = _load_codes(codes[:, j], node_rows, keys, order)
            if span == 0:
                eligible[j] = False
                trail[n_trail] = j
                n_trail += 1
                continue
            _sort_by_key(keys, order, keys_tmp, order_tmp, m, span)
            n_cuts = _choose_cuts(keys, m, nsplit, min_leaf, stream, cuts, cut_pool)
            if n_cuts == 0:
                continue
            if n_cuts * tables.offset[n_active] > direct_work * m * n_active:
                n_cuts = _screen(cuts, n_cuts, order, weights, tables, upper)
            value, n_left = _score(cuts, n_cuts, order, weights, tables)
            if best_feature < 0 or value - best > _TIE:
                best = value
                best_feature = j
                best_code = low + keys[n_left - 1]
        if best_feature < 0:
            continue

        feature[node] = best_feature
        cut[node] = best_code
        mid = lo + _partition(node_rows, codes[:, best_feature], best_code, order_tmp)
        # The left daughter comes off the stack first, with its whole subtree.
        stack[n_stack] = (mid, hi, depth + 1, node, n_trail)
        stack[n_stack + 1] = (lo, mid, depth + 1, -1, n_trail)
        n_stack += 2

    return (
        rows,
        feature[:n_nodes],
        cut[:n_nodes],
        right[:n_nodes],
        start[:n_nodes],
        end[:n_nodes],
    )


@njit(cache=True, nogil=True)
def _is_pure(rows, time, event):
    """All rows censored, or all with the same event type at the same time."""
    if len(rows) == 0:
        return True
    first = event[rows[0]]
    for r in rows:
        if event[r] != first:
            return False
    # The rows are in time order.
    return first == 0 or time[rows[0]] == time[rows[-1]]


@njit(cache=True, nogil=True)
def _load_node(rows, time, event, cause_slot, subdist, tables):
    """Fill the tables of a node from its rows, which are in time order."""
    offset, risk, haz, var, last_time, slot = tables
    m = len(rows)
    for i in range(m):
        slot[i] = cause_slot[event[rows[i]]]
    k = 0  # next free entry
    for q in range(len(offset) - 1):
        offset[q] = k
        others = 0  # events of other causes at earlier times
        i = 0
        while i < m:
            t = time[rows[i]]
            d = 0
            d_other = 0
            j = i
            while j < m and time[rows[j]] == t:
                if slot[j] == q:
                    d += 1
                elif event[rows[j]] > 0:
                    d_other += 1
                j += 1
            if d > 0:
                observed = m - i
                y = float(observed + (others if subdist else 0))
                risk[k] = y
                haz[k] = d / y
                # Times with one row under observation have no variance term.
                var[k] = d * (y - d) / (y * y * (y - 1.0)) if observed >= 2 else 0.0
                k += 1
            last = k - 1 if k > offset[q] else -1
            for r in range(i, j):
                last_time[r, q] = last
            others += d_other
            i = j
        if subdist and k > offset[q]:
            for i in range(m):
                if event[rows[i]] > 0 and slot[i] != q:
                    last_time[i, q] = k - 1
    offset[-1] = k


@njit(cache=True, nogil=True)
def _load_codes(column, rows, keys, order):
    """Copy the codes of the node, less the smallest. Return it and the span."""
    m = len(rows)
    low = high = np.int64(column[rows[0]])
    for i in range(m):
        c = np.int64(column[rows[i]])
        keys[i] = c
        order[i] = i
        low = min(low, c)
        high = max(high, c)
    for i in range(m):
        keys[i] -= low
    return low, high - low


@njit(cache=True, nogil=True)
def _sort_by_key(keys, order, keys_tmp, order_tmp, m, span):
    """Sort the first ``m`` keys (0..span) in place; ``order`` goes along."""
    if m <= 48:
        for i in range(1, m):
            key, o = keys[i], order[i]
            j = i - 1
            while j >= 0 and keys[j] > key:
                keys[j + 1] = keys[j]
                order[j + 1] = order[j]
                j -= 1
            keys[j + 1] = key
            order[j + 1] = o
        return
    # Radix sort, one byte at a time from the lowest.
    place = np.empty(257, dtype=np.int64)
    src, src_o, dst, dst_o = keys, order, keys_tmp, order_tmp
    shift = 0
    swapped = False
    while span >> shift:
        place[:] = 0
        for i in range(m):
            place[((src[i] >> shift) & 255) + 1] += 1
        for b in range(256):
            place[b + 1] += place[b]
        for i in range(m):
            b = (src[i] >> shift) & 255
            dst[place[b]] = src[i]
            dst_o[place[b]] = src_o[i]
            place[b] += 1
        src, src_o, dst, dst_o = dst, dst_o, src, src_o
        shift += 8
        swapped = not swapped
    if swapped:
        keys[:m] = keys_tmp[:m]
        order[:m] = order_tmp[:m]


@njit(cache=True, nogil=True)
def _choose_cuts(keys, m, nsplit, min_leaf, stream, cuts, pool):
    """Write the valid cuts to try and return how many there are.

    A cut is given by the number of rows on its left, in increasing order.
    """
    n_cand = 0
    for i in range(1, m):
        if keys[i] != keys[i - 1]:
            cuts[n_cand] = i
            n_cand += 1
    if 0 < nsplit < n_cand:
        for k in range(n_cand):
            pool[k] = k
        for k in range(nsplit):
            drawn = draw_from_pool(stream, pool, n_cand - k)
            cuts[drawn] = -cuts[drawn]  # the sign marks a drawn cut
        n_drawn = 0
        for k in range(n_cand):
            if cuts[k] < 0:
                cuts[n_drawn] = -cuts[k]
                n_drawn += 1
        n_cand = n_drawn
    n_cuts = 0
    for k in range(n_cand):
        n_left = cuts[k]
        if n_left >= min_leaf and m - n_left >= min_leaf:
            cuts[n_cuts] = n_left
            n_cuts += 1
    return n_cuts


@njit(cache=True, nogil=True)
def _score(cuts, n_cuts, order, weights, tables):
    """Score the cuts directly. Return the best value and its cut."""
    offset, risk, haz, var, last_time, slot = tables
    n_active = len(weights)
    # Rows on the left by the last event time at which they are at risk.
    count = np.zeros(offset[n_active], dtype=np.int64)
    events = np.zeros(n_active, dtype=np.int64)
    best = -1.0
    best_cut = 0
    i = 0
    for k in range(n_cuts):
        changed = k == 0
        while i < cuts[k]:
            r = order[i]
            if slot[r] >= 0:
                events[slot[r]] += 1
            for q in range(n_active):
                if last_time[r, q] >= 0:
                    count[last_time[r, q]] += 1
                    changed = True
            i += 1
        if not changed:  # same value as the cut before, which cannot win
            continue
        num = 0.0
        v = 0.0
        for q in range(n_active):
            y_left = 0
            expected = 0.0
            v_q = 0.0
            for e in range(offset[q + 1] - 1, offset[q] - 1, -1):
                y_left += count[e]
                expected += haz[e] * y_left
                # Exactly 0 when all rows at risk are on one side.
                v_q += var[e] * (y_left * (risk[e] - y_left))
            num += weights[q] * (events[q] - expected)
            v += weights[q] * weights[q] * v_q
        num = abs(num)
        sd = np.sqrt(v)
        if num <= _ZERO and sd <= _ZERO:
            value = 0.0
        elif sd == 0.0:
            value = np.inf
        else:
            value = num / sd
        if best_cut == 0 or value - best > _TIE:
            best = value
            best_cut = cuts[k]
    return best, best_cut


@njit(cache=True, nogil=True)
def _screen(cuts, n_cuts, order, weights, tables, upper):
    """Keep only the cuts that can still win. Return how many are left.

    Take one cause. A row at risk up to time e adds 1 to YL at all times up to
    e. So the numerator falls by H(e), the sum of ``haz`` up to e, and the
    variance, the sum of var YL (Y - YL), grows by

        A(e) - 2 Q(e),  A = sum of var (Y - 1),  Q = sum of var YL,

    both up to e. With G(e) the sum of ``var`` up to e, Q(e) is the sum of
    G(last time) over the left rows that leave by e, plus G(e) times the
    number of left rows that stay longer. A Fenwick tree holds both parts.

    A cut goes when its upper bound is more than ``2 _TIE (n_cuts + 1)`` below
    the best lower bound L. This does not change the winner. Split that range
    below L into ``n_cuts + 1`` steps of ``2 _TIE``. One step holds no value,
    because there are fewer cuts than steps, and every dropped cut lies below
    it. The first cut above the empty step is at least ``2 _TIE`` better than
    all cuts below it, and rounding cannot bring that difference down to
    ``_TIE``. So it becomes the running best with or without the dropped cuts,
    and after that they cannot win. A fixed distance is not enough: a long
    chain of cuts, each a little better than the one before, can cross any
    distance, and its first cut decides which later ones win.

    This holds for values of any size. Where doubles lie further apart than a
    step, the end of the range is rounded to the nearest double, so no value
    lies between the exact end and the rounded one. An infinite value beats
    every finite one, and the first one stays, because inf - inf is NaN.
    """
    offset, risk, haz, var, last_time, slot = tables
    n_active = len(weights)
    size = offset[n_active]
    cum_h = np.empty(size, dtype=np.float64)
    cum_a = np.empty(size, dtype=np.float64)
    cum_g = np.empty(size, dtype=np.float64)
    num_scale = 0.0
    var_scale = 0.0
    for q in range(n_active):
        h = a = g = 0.0
        for e in range(offset[q], offset[q + 1]):
            h += haz[e]
            a += var[e] * (risk[e] - 1.0)
            g += var[e]
            cum_h[e], cum_a[e], cum_g[e] = h, a, g
        num_scale += weights[q] * (1.0 + h)
        var_scale += weights[q] * weights[q] * a

    fenwick = np.zeros((size + 1, 2), dtype=np.float64)  # sum of G, rows
    left_g = np.zeros(n_active, dtype=np.float64)
    left_rows = np.zeros(n_active, dtype=np.int64)
    num = np.zeros(n_active, dtype=np.float64)
    v = np.zeros(n_active, dtype=np.float64)

    best_lower = 0.0
    i = 0
    for k in range(n_cuts):
        while i < cuts[k]:
            r = order[i]
            if slot[r] >= 0:
                num[slot[r]] += 1.0
            for q in range(n_active):
                e = last_time[r, q]
                if e < 0:
                    continue
                num[q] -= cum_h[e]
                base = offset[q]
                n_times = offset[q + 1] - base
                pos = e - base + 1  # one-based place in the Fenwick tree
                if pos == n_times:
                    # At risk to the end: every left row is gone by then, and no
                    # query for an earlier time counts this row as gone. So
                    # neither the sum nor the update needs the tree.
                    v[q] += cum_a[e] - 2.0 * left_g[q]
                else:
                    gone_g = gone = 0.0
                    s = pos
                    while s > 0:
                        gone_g += fenwick[base + s, 0]
                        gone += fenwick[base + s, 1]
                        s &= s - 1
                    v[q] += cum_a[e] - 2.0 * (gone_g + cum_g[e] * (left_rows[q] - gone))
                    s = pos
                    while s <= n_times:
                        fenwick[base + s, 0] += cum_g[e]
                        fenwick[base + s, 1] += 1.0
                        s += s & -s
                left_g[q] += cum_g[e]
                left_rows[q] += 1
            i += 1
        total = 0.0
        total_v = 0.0
        for q in range(n_active):
            total += weights[q] * num[q]
            total_v += weights[q] * weights[q] * v[q]
        total = abs(total)
        # Bounds on the distance to the direct sums after i steps: each step
        # adds terms of at most the scale, and each term is a sum of up to
        # i + size parts. The last part of var_err is for squared weights so
        # small that they lose digits or become 0.
        slack = 8.0 * _ROUNDOFF * i * (i + size + 32.0)
        num_err = slack * num_scale
        var_err = slack * var_scale + 1e-300
        if total_v > var_err:
            upper[k] = (total + num_err) / np.sqrt(total_v - var_err)
        else:
            upper[k] = np.inf
        # A smaller numerator may fall under the zero rule. Then the statistic
        # can be 0, however large the ratio is, and only 0 is a lower bound.
        if total - num_err > _ZERO:
            best_lower = max(best_lower, (total - num_err) / np.sqrt(total_v + var_err))

    lowest = best_lower - 2.0 * _TIE * (n_cuts + 1)
    kept = 0
    for k in range(n_cuts):
        if upper[k] >= lowest:
            cuts[kept] = cuts[k]
            kept += 1
    return kept


@njit(cache=True, nogil=True)
def _partition(rows, column, code, tmp):
    """Move rows with a code up to ``code`` to the front; keep the time order."""
    n_left = 0
    n_right = 0
    for i in range(len(rows)):
        r = rows[i]
        if column[r] <= code:
            rows[n_left] = r
            n_left += 1
        else:
            tmp[n_right] = r
            n_right += 1
    for i in range(n_right):
        rows[n_left + i] = tmp[i]
    return n_left
