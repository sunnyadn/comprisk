"""Histogram split search kernels for default-mode trees.

- ``_node_histograms`` accumulates per-feature per-bin per-cause histograms
  of event counts and a stratified at-risk array over the node's samples.
- ``find_best_split_hist_batched`` scores every cut of every feature
  (composite log-rank or cause-specific log-rank) with bounds on the exact
  statistic, and chooses by the exact rule of ``_split_decision``.
- ``resolve_histogram_split`` settles exactly the nodes that the bounds
  cannot, with the candidates of ``_feature_candidates``. The GPU kernels
  use it too.

Composite log-rank matches the reference-mode formula in ``_splits.py``:
pooled standardized across causes (``(Σ_k num_k)^2 / Σ_k var_k``) with
Lau-inclusive at-risk (subjects who had a competing-cause event stay in
the cause-k risk set).
"""

from __future__ import annotations

import numpy as np
from numba import njit, objmode

from comprisk._split_decision import (
    exact_statistic,
    select,
    select_in_int64,
    side_key,
    stat_bounds,
)


@njit(cache=True, nogil=True)
def _node_histograms(
    bin_indices_node: np.ndarray,  # (n_node, k) uint8
    time_indices_node: np.ndarray,  # (n_node,) int32
    event_node: np.ndarray,  # (n_node,) int64
    n_bins: int,
    n_causes: int,
    n_time_bins: int,
):
    n_node, k = bin_indices_node.shape
    event_hist = np.zeros((k, n_bins, n_causes, n_time_bins), dtype=np.uint32)
    # n_at[f, b, t] = count of samples in feature f / bin b at exactly time t
    n_at = np.zeros((k, n_bins, n_time_bins), dtype=np.uint32)
    # n_bin[f, b] = every sample in feature f / bin b, including those censored
    # before the first grid time (at risk nowhere, but still in the node).
    n_bin = np.zeros((k, n_bins), dtype=np.uint32)

    for i in range(n_node):
        for f in range(k):
            n_bin[f, bin_indices_node[i, f]] += 1
        t = time_indices_node[i]
        if t < 0:  # censored before the first grid time: never at risk
            continue
        e = event_node[i]
        for f in range(k):
            b = bin_indices_node[i, f]
            n_at[f, b, t] += 1
            if e > 0:
                event_hist[f, b, e - 1, t] += 1

    # at_risk[f, b, t] = sum over s >= t of n_at[f, b, s] (reverse cumsum)
    at_risk = np.zeros((k, n_bins, n_time_bins), dtype=np.uint32)
    for f in range(k):
        for b in range(n_bins):
            if n_bin[f, b] == 0:
                continue
            running = np.uint32(0)
            for t in range(n_time_bins - 1, -1, -1):
                running += n_at[f, b, t]
                at_risk[f, b, t] = running
    return event_hist, at_risk, n_bin


@njit(cache=True, nogil=True)
def _feature_candidates(
    event_hist: np.ndarray,  # (n_bins, n_causes, n_time_bins)
    at_risk_hist: np.ndarray,  # (n_bins, n_time_bins)
    samples_per_bin: np.ndarray,  # (n_bins,) every sample, at risk or not
    min_samples_leaf: int,
    candidate_mask: np.ndarray,  # (n_bins - 1,) bool
    rule: int,  # 0 = logrankCR (Lau-inclusive, pooled), 1 = logrank (standard, one cause)
    cause: int,
):
    """Every eligible cut of one feature as arrays ``(bins, stat, lo, hi, nonzero)``.
    A cut with the same left side as an earlier one (empty bins between) and a
    cut with zero variance are left out; neither can be the first best split."""
    n_bins, n_causes, n_time_bins = event_hist.shape
    k_idx = cause - 1
    n_terms = n_time_bins * (n_causes if rule == 0 else 1)

    at_risk_total = at_risk_hist.sum(axis=0).astype(np.float64)
    d_k_total = event_hist.sum(axis=0).astype(np.float64)
    d_any_total = d_k_total.sum(axis=0)

    # Lau-inclusive parent at-risk per cause:
    # nPinc_q[t] = at_risk_total[t] + cumsum_{s<t}(d_any_total[s] - d_k_total[q, s])
    at_risk_total_inc = np.empty((n_causes, n_time_bins), dtype=np.float64)
    if rule == 0:
        for q in range(n_causes):
            cumsum = 0.0
            for t in range(n_time_bins):
                at_risk_total_inc[q, t] = at_risk_total[t] + cumsum
                cumsum += d_any_total[t] - d_k_total[q, t]

    at_risk_left = np.zeros(n_time_bins, dtype=np.float64)
    d_k_left = np.zeros((n_causes, n_time_bins), dtype=np.float64)
    d_any_left = np.zeros(n_time_bins, dtype=np.float64)
    at_risk_left_inc = np.empty((n_causes, n_time_bins), dtype=np.float64)

    out_bin = np.empty(n_bins, dtype=np.int64)
    out_stat = np.empty(n_bins, dtype=np.float64)
    out_lo = np.empty(n_bins, dtype=np.float64)
    out_hi = np.empty(n_bins, dtype=np.float64)
    out_nz = np.empty(n_bins, dtype=np.bool_)
    n_out = 0

    n_node = int(samples_per_bin.sum())
    n_left_running = 0
    last_n_left = -1

    for b in range(n_bins - 1):
        # Running prefix sums advance whether or not this boundary is a
        # candidate, since later boundaries depend on them.
        if samples_per_bin[b] > 0:
            n_left_running += samples_per_bin[b]
            at_risk_left += at_risk_hist[b]
            d_k_left += event_hist[b]

        if not candidate_mask[b]:
            continue
        n_right_running = n_node - n_left_running
        if n_left_running < min_samples_leaf or n_right_running < min_samples_leaf:
            continue
        if n_left_running == last_n_left:
            continue  # same left side as the previous cut
        last_n_left = n_left_running

        num_sum = 0.0
        var_sum = 0.0
        magnitude = 0.0
        if rule == 0:
            for t in range(n_time_bins):
                d_any_left[t] = 0.0
                for k in range(n_causes):
                    d_any_left[t] += d_k_left[k, t]
            for q in range(n_causes):
                cumsum = 0.0
                for t in range(n_time_bins):
                    at_risk_left_inc[q, t] = at_risk_left[t] + cumsum
                    cumsum += d_any_left[t] - d_k_left[q, t]
            # The histogram iterates over the global time grid, so some
            # times have no one at risk at this node; d is 0 there too.
            for k in range(n_causes):
                for t in range(n_time_bins):
                    if at_risk_total[t] == 0.0:
                        continue
                    arinc_t = at_risk_total_inc[k, t]
                    arlinc_t = at_risk_left_inc[k, t]
                    d_t = d_k_total[k, t]
                    dl_t = d_k_left[k, t]
                    expected = d_t * arlinc_t / arinc_t
                    num_sum += dl_t - expected
                    magnitude += dl_t + expected
                    if at_risk_total[t] >= 2.0:
                        var_sum += (
                            d_t
                            * arlinc_t
                            * (arinc_t - arlinc_t)
                            * (arinc_t - d_t)
                            / (arinc_t * arinc_t * (arinc_t - 1.0))
                        )
        else:
            for t in range(n_time_bins):
                ar_t = at_risk_total[t]
                if ar_t == 0.0:
                    continue
                d_t = d_k_total[k_idx, t]
                dl_t = d_k_left[k_idx, t]
                arl_t = at_risk_left[t]
                expected = d_t * arl_t / ar_t
                num_sum += dl_t - expected
                magnitude += dl_t + expected
                if ar_t >= 2.0:
                    var_sum += (
                        d_t * arl_t * (ar_t - arl_t) * (ar_t - d_t) / (ar_t * ar_t * (ar_t - 1.0))
                    )

        if var_sum <= 0.0:
            continue  # each variance term is >= 0, so the exact variance is 0
        stat, lo, hi, nz = stat_bounds(num_sum, var_sum, magnitude, n_terms)
        out_bin[n_out] = b
        out_stat[n_out] = stat
        out_lo[n_out] = lo
        out_hi[n_out] = hi
        out_nz[n_out] = nz
        n_out += 1

    return out_bin[:n_out], out_stat[:n_out], out_lo[:n_out], out_hi[:n_out], out_nz[:n_out]


@njit(cache=True, nogil=True)
def _sum_sorted(parts: np.ndarray, n: int) -> float:
    """Sum ``parts[:n]`` in ascending order, sorting in place.

    Floating-point addition is not associative, so a sum over causes taken in
    cause-number order changes in its last bits when the causes are
    renumbered; with exactly tied candidate splits that flips the choice.
    Summing in value order makes the result independent of the numbering.
    """
    for i in range(1, n):  # insertion sort: n_causes is small
        v = parts[i]
        j = i - 1
        while j >= 0 and parts[j] > v:
            parts[j + 1] = parts[j]
            j -= 1
        parts[j + 1] = v
    total = 0.0
    for i in range(n):
        total += parts[i]
    return total


@njit(cache=True, nogil=True)
def _left_counts(at_risk, event_hist, f, b, times, rule, cause_idx, out):
    """Left at-risk and counted events of cut ``b`` of feature ``f`` at ``times``,
    into ``out``: the counts the statistic depends on (see ``side_key``)."""
    n_causes = event_hist.shape[2]
    j = 0
    for t in times:
        a = 0
        for bb in range(b + 1):
            a += at_risk[f, bb, t]
        out[j] = a
        j += 1
        for k in range(n_causes):
            if rule == 1 and k != cause_idx:
                continue
            d = 0
            for bb in range(b + 1):
                d += event_hist[f, bb, k, t]
            out[j] = d
            j += 1


@njit(cache=True, nogil=True)
def _one_statistic(
    at_risk, event_hist, cand_f, cand_b, cand_hi, cand_nz, n_cand, floor, rule, cause
):
    """Index of the first candidate with ``hi >= floor`` when all such candidates
    have the same left counts at the event times, up to mirroring, and one is
    certainly not zero; else -1. Such candidates tie exactly (``side_key``), so the
    first wins without exact arithmetic."""
    n_causes = event_hist.shape[2]
    cause_idx = cause - 1
    d_total = event_hist[0].sum(axis=0)  # [cause, time], the same for every feature
    d_rule = d_total.sum(axis=0) if rule == 0 else d_total[cause_idx]
    times = np.flatnonzero(d_rule)
    width = len(times) * (1 + (n_causes if rule == 0 else 1))
    total = np.empty(width, dtype=np.int64)
    _left_counts(at_risk, event_hist, 0, event_hist.shape[1] - 1, times, rule, cause_idx, total)
    first = -1
    nonzero = False
    ref = np.empty(width, dtype=np.int64)
    cur = np.empty(width, dtype=np.int64)
    for i in range(n_cand):
        if not (cand_hi[i] > 0.0 and cand_hi[i] >= floor):
            continue
        if first < 0:
            first = i
            _left_counts(at_risk, event_hist, cand_f[i], cand_b[i], times, rule, cause_idx, ref)
        else:
            _left_counts(at_risk, event_hist, cand_f[i], cand_b[i], times, rule, cause_idx, cur)
            same = True
            mirror = True
            for j in range(width):
                if cur[j] != ref[j]:
                    same = False
                if cur[j] != total[j] - ref[j]:
                    mirror = False
            if not (same or mirror):
                return -1
        if cand_nz[i]:
            nonzero = True
    return first if nonzero else -1


@njit(cache=True, nogil=True, fastmath=True)
def find_best_split_hist_batched(
    X_binned: np.ndarray,  # (n_node, mtry) uint8
    t_idx: np.ndarray,  # (n_node,) int32
    event: np.ndarray,  # (n_node,) int64
    n_bins: int,
    n_causes: int,
    n_time_bins: int,
    min_samples_leaf: int,
    splitrule_code: int,  # 0=logrankCR, 1=logrank
    cause: int,  # 1-indexed (used only for logrank)
    candidate_mask: np.ndarray,  # (mtry, n_bins - 1) bool
):
    """Fused across-feature histogram + split-scan kernel.

    splitrule_code: 0 = logrankCR (pooled composite, Lau-inclusive)
                    1 = logrank   (cause-specific, standard at-risk)

    Returns (best_feature_selected, best_bin, best_stat), chosen by the exact
    rule of ``_split_decision``; best_feature_selected = -1 if no valid split.
    """
    n_node, mtry = X_binned.shape

    event_hist, at_risk, n_bin = _node_histograms(
        X_binned, t_idx, event, n_bins, n_causes, n_time_bins
    )

    # Running left-side accumulators, reset per feature.
    at_risk_left = np.zeros(n_time_bins, dtype=np.float64)
    d_k_left = np.zeros((n_causes, n_time_bins), dtype=np.float64)
    d_any_left = np.zeros(n_time_bins, dtype=np.float64)
    at_risk_left_inc = np.empty((n_causes, n_time_bins), dtype=np.float64)
    at_risk_total_inc = np.empty((n_causes, n_time_bins), dtype=np.float64)
    num_parts = np.empty(n_causes, dtype=np.float64)
    var_parts = np.empty(n_causes, dtype=np.float64)

    best_f = -1
    best_b = 0
    best_s = 0.0
    best_lo = 0.0
    best_hi = 0.0
    best_nz = False
    others_hi = 0.0
    feat_hi = np.zeros(mtry, dtype=np.float64)
    cause_idx = cause - 1
    n_terms = n_time_bins * (n_causes if splitrule_code == 0 else 1)
    mag_parts = np.empty(n_causes, dtype=np.float64)
    cand_f = np.empty(mtry * (n_bins - 1), dtype=np.int64)
    cand_b = np.empty(mtry * (n_bins - 1), dtype=np.int64)
    cand_s = np.empty(mtry * (n_bins - 1), dtype=np.float64)
    cand_hi = np.empty(mtry * (n_bins - 1), dtype=np.float64)
    cand_nz = np.empty(mtry * (n_bins - 1), dtype=np.bool_)
    n_cand = 0

    for f in range(mtry):
        at_risk_total = at_risk[f].sum(axis=0).astype(np.float64)
        d_k_total = event_hist[f].sum(axis=0).astype(np.float64)
        d_any_total = d_k_total.sum(axis=0)

        if splitrule_code == 0:
            for q in range(n_causes):
                cumsum = 0.0
                for t in range(n_time_bins):
                    at_risk_total_inc[q, t] = at_risk_total[t] + cumsum
                    cumsum += d_any_total[t] - d_k_total[q, t]

        at_risk_left.fill(0.0)
        d_k_left.fill(0.0)
        samples_per_bin = n_bin[f]
        n_left_running = 0
        last_n_left = -1

        for b in range(n_bins - 1):
            if samples_per_bin[b] > 0:
                n_left_running += samples_per_bin[b]
                at_risk_left += at_risk[f, b]
                d_k_left += event_hist[f, b]

            if not candidate_mask[f, b]:
                continue

            n_right_running = n_node - n_left_running
            if n_left_running < min_samples_leaf or n_right_running < min_samples_leaf:
                continue
            if n_left_running == last_n_left:
                continue  # same left side as the previous cut
            last_n_left = n_left_running

            if splitrule_code == 0:
                for t in range(n_time_bins):
                    d_any_left[t] = 0.0
                    for k in range(n_causes):
                        d_any_left[t] += d_k_left[k, t]
                for q in range(n_causes):
                    cumsum = 0.0
                    for t in range(n_time_bins):
                        at_risk_left_inc[q, t] = at_risk_left[t] + cumsum
                        cumsum += d_any_left[t] - d_k_left[q, t]

                # Per-cause sums combined in value order, so the statistic
                # does not depend on how the causes are numbered.
                for k in range(n_causes):
                    num_k = 0.0
                    var_k = 0.0
                    mag_k = 0.0
                    for t in range(n_time_bins):
                        if at_risk_total[t] == 0.0:
                            continue
                        arinc_t = at_risk_total_inc[k, t]
                        arlinc_t = at_risk_left_inc[k, t]
                        d_t = d_k_total[k, t]
                        dl_t = d_k_left[k, t]
                        expected = d_t * arlinc_t / arinc_t
                        num_k += dl_t - expected
                        mag_k += dl_t + expected
                        if at_risk_total[t] >= 2.0:
                            var_k += (
                                d_t
                                * arlinc_t
                                * (arinc_t - arlinc_t)
                                * (arinc_t - d_t)
                                / (arinc_t * arinc_t * (arinc_t - 1.0))
                            )
                    num_parts[k] = num_k
                    var_parts[k] = var_k
                    mag_parts[k] = mag_k
                num_sum = _sum_sorted(num_parts, n_causes)
                var_sum = _sum_sorted(var_parts, n_causes)
                magnitude = _sum_sorted(mag_parts, n_causes)
            else:
                num_sum = 0.0
                var_sum = 0.0
                magnitude = 0.0
                for t in range(n_time_bins):
                    # One at risk: the term d - d * 1 / 1 is exactly zero.
                    if at_risk_total[t] < 2.0:
                        continue
                    d_t = d_k_total[cause_idx, t]
                    dl_t = d_k_left[cause_idx, t]
                    ar_t = at_risk_total[t]
                    arl_t = at_risk_left[t]
                    expected = d_t * arl_t / ar_t
                    num_sum += dl_t - expected
                    magnitude += dl_t + expected
                    var_sum += (
                        d_t * arl_t * (ar_t - arl_t) * (ar_t - d_t) / (ar_t * ar_t * (ar_t - 1.0))
                    )
            if not var_sum > 0.0:
                continue  # each variance term is >= 0, so the exact variance is 0
            stat_total, lo, hi, nz = stat_bounds(num_sum, var_sum, magnitude, n_terms)
            cand_f[n_cand] = f
            cand_b[n_cand] = b
            cand_s[n_cand] = stat_total
            cand_hi[n_cand] = hi
            cand_nz[n_cand] = nz
            n_cand += 1
            if hi > feat_hi[f]:
                feat_hi[f] = hi
            if stat_total > best_s:
                if best_f >= 0 and best_hi > others_hi:
                    others_hi = best_hi
                best_s = stat_total
                best_b = b
                best_f = f
                best_lo = lo
                best_hi = hi
                best_nz = nz
            elif hi > others_hi:
                others_hi = hi

    if best_nz and others_hi < best_lo:
        return best_f, best_b, best_s
    if best_f < 0 and others_hi == 0.0:
        return -1, 0, 0.0
    # The bounds cannot decide. Candidates with the same counts tie exactly;
    # otherwise compare the candidates still in question exactly.
    floor = best_lo if best_nz else 0.0
    i = _one_statistic(
        at_risk, event_hist, cand_f, cand_b, cand_hi, cand_nz, n_cand, floor, splitrule_code, cause
    )
    if i < 0:
        i = select_in_int64(
            at_risk, event_hist, cand_f, cand_b, cand_hi, n_cand, floor, splitrule_code, cause
        )
        if i == -1:
            return -1, 0, 0.0
    if i >= 0:
        return cand_f[i], cand_b[i], cand_s[i]
    # The integers could overflow: use Python's, which hold the GIL.
    n_open = 0
    open_features = np.empty(mtry, dtype=np.int64)
    for f in range(mtry):
        if feat_hi[f] > 0.0 and feat_hi[f] >= floor:
            open_features[n_open] = f
            n_open += 1
    return _resolve_exactly(
        X_binned,
        t_idx,
        event,
        n_bins,
        n_causes,
        n_time_bins,
        min_samples_leaf,
        splitrule_code,
        cause,
        candidate_mask,
        open_features[:n_open],
    )


def resolve_histogram_split(
    event_hist, at_risk, n_bin, cand_mask, min_samples_leaf, rule, cause, features=None
):
    """Exact ``(feature, bin, stat)`` from a node's histograms (``at_risk`` reverse
    cumulative over time), or ``(-1, 0, 0.0)``. ``features`` lists the rows that
    can still win, in scan order."""
    event_hist = np.asarray(event_hist)
    at_risk = np.asarray(at_risk)
    n_bin = np.asarray(n_bin)
    n_causes = event_hist.shape[2]
    weights = None
    if rule == 1:
        weights = [0] * n_causes
        weights[cause - 1] = 1
    if features is None:
        features = range(event_hist.shape[0])
    totals = {}
    candidates = []
    for f in features:
        bins, stat, lo, hi, nonzero = _feature_candidates(
            event_hist[f],
            at_risk[f],
            n_bin[f],
            min_samples_leaf,
            np.ascontiguousarray(cand_mask[f]),
            rule,
            cause,
        )
        for i in range(len(bins)):
            nz = True if nonzero[i] else None
            candidates.append(((int(f), int(bins[i])), float(stat[i]), lo[i], hi[i], nz))

    def counts(ident):
        f, b = ident
        if f not in totals:
            totals[f] = (
                at_risk[f].sum(axis=0, dtype=np.int64),
                event_hist[f].sum(axis=0, dtype=np.int64),
            )
        A, d = totals[f]
        AL = at_risk[f, : b + 1].sum(axis=0, dtype=np.int64)
        dl = event_hist[f, : b + 1].sum(axis=0, dtype=np.int64)
        return A, AL, d, dl

    def exact_of(ident):
        A, AL, d, dl = counts(ident)
        return exact_statistic(rule, A, AL, d, dl, weights)

    def key_of(ident):
        A, AL, d, dl = counts(ident)
        if rule == 1:
            d, dl = d[cause - 1], dl[cause - 1]
        return side_key(AL, A, dl, d)

    chosen = select(candidates, exact_of, key_of)
    if chosen is None:
        return -1, 0, 0.0
    (f, b), stat = chosen
    return f, b, stat


def _resolve_node(X_binned, t_idx, event, n_bins, n_causes, n_time_bins, *args):
    """Python side of ``_resolve_exactly``: rebuild the node's histograms and
    choose exactly."""
    event_hist, at_risk, n_bin = _node_histograms(
        X_binned, t_idx, event.astype(np.int64), n_bins, n_causes, n_time_bins
    )
    min_samples_leaf, rule, cause, cand_mask, features = args
    return resolve_histogram_split(
        event_hist, at_risk, n_bin, cand_mask, min_samples_leaf, rule, cause, features
    )


@njit(cache=True)
def _resolve_exactly(
    X_binned,
    t_idx,
    event,
    n_bins,
    n_causes,
    n_time_bins,
    min_samples_leaf,
    rule,
    cause,
    candidate_mask,
    features,
):
    """Exact choice for a node whose bounds overlap. Holds the GIL only here;
    without ``nogil`` itself, so callers that release the GIL keep doing so."""
    with objmode(f="int64", b="int64", stat="float64"):
        f, b, stat = _resolve_node(
            X_binned,
            t_idx,
            event,
            n_bins,
            n_causes,
            n_time_bins,
            min_samples_leaf,
            rule,
            cause,
            candidate_mask,
            [int(x) for x in features],
        )
    return f, b, stat
