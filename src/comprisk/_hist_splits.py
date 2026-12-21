"""Histogram split search kernels and wrapper for default-mode trees.

The jitted kernels:

- ``_node_histograms`` accumulates per-feature per-bin per-cause histograms
  of event counts and a stratified at-risk array over the node's samples.
- ``_feature_candidates`` and ``_scan_feature`` score one feature's cuts
  (composite log-rank or cause-specific log-rank) with bounds on the exact
  statistic; ``find_best_split_hist_batched`` does every feature at once.

Every search chooses by the exact rule of ``_split_decision``.

Composite log-rank matches the reference-mode formula in ``_splits.py``:
pooled standardized across causes (``(Σ_k num_k)^2 / Σ_k var_k``) with
Lau-inclusive at-risk (subjects who had a competing-cause event stay in
the cause-k risk set).  See
``docs/superpowers/specs/2026-04-18-p2.5-logrankcr-derivation.md``.

``find_best_split_hist`` is the Python entry point used by the tree builder.
"""

from __future__ import annotations

import os

import numpy as np
from numba import njit, objmode

from comprisk._split_decision import resolve_histogram_split, stat_bounds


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
def _scan_feature(
    event_hist, at_risk_hist, samples_per_bin, min_samples_leaf, candidate_mask, rule, cause
):
    """Floating-point best cut of one feature: ``(bin, stat, lo, hi, nonzero,
    others_hi)``, where ``others_hi`` bounds every other cut. ``bin`` is -1
    when no cut has a positive statistic."""
    bins, stat, lo, hi, nz = _feature_candidates(
        event_hist,
        at_risk_hist,
        samples_per_bin,
        min_samples_leaf,
        candidate_mask,
        rule,
        cause,
    )
    best = -1
    others_hi = 0.0
    for i in range(len(bins)):
        if stat[i] > (stat[best] if best >= 0 else 0.0):
            if best >= 0 and hi[best] > others_hi:
                others_hi = hi[best]
            best = i
        elif hi[i] > others_hi:
            others_hi = hi[i]
    if best < 0:
        return -1, 0.0, 0.0, 0.0, False, others_hi
    return bins[best], stat[best], lo[best], hi[best], nz[best], others_hi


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
    a_total = at_risk[0].sum(axis=0)
    n_t = 0
    for t in range(d_total.shape[1]):
        hit = d_total[cause_idx, t] > 0
        if rule == 0:
            hit = d_total[:, t].sum() > 0
        if hit:
            n_t += 1
    times = np.empty(n_t, dtype=np.int64)
    j = 0
    for t in range(d_total.shape[1]):
        hit = d_total[cause_idx, t] > 0
        if rule == 0:
            hit = d_total[:, t].sum() > 0
        if hit:
            times[j] = t
            j += 1
    width = n_t * (1 + (n_causes if rule == 0 else 1))
    total = np.empty(width, dtype=np.int64)
    j = 0
    for t in times:
        total[j] = a_total[t]
        j += 1
        for k in range(n_causes):
            if rule == 1 and k != cause_idx:
                continue
            total[j] = d_total[k, t]
            j += 1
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

    # Histograms across all mtry features in a single sample pass.
    event_hist = np.zeros((mtry, n_bins, n_causes, n_time_bins), dtype=np.uint32)
    n_at = np.zeros((mtry, n_bins, n_time_bins), dtype=np.uint32)
    n_bin = np.zeros((mtry, n_bins), dtype=np.uint32)  # see _node_histograms
    for i in range(n_node):
        for f in range(mtry):
            n_bin[f, X_binned[i, f]] += 1
        t = t_idx[i]
        if t < 0:  # censored before the first grid time: never at risk
            continue
        e = event[i]
        for f in range(mtry):
            b = X_binned[i, f]
            n_at[f, b, t] += 1
            if e > 0:
                event_hist[f, b, e - 1, t] += 1

    at_risk = np.zeros((mtry, n_bins, n_time_bins), dtype=np.uint32)
    for f in range(mtry):
        for b in range(n_bins):
            running = np.uint32(0)
            for t in range(n_time_bins - 1, -1, -1):
                running += n_at[f, b, t]
                at_risk[f, b, t] = running

    # Running left-side accumulators, reallocated per feature.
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
        # d_any_left is overwritten every inner-loop iteration (per-bin, per-t)
        # before use, so a per-feature fill would be dead.
        samples_per_bin = n_bin[f]
        n_left_running = 0
        last_n_left = -1

        for b in range(n_bins - 1):
            n_left_running += samples_per_bin[b]
            at_risk_left += at_risk[f, b]
            d_k_left += event_hist[f, b]
            for t in range(n_time_bins):
                d_any_left[t] = 0.0
                for k in range(n_causes):
                    d_any_left[t] += d_k_left[k, t]

            if not candidate_mask[f, b]:
                continue

            n_right_running = n_node - n_left_running
            if n_left_running < min_samples_leaf or n_right_running < min_samples_leaf:
                continue
            if n_left_running == last_n_left:
                continue  # same left side as the previous cut
            last_n_left = n_left_running

            if splitrule_code == 0:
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
    if i >= 0:
        return cand_f[i], cand_b[i], cand_s[i]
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


def _observed_bins_sorted_ascending(column: np.ndarray, n_bins: int) -> np.ndarray:
    """Return the sorted distinct bin values observed in a uint8 column.

    Bincount over ``n_bins`` slots is ``O(n)`` vs ``O(n log n)`` sort.
    Output is always sorted ascending because ``np.flatnonzero`` walks the
    counts array in index order. Return dtype is ``int64`` (``np.flatnonzero``'s
    native output); the result is per-call scratch and never persisted, so the
    uint8 bin-index convention does not apply here. Keeping int64 avoids a
    measured ~15% slowdown on the downstream ``mask[chosen] = True`` fancy
    index (numpy fancy-index fast path is native integer only).

    Parameters
    ----------
    column : np.ndarray
        1-D array of dtype ``uint8``. All values must lie in ``[0, n_bins)``;
        guaranteed by the caller because ``_binning.py`` caps bin indices at
        ``n_bins - 1``.
    n_bins : int
        Bincount length. Matches the forest's bin-count hyperparameter.
    """
    return np.flatnonzero(np.bincount(column, minlength=n_bins))


def _nsplit_draw_mask(
    valid_candidates: np.ndarray,
    nsplit: int,
    n_bins: int,
    rng,
    skip_rng_when_all_used: bool,
) -> np.ndarray:
    """Build the nsplit candidate mask for one feature.

    When ``skip_rng_when_all_used`` is True AND the feature has at most
    ``nsplit + 1`` unique values, rfSRC takes a deterministic branch
    that evaluates every candidate without consuming any stream-B draws.
    Matching this is required for bit-identity under
    ``rng_mode='rfsrc_aligned'`` -- skipping the RNG here keeps stream
    state aligned for the next mtry draw. Default ``False`` preserves
    the legacy numpy-mode behavior (always call ``rng.choice``).
    """
    mask = np.zeros(n_bins - 1, dtype=np.bool_)
    if skip_rng_when_all_used and nsplit >= len(valid_candidates):
        mask[valid_candidates] = True
        return mask
    k = min(nsplit, len(valid_candidates))
    trace_path = os.environ.get("CRFOREST_TRACE")
    if trace_path and hasattr(rng, "stream"):
        # Replicate rfSRC's SWOR on a 1-based position vector (sworVector)
        # for log-format parity: rfSRC's "b" in nsplit_pick logs the value
        # at the drawn slot in sworVector (the position of the picked
        # threshold within the node's sorted uniques, 1-based).
        with open(trace_path, "a") as tfp:
            tfp.write(f"nsplit_start a={len(valid_candidates) + 1} b={k}\n")
            swor = list(range(1, len(valid_candidates) + 1))  # 1-based positions
            swor_size = len(swor)
            picked_positions: list[int] = []
            for _ in range(k):
                u = rng.stream.next()
                tfp.write(f"ran1B val={u:.10f}\n")
                slot_1 = int(np.ceil(u * swor_size))
                if slot_1 < 1:
                    slot_1 = 1
                elif slot_1 > swor_size:
                    slot_1 = swor_size
                pos = swor[slot_1 - 1]
                picked_positions.append(pos)
                tfp.write(f"nsplit_pick a={slot_1} b={pos}\n")
                swor[slot_1 - 1] = swor[swor_size - 1]
                swor_size -= 1
            # valid_candidates is sorted ascending; position i (1-based) -> valid_candidates[i-1].
            chosen = np.asarray(
                [valid_candidates[p - 1] for p in picked_positions],
                dtype=np.int64,
            )
    else:
        chosen = rng.choice(valid_candidates, size=k, replace=False)
    mask[chosen] = True
    return mask


def find_best_split_hist(
    X_binned_node: np.ndarray,
    time_indices_node: np.ndarray,
    event_node: np.ndarray,
    selected_features: np.ndarray,
    n_bins: int,
    n_causes: int,
    n_time_bins: int,
    min_samples_leaf: int,
    *,
    splitrule: str = "logrankCR",
    cause: int = 1,
    nsplit: int = 0,
    rng: np.random.RandomState | None = None,
    use_batched: bool = False,
    skip_nsplit_rng_when_deterministic: bool = False,
) -> tuple[int, int, float]:
    """Python entry for histogram split search.

    ``splitrule="logrankCR"`` uses the pooled composite (Lau-inclusive)
    kernel; ``splitrule="logrank"`` uses the cause-specific
    (standard at-risk) kernel with the given ``cause``.

    ``nsplit > 0`` activates random split-point subsampling: for each
    candidate feature, ``nsplit`` distinct observed bin indices are drawn
    without replacement from the set of unique bins present at the node,
    excluding the maximum bin (splitting at max leaves an empty right
    child). Matches rfSRC's sampling-without-replacement semantics for
    candidate split values. Requires ``rng``. ``nsplit=0`` (default)
    evaluates every boundary.

    ``use_batched=True`` routes to ``find_best_split_hist_batched`` — the
    fused across-feature kernel that pairs with the ``split_ntime``
    coarsening path. Default ``False`` preserves the per-feature path
    for bit-identity with the uncoarsened behaviour.
    """
    if splitrule not in ("logrankCR", "logrank"):
        raise ValueError(f"splitrule must be 'logrankCR' or 'logrank'; got {splitrule!r}")
    if selected_features.ndim != 1:
        raise ValueError("selected_features must be 1-D")
    if X_binned_node.dtype != np.uint8:
        raise ValueError(f"X_binned_node must be uint8; got {X_binned_node.dtype}")
    if time_indices_node.dtype != np.int32:
        raise ValueError(f"time_indices_node must be int32; got {time_indices_node.dtype}")
    if event_node.dtype != np.int64:
        raise ValueError(f"event_node must be int64; got {event_node.dtype}")
    if nsplit < 0:
        raise ValueError(f"nsplit must be >= 0; got {nsplit}")
    if nsplit > 0 and rng is None:
        raise ValueError("nsplit > 0 requires an rng")

    bin_sub = np.ascontiguousarray(X_binned_node[:, selected_features])

    if use_batched:
        mtry = bin_sub.shape[1]
        if nsplit == 0:
            cand_mask = np.ones((mtry, n_bins - 1), dtype=np.bool_)
        else:
            cand_mask = np.zeros((mtry, n_bins - 1), dtype=np.bool_)
            for f in range(mtry):
                observed_bins = _observed_bins_sorted_ascending(bin_sub[:, f], n_bins)
                if len(observed_bins) < 2:
                    continue
                valid = observed_bins[:-1]
                k = min(nsplit, len(valid))
                chosen = rng.choice(valid, size=k, replace=False)
                cand_mask[f, chosen] = True

        splitrule_code = 0 if splitrule == "logrankCR" else 1
        f_sel, bin_idx, stat = find_best_split_hist_batched(
            bin_sub,
            time_indices_node,
            event_node,
            n_bins,
            n_causes,
            n_time_bins,
            min_samples_leaf,
            splitrule_code,
            cause,
            cand_mask,
        )
        if f_sel == -1:
            return -1, 0, 0.0
        return int(selected_features[f_sel]), int(bin_idx), float(stat)

    # --- per-feature path ---
    event_hist, at_risk_hist, n_bin = _node_histograms(
        bin_sub, time_indices_node, event_node, n_bins, n_causes, n_time_bins
    )

    # Shared all-True mask for the nsplit=0 path (allocated once, reused across
    # features). In the nsplit>0 path each feature builds its own sparse mask.
    all_true_mask = np.ones(n_bins - 1, dtype=np.bool_)

    rule = 0 if splitrule == "logrankCR" else 1
    k = len(selected_features)
    masks = np.zeros((k, n_bins - 1), dtype=np.bool_)
    feat_hi = np.zeros(k)
    best_feature_selected = -1
    best_bin = 0
    best_stat = best_lo = best_hi = others_hi = 0.0
    best_nz = False
    for f_sel in range(k):
        if nsplit == 0:
            masks[f_sel] = all_true_mask
        else:
            # Sample `nsplit` distinct observed unique values at the node
            # without replacement, excluding the maximum. Each sampled value
            # is interpreted as a bin boundary (split "bin <= b" goes left).
            # Matches rfSRC's split-candidate sampling semantics.
            observed_bins = _observed_bins_sorted_ascending(bin_sub[:, f_sel], n_bins)
            if len(observed_bins) < 2:
                continue  # no valid split
            valid_candidates = observed_bins[:-1]  # exclude max bin
            masks[f_sel] = _nsplit_draw_mask(
                valid_candidates,
                nsplit,
                n_bins,
                rng,
                skip_rng_when_all_used=skip_nsplit_rng_when_deterministic,
            )

        bin_idx, stat, lo, hi, nz, rest_hi = _scan_feature(
            event_hist[f_sel],
            at_risk_hist[f_sel],
            n_bin[f_sel],
            min_samples_leaf,
            masks[f_sel],
            rule,
            cause,
        )
        feat_hi[f_sel] = max(hi, rest_hi)
        _trace_path = os.environ.get("CRFOREST_TRACE")
        if _trace_path:
            with open(_trace_path, "a") as _tfp:
                _tfp.write(
                    f"feat_stat_CR covariate={int(selected_features[f_sel]) + 1} "
                    f"bin={int(bin_idx)} stat={float(stat):.10f}\n"
                )
        others_hi = max(others_hi, rest_hi)
        if bin_idx >= 0 and stat > best_stat:
            if best_feature_selected >= 0:
                others_hi = max(others_hi, best_hi)
            best_stat, best_bin, best_feature_selected = stat, int(bin_idx), f_sel
            best_lo, best_hi, best_nz = lo, hi, nz
        elif bin_idx >= 0:
            others_hi = max(others_hi, hi)

    if not (best_nz and others_hi < best_lo):
        # The bounds cannot decide: compare the candidates still in question exactly.
        floor = best_lo if best_nz else 0.0
        open_features = [f for f in range(k) if feat_hi[f] > 0.0 and feat_hi[f] >= floor]
        if not open_features:
            return -1, 0, 0.0
        best_feature_selected, best_bin, best_stat = resolve_histogram_split(
            event_hist, at_risk_hist, n_bin, masks, min_samples_leaf, rule, cause, open_features
        )
    if best_feature_selected == -1:
        return -1, 0, 0.0
    return int(selected_features[best_feature_selected]), best_bin, best_stat
