"""Ishwaran-style minimal-depth variable selection for competing-risks forests.

A variable's *minimal depth* in a tree is the depth of the highest (closest
to root) split that uses that variable. Variables never split on receive a
sentinel depth of ``D_T`` where ``D_T`` is the tree's maximum node depth
(Ishwaran et al. 2010, JASA, Eq. (2)).

The selection threshold is the expected minimal depth under the null hypothesis
of no association, computed once from forest-averaged node counts and average
tree depth (Ishwaran et al. 2010, JASA, Theorem 1 / Eq. (1) for the
distribution; Section 3 for the forest-averaged threshold construction).

References
----------
Ishwaran, H., Kogalur, U.B., Gorodeski, E.Z., Minn, A.J., Lauer, M.S. (2010).
"High-dimensional variable selection for survival data."
*Journal of the American Statistical Association* 105(489): 205-217.
-- Theorem 1 / Eq. (1): per-tree null distribution of minimal depth.
-- Eq. (2): sentinel convention D_T for never-split variables.
-- Section 3: forest-averaged threshold via l_bar*_d and D_bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "WalkResult",
    "_forest_averaged_threshold",
    "_ishwaran_expected_md",
    "_tree_averaged_threshold",
    "_walk_min_depth",
    "compute_minimal_depth",
]


@dataclass
class WalkResult:
    """Per-tree output of :func:`_walk_min_depth`."""

    min_depth_per_feature: np.ndarray  # (n_features,) int32, sentinel = D_T
    internal_nodes_per_depth: np.ndarray  # (D_internal_max + 1,) int64
    max_depth: int  # D_T = max depth of any node in the tree


def _walk_min_depth(tree, n_features: int) -> WalkResult:
    """Per-tree minimal-depth walker. Dispatches on tree type via isinstance.

    Returns a :class:`WalkResult` with three arrays:

    - ``min_depth_per_feature`` : ``int32`` of shape ``(n_features,)``;
      depth of highest split using each feature, or ``D_T`` (sentinel per
      Ishwaran et al. 2010, JASA, Eq. (2)) if unused.
    - ``internal_nodes_per_depth`` : ``int64`` of length ``D_internal + 1``;
      count of internal (non-leaf) nodes at each depth.
    - ``max_depth`` : int; depth of the deepest node (leaf or internal).
    """
    from comprisk._hist_tree import HistTreeNode
    from comprisk._tree import RefTreeNode
    from comprisk._tree_flat import FlatTree

    if isinstance(tree, FlatTree):
        return _walk_flat(tree, n_features)
    if isinstance(tree, (HistTreeNode, RefTreeNode)):
        return _walk_recursive(tree, n_features)
    raise TypeError(f"_walk_min_depth: unsupported tree type {type(tree).__name__}")


def _walk_flat(tree, n_features: int) -> WalkResult:
    SENTINEL = np.iinfo(np.int32).max  # interim, replaced with D_T
    min_depth = np.full(n_features, SENTINEL, dtype=np.int32)
    L: list[int] = []  # per-depth internal-node histogram, grown on demand
    max_depth = 0
    # iterative DFS; node 0 is root
    stack = [(0, 0)]
    while stack:
        i, d = stack.pop()
        if d > max_depth:
            max_depth = d
        if not tree.is_leaf_flags[i]:
            f = int(tree.features[i])
            if d < min_depth[f]:
                min_depth[f] = d
            while len(L) <= d:
                L.append(0)
            L[d] += 1
            stack.append((int(tree.right_children[i]), d + 1))
            stack.append((int(tree.left_children[i]), d + 1))
    sentinel = np.int32(max_depth)
    min_depth = np.where(min_depth == SENTINEL, sentinel, min_depth).astype(np.int32)
    return WalkResult(
        min_depth_per_feature=min_depth,
        internal_nodes_per_depth=np.asarray(L, dtype=np.int64),
        max_depth=max_depth,
    )


def _walk_recursive(root, n_features: int) -> WalkResult:
    SENTINEL = np.iinfo(np.int32).max
    min_depth = np.full(n_features, SENTINEL, dtype=np.int32)
    L: list[int] = []
    max_depth = 0
    stack = [(root, 0)]
    while stack:
        node, d = stack.pop()
        if d > max_depth:
            max_depth = d
        if not node.is_leaf:
            f = int(node.feature)
            if d < min_depth[f]:
                min_depth[f] = d
            while len(L) <= d:
                L.append(0)
            L[d] += 1
            stack.append((node.right, d + 1))
            stack.append((node.left, d + 1))
    sentinel = np.int32(max_depth)
    min_depth = np.where(min_depth == SENTINEL, sentinel, min_depth).astype(np.int32)
    return WalkResult(
        min_depth_per_feature=min_depth,
        internal_nodes_per_depth=np.asarray(L, dtype=np.int64),
        max_depth=max_depth,
    )


def _ishwaran_expected_md(
    internal_nodes_per_depth: np.ndarray,
    max_depth_T: int,
    n_features: int,
) -> float:
    """Expected minimal depth of any single variable under the null.

    Per Ishwaran et al. (2010, JASA, Theorem 1 / Eq. (1)) and the sentinel
    convention from Eq. (2). For a weak variable the per-depth survival
    probability is ``(1 - 1/p)^L(d)``; the cumulative survival to depth k
    is ``(1 - 1/p)^cumL[k]``. By the standard non-negative integer identity:

        E[Dv] = sum_{k=0..D_T-1} P(Dv > k)
              = sum_{k=0..D_T-1} (1 - 1/p)^cumL[k]

    where the sum has D_T terms (NOT D_T + 1) because Dv is bounded by D_T
    (the deepest leaf), and P(Dv > D_T) = 0 by the sentinel convention Eq. (2).

    For pure stumps (D_T = 0): empty sum, returns 0.0 (every variable has
    Dv = 0 = D_T trivially).

    This function accepts float-valued ``internal_nodes_per_depth`` to support
    forest-averaged node counts l_bar*_d (Section 3).
    """
    p = int(n_features)
    if p <= 1:
        return 0.0
    L = np.asarray(internal_nodes_per_depth, dtype=np.float64)
    D_T = int(max_depth_T)
    if D_T == 0:
        return 0.0
    cumL_partial = np.zeros(D_T, dtype=np.float64)
    n_L = L.shape[0]
    if n_L > 0:
        n_take = min(D_T, n_L)
        cumL_partial[:n_take] = np.cumsum(L[:n_take])
        if n_take < D_T:
            cumL_partial[n_take:] = cumL_partial[n_take - 1]
    log1m = np.log1p(-1.0 / p)
    P_greater = np.exp(cumL_partial * log1m)
    return float(P_greater.sum())


def _forest_averaged_threshold(walk_results: list[WalkResult], n_features: int) -> float:
    """Threshold = E[D*v], the expected minimal depth under the null, from
    forest-averaged node counts.

    Construction (Ishwaran et al. 2010 JASA, Section 3; restated as Definition 2
    in Ishwaran et al. 2011 SADM): a variable is "noisy" if its forest-averaged
    minimal depth exceeds the mean of the null minimal-depth distribution. That
    mean is evaluated once from the forest-averaged node-count profile
    ``l_bar*_d`` and the average tree depth ``D_bar`` — i.e. average the geometry
    first, then compute E[D] once (as opposed to averaging per-tree thresholds).

    The 2010 paper uses *only* this forest-averaged threshold (Section 3); a
    tree-averaged variant is a later randomForestSRC software addition, exposed
    as ``max.subtree(conservative=FALSE)`` and made the rfSRC DEFAULT (it runs
    slightly larger). comprisk follows the paper's construction; neither the
    paper nor rfSRC labels one as "recommended". (Measured on follic:
    forest-averaged 1.800 < tree-averaged 1.822, matching the rfSRC docs.)

    Implementation:
    1. l_bar*_d = mean across trees of L_d (count of internal nodes at depth d).
       Trees with no nodes at depth d contribute 0.
    2. D_bar = mean across trees of D_T, rounded to nearest int.
    3. Plug into _ishwaran_expected_md once.

    Note: ``D_bar`` uses Python's ``round()`` (round-half-to-even) on the
    mean tree depth. Half-integer means like 2.5 round to 2, not 3.
    """
    n_trees = len(walk_results)
    if n_trees == 0:
        return 0.0
    # Pad each tree's L to a common max depth, then average
    max_L_len = max((wr.internal_nodes_per_depth.shape[0] for wr in walk_results), default=0)
    if max_L_len == 0:
        return 0.0
    L_matrix = np.zeros((n_trees, max_L_len), dtype=np.float64)
    for i, wr in enumerate(walk_results):
        n_L = wr.internal_nodes_per_depth.shape[0]
        if n_L > 0:
            L_matrix[i, :n_L] = wr.internal_nodes_per_depth
    L_bar = L_matrix.mean(axis=0)  # shape (max_L_len,)
    D_bar = round(float(np.mean([wr.max_depth for wr in walk_results])))
    return _ishwaran_expected_md(L_bar, D_bar, n_features)


def _tree_averaged_threshold(walk_results: list[WalkResult], n_features: int) -> float:
    """Threshold = mean over trees of each tree's own E[D*v] (tree-averaging).

    The opposite aggregation order to :func:`_forest_averaged_threshold`:
    compute the expected null minimal depth *per tree* from that tree's own
    node-count profile and depth, then average those per-tree thresholds.
    Because E[D] is nonlinear in the node-count profile, this generally
    differs from the forest-averaged value (Jensen).

    This is the aggregation randomForestSRC uses for
    ``max.subtree(conservative=FALSE)`` (its default). Note rfSRC additionally
    applies a ``-0.5`` "liberal" guard to that value; comprisk does not
    replicate that ad-hoc adjustment (it is not in Ishwaran et al. 2010), so
    this returns the plain tree-averaged threshold.
    """
    if not walk_results:
        return 0.0
    per_tree = [
        _ishwaran_expected_md(wr.internal_nodes_per_depth, wr.max_depth, n_features)
        for wr in walk_results
    ]
    return float(np.mean(per_tree))


def compute_minimal_depth(
    forest,
    *,
    threshold: str = "md",
    aggregation: str = "forest",
    return_extra: bool = False,
) -> pd.DataFrame:
    """Ishwaran-style minimal-depth variable selection.

    Per-variable minimal depth is averaged empirically across trees; a variable
    is selected when its forest-averaged minimal depth is at or below the
    expected null minimal depth (Ishwaran et al. 2010, JASA, Section 3).

    Parameters
    ----------
    forest : CompetingRiskForest
        Fitted forest (``trees_`` populated).
    threshold : {"md"}, default "md"
        Selection threshold rule. Only mean-minimal-depth ``"md"`` is supported.
    aggregation : {"forest", "tree"}, default "forest"
        How the expected null minimal depth is aggregated across trees.

        * ``"forest"`` (default) — *forest-averaged*: average the node-count
          geometry across trees (``l_bar*_d``, ``D_bar``), then compute the
          expected minimal depth once. This is the construction in Ishwaran
          et al. (2010) Section 3, and equals randomForestSRC's
          ``max.subtree(conservative=TRUE)``.
        * ``"tree"`` — *tree-averaged*: compute the expected minimal depth per
          tree from each tree's own geometry, then average. This is the
          aggregation randomForestSRC uses by default
          (``max.subtree(conservative=FALSE)``). Note rfSRC additionally
          applies a ``-0.5`` "liberal" guard to that value which comprisk does
          **not** replicate (it is an ad-hoc software adjustment, not in the
          paper), so ``"tree"`` here is the plain tree-averaged threshold.

        Because the expected minimal depth is nonlinear in the node-count
        profile, the two differ (Jensen); ``"forest"`` is the more stable,
        paper-faithful default. Variable *rankings* are unaffected by the
        choice — only the scalar threshold (hence the selected set near the
        boundary) shifts.
    return_extra : bool, default False
        If True, append ``min_depth_q25``, ``min_depth_q75``,
        ``frac_trees_used`` columns for diagnostic plots.

    Returns
    -------
    pandas.DataFrame
        Sorted ascending by ``mean_min_depth``. Columns:
        ``feature``, ``mean_min_depth``, ``threshold``, ``selected``.

    Note on rfSRC parity (measured on follic, ntree=500). The forest-averaged
    E[D] *formula* implemented here is numerically identical to rfSRC's own
    forest-averaged threshold (``max.subtree(..., conservative=TRUE)``) — the
    Ishwaran survival product is the same; we verified Δ ≈ 4e-4 on identical
    node counts. The threshold *scalar* still differs from a default rfSRC run
    for two reasons, neither of which is the averaging formula:

    1. rfSRC *defaults* to tree-averaging (``conservative=FALSE``); the
       forest-averaged default here corresponds to rfSRC ``conservative=TRUE``
       (pass ``aggregation="tree"`` to switch comprisk to tree-averaging).
    2. Under non-equivalence config the two libraries grow different-sized trees
       (comprisk's are shallower — ~21 vs ~33 internal nodes/tree on follic), and
       the threshold is geometry-derived, so it shifts with tree size. This
       dominates the gap; the threshold-averaging method does not.

    Variable *rankings* are robust to both (Spearman 1.0 on follic). For numeric
    alignment use ``equivalence='rfsrc'`` with matched ``min_samples_split=2*nodesize``,
    ``min_samples_leaf=1``, ``max_depth=None``.
    """
    if threshold != "md":
        raise ValueError(
            f"threshold must be 'md' (got {threshold!r}); other methods are not yet supported."
        )
    if aggregation not in ("forest", "tree"):
        raise ValueError(f"aggregation must be 'forest' or 'tree'; got {aggregation!r}")

    p = forest.n_features_in_
    feature_names = forest._importance_feature_names()
    trees = forest.trees_
    n_trees = len(trees)
    if n_trees == 0:
        raise ValueError("forest has no trees; refit with n_estimators >= 1")

    walk_results = [_walk_min_depth(tree, p) for tree in trees]
    md_matrix = np.stack([wr.min_depth_per_feature for wr in walk_results], axis=0)
    mean_md = md_matrix.mean(axis=0)
    if aggregation == "forest":
        thr = _forest_averaged_threshold(walk_results, p)
    else:
        thr = _tree_averaged_threshold(walk_results, p)
    # A variable is used in a tree when its minimal depth is below that tree's
    # never-used sentinel (the tree's depth). A variable no tree splits on is
    # never selected, even when every tree is a stump and all depths are 0.
    per_tree_sentinel_arr = np.array([wr.max_depth for wr in walk_results], dtype=np.int64)
    used = md_matrix < per_tree_sentinel_arr[:, None]
    selected = (mean_md <= thr) & used.any(axis=0)

    data: dict = {
        "feature": feature_names,
        "mean_min_depth": mean_md.astype(np.float64),
        "threshold": np.full(p, thr, dtype=np.float64),
        "selected": selected,
    }
    if return_extra:
        data["min_depth_q25"] = np.quantile(md_matrix, 0.25, axis=0)
        data["min_depth_q75"] = np.quantile(md_matrix, 0.75, axis=0)
        data["frac_trees_used"] = used.mean(axis=0)
    out = pd.DataFrame(data).sort_values("mean_min_depth", kind="mergesort").reset_index(drop=True)
    return out
