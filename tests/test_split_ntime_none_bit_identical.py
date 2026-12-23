"""Regression guard: ``split_ntime=None`` tree-building output must be stable.

``ANCHOR_SHA256`` is a digest of ``walk_tree()`` over every tree in the forest:
split features, split bin indices and each leaf's CIF table in pre-order. It
moves only when tree building changes, not when the pickle schema or fitted
attributes change. ``test_parallel_equivalence`` checks the same trees within
one run; this is the cross-version guard for default-mode trees.

Through 0.8.1 the anchor was the SHA-256 of the whole pickled forest, which had to
be re-pinned for every schema or storage change (see git history of this file).
The original tree digest used the same fit that reproduced the last pickle
anchor (``3532d3ef..``), so it describes the same trees.
The CIF correction changed 328 entries in 5 leaves. To derive the new
digest from the previous fit, set each probability above 1 to 1 before the
walk. All 50 trees retain the same splits and raw counts.
Setting a CIF to exactly 1 once one cause has exhausted the risk set
changed a further 228 entries in 4 leaves, each 1 or 2 ulps below 1. To
derive this digest from the previous one, apply that rule to the counts.
The exact split rule changed 10 of the 50 trees. Of the 146 nodes it
compared exactly, 10 chose differently from the first float maximum: 9
exact ties, which now go to the candidate tried first, and 1 node whose
best statistic is exactly zero, which is now a leaf.
"""

from __future__ import annotations

import hashlib

import numpy as np

from comprisk import CompetingRiskForest
from tests._tree_walkers import walk_tree

ANCHOR_SHA256 = "3a80445ae84139debfffaf9a7d604c80d9b61e7c25674a04b7a7eacf559a6906"


def _fit_forest() -> CompetingRiskForest:
    rng = np.random.default_rng(0)
    n, p = 2000, 10
    X = rng.normal(size=(n, p))
    time = rng.exponential(1.0, size=n) + 0.1
    event = rng.integers(0, 3, size=n)
    # Pin cpu: defensive anchor against a future v1.1 auto→cuda flip
    # (GPU produces different trees by design — DFS vs BFS node order).
    return CompetingRiskForest(
        n_estimators=50,
        max_depth=6,
        random_state=0,
        n_jobs=1,
        mode="default",
        split_ntime=None,
        device="cpu",
        # Pin swr (= the pre-SUN-83 bootstrap=True default) so this digest stays
        # anchored to tree-building behavior under split_ntime=None, independent
        # of the SUN-83 sampling-default change (swr full-n -> swor 0.632n).
        samptype="swr",
    ).fit(X, time, event)


def _trees_digest(forest: CompetingRiskForest) -> str:
    walks = [walk_tree(t) for t in forest.trees_]
    return hashlib.sha256(repr(walks).encode()).hexdigest()


def test_split_ntime_none_matches_anchor_digest() -> None:
    digest = _trees_digest(_fit_forest())
    assert digest == ANCHOR_SHA256, (
        f"tree digest drift: got {digest}, expected {ANCHOR_SHA256}. "
        "split_ntime=None tree building must be stable."
    )
