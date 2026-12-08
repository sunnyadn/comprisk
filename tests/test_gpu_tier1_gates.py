"""Tier 1 accuracy gates for the GPU backend (spec §3).

Spec ref: docs/superpowers/specs/2026-04-25-c-gpu-sprint-design.md §3.

Three Tier 1 gates from the spec:
  1. Synthetic planted-signal AUC on a held-out set, within 0.03 of the
     oracle (this file)
  2. 12-axis OOB VIMP correctness vs rfSRC — environment-bound
     (rpy2 + /tmp/rfsrc_patched_lib); tracked via
     validation/alignment/vimp_perm_replay.py. NOT exercised here because
     the GPU path is the cuda flat-tree default; VIMP correctness is an
     algorithm-level invariant validated separately.
  3. equivalence='rfsrc' preset all green — preset path is HistTreeNode
     (CPU only, untouched by Plan 2). Validated by
     tests/test_equivalence_preset.py (9/9 PASS).

This file lands gate 1 on the cuda backend. One feature drives the
cause-1 hazard against a constant cause-2 hazard, so which cause occurs
first depends on it. On held-out subjects a well-fit forest's
predict_risk(cause=1) must rank cause-1 events above the rest nearly as well
as the true probability does. (An earlier version drew the cause independently
of the features, so no score could reach its 0.95 threshold; pyOpenSci
review #340.)
"""

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_gpu_synthetic_planted_signal_auc():
    """Held-out AUC of predict_risk(cause=1) for the cause-1 indicator is
    within 0.03 of the oracle AUC of the true cause-1 probability."""
    from sklearn.metrics import roc_auc_score

    from comprisk import CompetingRiskForest

    rng = np.random.default_rng(0)
    n, p = 6000, 10
    X = rng.uniform(size=(n, p))
    lin = 6.0 * (X[:, 3] - 0.5)  # signal in feature 3 only
    t1 = rng.exponential(np.exp(-lin))  # cause-1 hazard exp(lin)
    t2 = rng.exponential(1.0, n)  # cause-2 hazard 1
    tc = rng.exponential(4.0, n)
    time = np.minimum.reduce([t1, t2, tc])
    event = np.where((t1 <= t2) & (t1 <= tc), 1, np.where(t2 <= tc, 2, 0))
    train = np.arange(n) < 4000
    test = ~train
    y = (event[test] == 1).astype(np.int32)

    oracle = roc_auc_score(y, 1.0 / (1.0 + np.exp(-lin[test])))  # P(cause 1 before cause 2)
    f = CompetingRiskForest(n_estimators=100, device="cuda", random_state=0).fit(
        X[train], time[train], event[train]
    )
    auc = roc_auc_score(y, f.predict_risk(X[test], cause=1))
    assert oracle > 0.85  # the design carries a real signal
    assert auc >= oracle - 0.03, f"held-out AUC {auc:.4f} vs oracle {oracle:.4f}"
