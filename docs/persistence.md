# Saving and loading models

comprisk offers two ways to persist a fitted estimator. Both are lossless:
with the same comprisk version on the same machine, round-tripped predictions
are bit-identical to the in-memory model, enforced by the test suite. For a
forest fitted on a GPU, the last bits may differ, because loading rebuilds its
tables on the CPU.

## `save()` / `load()` — the recommended way to ship a model

```python
model = CompetingRiskForest(n_estimators=500, random_state=42).fit(X, time, event)
model.save("model.crm")

# on the receiving side
import comprisk
model = comprisk.load("model.crm")
```

The file is a zip container of JSON metadata plus raw `.npy` arrays. Two
properties make it the right format for sending models to collaborators:

- **No code execution on load.** Unlike pickle, `comprisk.load` never
  unpickles objects — it reads JSON and arrays
  (`np.load(allow_pickle=False)`). A model file from outside your trust
  boundary cannot run code on your machine.
- **Deterministic bytes.** Saving the same model twice in the same
  environment produces identical files (fixed zip timestamps), so a checksum
  recorded in a manifest stays valid across re-saves. Compressed bytes can
  differ across zlib builds, so verify checksums where the file was written.

`FineGrayRegression` supports the same `save()` / `comprisk.load()` pair.
`save()` covers the default flat-tree forest; reference-mode and
rfsrc-aligned forests (research and cross-library-parity configurations)
persist via pickle instead.

## Pickle / joblib

Standard pickling works as always and remains the right choice for
sklearn-ecosystem plumbing (`joblib` caching, `GridSearchCV`, model
registries that expect pickles). Old pickles from earlier comprisk versions
load without an error. They predict with the current version, so fixes to the
estimators can change their predictions, scores and importance. A forest
pickled by an earlier version drops its cached `feature_importances_` on
load; call `compute_importance` again. The reverse is not checked: a pickle written by a newer
comprisk can load in an older one without an error and predict differently
(a Fine-Gray model fitted by 0.12.0 on covariates far from zero predicts 0 or
NaN cumulative incidence in 0.11.0). `.crm` files carry a format version,
and an older comprisk refuses one it cannot read (0.11.0 refuses every
Fine-Gray model fitted by 0.12.0, and 0.12.0 refuses every one fitted by
this version), so use `.crm` to move models between
comprisk versions. A `.crm` file keeps the trees and their counts, not the
predictions. A forest predicts with the comprisk version that loads it. For
example, a forest saved by this version and loaded by 0.12.0 computes its
cumulative incidence with the 0.12.0 estimators.

Models saved by 0.11.0 load in 0.12.0 without a warning and predict the
values 0.11.0 does on the same machine and numpy build (float64 `exp` can
differ by an ulp between CPUs, in 0.11.0 too). Floating-point errors can
differ: where 0.11.0's cumulative baseline overflowed, it raised under
`np.errstate(over="raise")`, and 0.12.0 returns values. A `FineGrayRegression`,
`PenalizedFineGrayRegression` or `CauseSpecificCox` model fitted by 0.11.0
on a covariate far from zero relative to its spread can carry coefficients
or standard errors off by several percent, and a Fine-Gray model can predict
NaN cumulative incidence while reporting `converged_` True (see the 0.12.0
changelog).
Refit such models with 0.12.0.

## Sizes

Serialized forests are dominated by per-leaf competing-risk curves. comprisk
stores these sparsely and rebuilds the dense representation on load
(bit-identically), so files are far smaller than the in-memory footprint.
Measured on a 20,000-sample, 20-tree synthetic fit (default parameters):

| Serialization | Size | vs old format |
| --- | --- | --- |
| Plain pickle, comprisk ≤ 0.7 (dense state) | 202.8 MB | 1× |
| Plain pickle, compact state | 8.4 MB | 24× |
| Compact state + `joblib.dump(..., compress=("zlib", 3))` | 4.8 MB | 42× |
| `save()` (compact + deflate) | 4.6 MB | 44× |

The ratio grows with forest size. On a real clinical forest (500 trees,
`min_samples_leaf=3`, cohort size in the tens of thousands) whose
dense-state pickle is 33.3 GB, measured 2026-08-17: the compact pickle is 444 MB (75×) and
`save()` lands at 116 MB (287×) — written in 21 s, loaded in 40 s, with
bit-identical round-tripped predictions and unchanged held-out concordance.

Loading rebuilds each tree's leaf CIF table from its sparse counts; this is
a vectorized pass that adds seconds, not minutes, even for forests whose
dense state runs to gigabytes.
