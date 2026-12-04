# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Project rename in 0.3.1**: this package was published as `crforest` for
> 0.1.0 → 0.3.0. From 0.3.1 it is named `comprisk`. All earlier entries
> describe releases that shipped on PyPI as `crforest`; the import path
> `from crforest import …` was the supported form for those versions. See
> the 0.3.1 entry below for the migration recipe.

## [0.10.0] — 2026-12-04

Responses to pyOpenSci review #340 (reviewer 1).

### Added

- `FineGrayRegression`, `PenalizedFineGrayRegression` and `CauseSpecificCox`
  accept the forest's positional call `fit(X, time, event)`. All four
  estimators now have the same `fit(X, time=None, event=None, *, y=None)`
  slots and share one argument parser, so `fit(X, time, event)`,
  `fit(X, time=..., event=...)`, `fit(X, y)` and `fit(X, y=...)` work
  everywhere, and a wrong call gets the same error everywhere.
- The regression estimators check `time` and `event` as the forest does
  (finite, non-negative times and integer event codes). Swapped arrays,
  `fit(X, event, time)`, with fractional times now raise an error that names the
  expected order instead of truncating the times to event codes.
- `FineGrayRegression`, `PenalizedFineGrayRegression` and `CauseSpecificCox`
  have a `score` method (the Wolbers cause-specific C-index of `predict`), so
  `cross_val_score` works on them without `scoring=`, as the README says.
- `FineGrayRegression`, `PenalizedFineGrayRegression` (at the selected lambda)
  and `CauseSpecificCox` emit a `ConvergenceWarning` when the fit stops at
  `max_iter` (`converged_` is `False`).
- Tests that run the README's code blocks and that require an Examples section
  on every public function and estimator.
- CI tests Python 3.10 to 3.13 on every push to `main` and every pull request
  (pushes to `main` ran 3.12 only). Python 3.13 classifier. Coverage is
  uploaded to Codecov, with a README badge.

### Changed

- On the regression estimators `y` is now keyword-only and comes after
  `time` and `event`. `fit(X, y)` and `fit(X, y=...)` are unchanged. A call
  that passed `None` positionally for `y`, such as `fit(X, None, time, event)`,
  must drop the `None`.
- `predict` docstrings say what each estimator returns and where to get
  absolute risk.
- README quickstart builds its own data, with cause-1 risk that depends on
  `X`, so it runs as copied and prints a meaningful C-index. The regression
  section says that `predict` is the linear predictor and points to
  `predict_cumulative_incidence` for absolute risk.
- `oob_score` and `score` docstrings name the index they compute, the Wolbers
  cause-specific C-index, and note that OOB importance uses the Uno IPCW index.
- Paper: DOIs for DeepHit and statsmodels.
- Removed a stale "v0.1" from the `device` docstring.

## [0.9.0] — 2026-12-03

### Fixed

- **`calibration_cr` intervals now account for censoring** (pyOpenSci review
  #340). The per-bin Wilson interval was computed on the raw bin size, so a bin
  where most subjects were censored before the eval time got the same interval
  as a fully followed bin. The default interval is now the one R
  `tidycmprsk::cuminc` reports: the Aalen-Johansen variance on the log(-log)
  scale, checked against tidycmprsk in CI. It widens with censoring, but can
  be much too narrow when most of a bin is censored well before the eval time. Intervals change
  for every bin, including fully followed ones, and are NaN when the observed
  frequency is 0 or 1. Beyond a bin's last observed time the observed frequency
  is now NaN too, as in tidycmprsk, instead of the last value carried forward. `ci_method="conservative"` (also `score_cr(calibration_ci_method=...)`)
  gives Clopper-Pearson limits that count each subject censored before the
  eval time as no target event for the lower limit and as a target event for
  the upper limit, and covers that case too. New column `n_at_risk`, the number
  of bin subjects still under follow-up at the eval time.

- `CumulativeIncidence` returns exactly 1 when every subject has the target
  event. The running sum used to stop a rounding error short of or past 1
  (for example 0.9999999999999999 with six events on distinct days, the same
  value `cmprsk` gives), so the estimate could exceed 1 and the default
  calibration interval came out as [0, 1] instead of NaN.

### Changed

- `gray_test` parity with `cmprsk` is now checked at 1e-12 in CI (was 1e-9 / 1e-10),
  and the README row states that tolerance instead of an untested 1e-14.
- Generative-AI page: states which forest checks run in CI and which are run by
  the maintainer.
- Paper: CRAN DOIs for `cmprsk`, `survival` and `riskRegression`.
- Docstring checks: ruff's `D1` rules now require docstrings on the public API in
  `src/`, and pytest runs the examples in docstrings (`--doctest-modules`).
  Every public function now has a runnable example.

## [0.8.0] — 2026-08-17

### Added

- **`save()` / `comprisk.load()` — pickle-free model persistence** for
  `CompetingRiskForest` (default flat-tree path) and `FineGrayRegression`.
  Single-file zip container of JSON metadata plus raw `.npy` arrays; the
  loader executes no pickled code (`np.load(allow_pickle=False)` throughout),
  so a model file from outside your trust boundary cannot run code on load.
  Output bytes are deterministic (fixed zip timestamps), so manifest
  checksums stay valid across re-saves. Round-tripped predictions are
  bit-identical. See the new *Saving & loading* docs page.
- **`feature_names_in_` on all four estimators** (scikit-learn SLEP007). Fitting
  on a `DataFrame` now records its column names; fitting on a plain array leaves
  the attribute absent, and refitting on an unnamed `X` clears it. Every
  X-consuming predict method — including `shap_values`, where a silent column
  misalignment would corrupt every per-feature attribution — warns when the names
  differ from those seen at fit.
- **`FineGrayRegression` and `CauseSpecificCox` are now `BaseEstimator`s**, so
  `get_params` / `set_params` / `sklearn.base.clone` work and both can be used
  inside `Pipeline` and `GridSearchCV`. Previously `clone()` raised `TypeError`.

### Changed

- **Breaking (pre-1.0):** `PenalizedFineGrayRegression.predict`,
  `predict_cumulative_incidence`, and `coef_at` raise
  `sklearn.exceptions.NotFittedError` instead of `RuntimeError` when called
  before `fit`. `NotFittedError` subclasses both `ValueError` and
  `AttributeError`, so only callers catching `RuntimeError` are affected.
- **Compact serialized state — pickles shrink ~24× (44× via `save()`).**
  `FlatTree` now pickles sparse leaf counts (measured 1-2% non-zero at the
  default `time_grid`) instead of three dense per-leaf grids, drops the leaf
  CIF table (rebuilt bit-identically on load from the counts), and downcasts
  topology arrays; OOB index lists are stored int32. A 20k-sample, 20-tree
  fit drops 202.8 MB → 8.4 MB pickled, or 4.6 MB via `save()`. Motivating
  case: a 500-tree clinical forest, fit on a cohort in the tens of
  thousands of patients, serialized to 33.3 GB —
  too large to ship for external validation, forcing a retrained smaller
  model that gave up measurable concordance; measured with this change, the
  full-fidelity forest pickles at 444 MB (75×) and `save()` lands at
  116 MB (287×, written in 21 s, loaded in 40 s) with zero accuracy loss. Pickles written
  by earlier comprisk versions load unchanged, and round-tripped predictions
  are bit-identical on the default, reference-mode, and rfsrc-aligned paths.

### Fixed

- **`compute_importance()` returns real feature names.** It had always fallen
  back to positional `feature_0`, `feature_1`, … even when the model was fit on a
  named `DataFrame`, because `feature_names_in_` was never populated.
- **`device` is validated in `fit`, not `__init__`.** scikit-learn's estimator
  contract forbids validation in the constructor. `CompetingRiskForest(device=…)`
  and `set_params(device=…)` now accept any value; an invalid one raises
  `ValueError` at `fit` with the same message.
- Predict-time `X` validation is shared across estimators, so the regression
  models' shape errors are now specific rather than merged: a 1-D `X` reports
  `X must be 2-D; got ndim=1` and a wrong width reports `X has wrong n_features:
  expected 3, got 9`, matching what the forest already raised. Still `ValueError`
  — only the message text changed.

## [0.7.1] — 2026-07-07

### Added

- **JOSS manuscript** (`paper/paper.md`, `paper/paper.bib`) for submission to
  the Journal of Open Source Software.
- **Community guidelines**: `CONTRIBUTING.md` (issue reporting, dev setup,
  test/lint commands, PR flow) and `CODE_OF_CONDUCT.md` (Contributor Covenant
  2.1).

### Changed

- Documentation only; no code or API changes since 0.7.0.
- Reconciled the reported `n = 10^6` scaling wall-time to 63 s across the
  benchmark docs (previously an inconsistent 60 s / 122 s).
- `CITATION.cff` now lists the v0.7.0 Zenodo version DOI.

## [0.7.0] — 2026-06-22

### Added

- **Influence-function confidence intervals for the Uno/Wolbers IPCW
  concordance — `concordance_index_ci` and `concordance_index_delta_ci`.**
  Deterministic closed-form variance (Wolbers 2014 / Uno 2011; matches Uno's
  `survC1` perturbation inference and the nonparametric bootstrap to Monte-Carlo
  error) replacing per-script bootstrap loops. `concordance_index_delta_ci`
  gives the paired `C(A) − C(B)` difference, CI, and a two-sided p-value for
  model comparison, with the correlation captured analytically. The censoring
  Kaplan–Meier estimation error is included in the variance; tail stabilisation
  (default `gmin="auto"`, or an explicit `tau`) is required for validity, as for
  Uno/survC1. Optional `transform="logit"` interval improves small-sample
  coverage. Hundreds of times faster than a `B=1000` bootstrap at `n≈10^4`.

### Changed

- **TreeSHAP rewrite — parallel-over-samples, near-linear multicore scaling.**
  `shap_values` now uses an iterative explicit-stack Algorithm-2 kernel
  parallelised with `numba` `prange` over samples (replacing the previous
  thread-pool-over-trees driver, whose Python per-sample loop serialised on the
  GIL and capped scaling at ~4–8 threads). On a 52-core node, full
  20k-sample × 300-tree × depth-20 SHAP runs in ~9.6 min and scales ~linearly
  to all cores; values are bit-identical to the previous kernel (validated to
  2e-15) and bit-identical across thread counts.
- **Breaking (pre-1.0):** `shap_values` parameters after `X` are now
  keyword-only, and it takes an explicit `n_jobs` (default `-1` = all cores)
  instead of silently reusing the forest's fit-time `n_jobs`. Migrate any
  positional `times` / `time_aggregate` calls to keyword form.

## [0.6.0] — 2026-06-04

Aligns per-tree sampling with randomForestSRC and adds finer control over
minimal-depth variable selection. **Breaking (pre-1.0):** the
`CompetingRiskForest(bootstrap=...)` boolean is removed in favour of
rfsrc-style `samptype` / `sampsize`, and the default per-tree sample changes
from full bootstrap to without-replacement 0.632·n (see migration below).
Also corrects the penalized Fine-Gray SCAD/MCP proximal update.

### Added

- `forest.minimal_depth(aggregation=...)` — choose how the selection threshold
  is aggregated across trees. `"forest"` (default) is the forest-averaged
  construction of Ishwaran et al. 2010 JASA Section 3 (average the node-count
  geometry, then compute E[md] once); `"tree"` computes E[md] per tree then
  averages, matching randomForestSRC's default (`max.subtree(conservative=FALSE)`),
  minus rfSRC's ad-hoc `-0.5` liberal guard, which is not replicated. The
  forest-averaged default is unchanged — only the scalar threshold differs
  between the two; variable rankings do not.

### Changed

- **Breaking (pre-1.0): `CompetingRiskForest` replaces the `bootstrap`
  boolean with rfsrc-style `samptype` + `sampsize`** (SUN-83). `samptype`
  is `"swor"` (without replacement) or `"swr"` (with replacement);
  `sampsize` is an `int` (absolute), `float` in `(0, 1]` (fraction of
  `n`), `callable(n) -> int`, or `None` (type default). The **new default
  is `samptype="swor", sampsize=None` → `round(0.632 * n)`**, matching
  randomForestSRC's default (`samptype="swor"`, `sampsize = x * .632`).
  This changes out-of-box behavior from the previous full bootstrap; pin
  `samptype="swr"` to recover it. Migration: `bootstrap=True` →
  `samptype="swr"`; `bootstrap=False` → `samptype="swor", sampsize=1.0`
  (a full-`n` `"swor"` draw uses every row once in original order — no RNG
  consumed, empty OOB — so it stays bit-identical to rfSRC
  `samp=matrix(1L, ...)`). No compatibility shim is provided.
- OOB-dependent methods (`predict_oob_risk`, `oob_score`, OOB
  `compute_importance`) now require an out-of-bag set — i.e. `"swr"` or
  `"swor"` with `sampsize < n` — rather than the old `bootstrap=True`.
  The default `swor` 0.632n leaves ~37% OOB, so OOB importance works
  out of the box.

### Fixed

- `PenalizedFineGrayRegression`: the SCAD/MCP proximal (firm-thresholding)
  update now uses Breheny & Huang's general-`v` form (Eq. 3.7) instead of the
  `v = 1` special case, correcting the coefficient path when the per-coordinate
  curvature `v` ≠ 1.

### Notes

- The minimal-depth selection threshold is geometry-derived (Ishwaran
  2010), so it automatically tracks the new per-tree sample size: a
  smaller `sampsize` yields shallower trees and a higher expected-minimal-
  depth threshold (regression-tested).

## [0.5.0] — 2026-05-12

Adds penalized variable selection for Fine-Gray regression — the first
such estimator in the Python competing-risks ecosystem (SUN-73) — and a
large speedup to the forest's cause-specific TreeSHAP (SUN-74).

### Added

- `PenalizedFineGrayRegression` — penalized variable selection for the
  Fine-Gray subdistribution-hazards model (SUN-73), the first such
  estimator in the Python competing-risks ecosystem. Cyclic coordinate
  descent on the IPCW-weighted partial (pseudo-)likelihood with
  soft-/firm-thresholding updates, warm-started along a data-driven
  `lambda` path from `lambda_max` (the smallest value zeroing every
  penalized coefficient) down to `lambda_min_ratio * lambda_max`.
  Penalties: LASSO, ridge, elastic-net (`l1_ratio` blend), MCP
  (Zhang 2010) and SCAD (Fan & Li 2001). Reuses the v0.4 Fine-Gray IPCW
  machinery (no materialized Geskus expansion). `cv=K` selects `lambda`
  by the Verweij–van Houwelingen cross-validated partial-likelihood
  deviance (`lambda_min_`, `lambda_1se_`), with `n_jobs` parallelizing the
  CV folds; otherwise BIC over the path.
  Sandwich SEs along the path follow Fu et al. (2017). sklearn-compatible
  (`BaseEstimator`; `fit` / `predict` / `predict_cumulative_incidence`;
  `coef_path_`, `lambdas_`, `bic_path_`, …). Matches R `crrp::crrp()`
  (Fu et al. 2017) coefficients **and** sandwich SEs along the full path
  to ≤ 3e-6 on `pbc` (n = 276) and `follic` (n = 541) for LASSO / MCP /
  SCAD; the `lambda → 0` limit reproduces `FineGrayRegression` to ≤ 1e-3.
- `CompetingRiskForest.shap_values(time_aggregate="sum" | "trapezoid")`
  (SUN-74) — "risk-score" SHAP that collapses the time axis to one scalar
  per cause *before* the attribution, returning
  `(n_samples, n_features, n_causes)`. Because SHAP is linear in the leaf
  value, `shap_values(time_aggregate="sum")` equals
  `shap_values().sum(axis=2)` but is computed without ever materialising
  the per-time-point tensor — much faster and lighter. `"sum"` sums the
  CIF over the grid (`times` if given, else `unique_times_`); `"trapezoid"`
  uses the trapezoidal integral (grid-spacing aware).

### Changed

- `CompetingRiskForest.shap_values()` is dramatically faster (SUN-74),
  with no change in output (additivity and bit-exact agreement with
  `shap.TreeExplainer` at a fixed `(cause, time)` slice are preserved).
  The TreeSHAP recursion now emits only the *structural* per-`(leaf,
  feature)` weights; the `(n_causes, n_times)` leaf tensors are folded
  back in by a single BLAS matmul per tree (`phi = W @ leaf_table_2d`),
  taking the `n_causes * n_times` factor out of the hot recursion. When a
  small `times=` subset (or a `time_aggregate`) is requested the leaf
  table is projected/reduced *before* the matmul. Two further fixes: the
  recursion's scratch path-arrays are now sized by tree height rather than
  node count (they were over-allocated by ~10^4x on deep, wide trees — the
  dominant cost), and per-tree contributions are reduced in worker-local
  accumulators instead of one full-array `+=` per tree; `covers` and the
  baseline are cached on the (flattened) tree so repeated `shap_values`
  calls don't recompute them. Measured ~14× on an 80-tree depth-15 forest
  (n_test = 500: 171 s → 12 s); the gain grows with tree size and with how
  few `times=` are requested — on the trees in a real 75 k-row, 500-tree
  CHF model (~25 k leaves each) the prior implementation was ~7.8 s/row.
- The `shap_explain` example (`examples/shap_explain.py`) is now an
  interactive marimo notebook (still a plain, git-friendly `.py`) with
  sliders for forest size and the subject under inspection; adds an
  `examples` optional-dependency group (`marimo`, `matplotlib`).

## [0.4.0] — 2026-05-11

Broadens comprisk from "CR random forest" to a CR toolkit: the four
canonical CR regression / non-parametric methods (Fine-Gray, Aalen-
Johansen, Gray's test, cause-specific Cox — SUN-45), exact TreeSHAP for
the forest (SUN-43), and a CR-aware model-evaluation harness with time-
dependent AUC / Brier / IBS / iAUC and quantile-decile calibration data
(SUN-60, SUN-64).

### Added

- `FineGrayRegression` — proportional subdistribution-hazards regression
  (Fine & Gray 1999) via IPCW-weighted Breslow partial likelihood with
  Newton-Raphson + Armijo line search. Mathematically equivalent to
  Geskus (2011)'s expanded-data + weighted-Cox formulation but without
  the row-blowup. Matches `R cmprsk::crr()` defaults to floating-point
  noise on three reference datasets (synth, pbc, follic): max |Δβ| =
  1.4e-15, max |Δlog-lik| = 6.6e-12.
- `FineGrayRegression(robust_se=True)` returns a per-subject score-residual
  cluster sandwich; agrees with `cmprsk`'s IPCW-corrected sandwich SE to
  ~3 digits per Geskus 2011 (Therneau, R `survival::finegray` docs).
  Worst-case observed Δse = 4.07e-04 (within the 1e-3 acceptance bar).
- `FineGrayRegression.predict_cumulative_incidence(X, times=)` — predicted
  CIF curves under the cmprsk closed-form
  `F(t|x) = 1 - exp(-Λ̂_0(t) * exp(x'β))`.
- `CumulativeIncidence` — non-parametric Aalen-Johansen estimator
  (Aalen 1978; Aalen & Johansen 1978) with optional group stratification
  and the Pepe (1991) Greenwood-corrected pointwise variance.
  Independent implementation; bit-identical (atol 1e-9) to
  `R cmprsk::cuminc()` on grouped synthetic and follic.
- `CauseSpecificCox` — standard Cox PH on `Surv(time, event == cause)`
  with cause-specific censoring of competing events. Matches
  `R survival::coxph(method="breslow")` to 1e-9 on pbc and follic.
- `gray_test` — Gray's K-sample test for cumulative incidence functions
  (Gray 1988). Independent implementation derived from the paper plus
  counting-process martingale theory; matches `R cmprsk::cuminc()$Tests`
  (statistic and p-value) to floating-point noise on grouped synthetic
  and follic-by-clinstg fixtures.
- `CompetingRiskForest.shap_values(X)` — exact cause-specific TreeSHAP
  attributions (Lundberg et al. 2018, Algorithm 2; O(L·D²) per tree)
  returning `(shap, base)` of shape `(n, p, n_times, n_causes)`;
  attributions + baseline reconstruct the CIF (additivity). numba+nogil
  per-tree kernel, parallel over the ensemble. New private module
  `comprisk._shap`.
- `score_cr` — CR-aware model evaluation: IPCW-weighted time-dependent
  AUC and Brier score (Uno-style censoring correction under competing
  risks), plus integrated AUC (iAUC) and integrated Brier score (IBS),
  with optional bootstrap confidence intervals. One-call replacement for
  the AUC/Brier block of `R riskRegression::Score()` in CR mode; takes a
  dict of named candidate models. Returns a `ScoreResult` dataclass.
- `calibration_cr` (also reachable via `score_cr(..., calibration_at=)`)
  — tidy / long-form quantile-decile calibration table per
  `(model, time, bin)`: predicted bin midpoint, Aalen-Johansen empirical
  CIF on the bin's subjects, and a per-bin Wilson 95% interval. One-call
  replacement for `R riskRegression::plotCalibration(method="quantile",
  q=10)`; per-bin observed frequency matches the R reference within
  5.55e-16 on the pbc held-out fold.
- Test fixtures: `tests/cross_check_cmprsk.R` /
  `tests/cross_check_calibration.R` (R-side reference generators),
  `tests/fixtures/cmprsk_*`, `cuminc_*`, `csc_*`, `gray_*`, `calib_pbc.csv`
  (committed CSV reference fits).

### Fixed

- `CumulativeIncidence(cause_codes=[k])` silently overestimated the
  cause-`k` CIF (and got the variance wrong) when the data contained
  events outside `cause_codes`: the Kaplan-Meier survival decrement was
  summed only over the requested causes, hiding competing events from the
  at-risk dynamics. The recursion now always runs over every observed
  cause; `cause_codes` only selects which curves are returned.
  `cause_codes=None` is unchanged (SUN-71).

## [0.3.1] — 2026-05-04

Project rename and reposition. Code is identical to 0.3.0; this release
exists to claim the new package name on PyPI, broaden the package scope
beyond "competing-risks Random Forest" to "Python toolkit for competing
risks," and announce the v0.4 roadmap (Fine-Gray subdistribution-hazard
regression + stand-alone Aalen-Johansen CIF + Gray's K-sample test +
cause-specific Cox PH).

### Changed

- **Package renamed `crforest` → `comprisk`.** `pip install comprisk`,
  `from comprisk import CompetingRiskForest`. The `crforest` PyPI package
  is deprecated with a pointer to `comprisk`; the GitHub URL
  `github.com/sunnyadn/crforest` auto-redirects to
  `github.com/sunnyadn/comprisk`.
- README rewritten to lead with the CR-toolkit framing and add an explicit
  Roadmap section.
- pyproject `description` rewritten to match the new framing.
- `CITATION.cff` title and abstract updated; version bumped to 0.3.1.

### Migration

```python
# before (crforest 0.1.0 – 0.3.0)
from crforest import CompetingRiskForest

# after (comprisk ≥ 0.3.1)
from comprisk import CompetingRiskForest
```

API surface is unchanged; the rename is a one-line sed across user code.

## [0.3.0] — 2026-05-03

Adds Ishwaran-style minimal-depth variable selection. Partner-blocked
feature (SUN-42); ships ahead of SHAP support (SUN-43).

### Added

- `CompetingRiskForest.minimal_depth(threshold='md', return_extra=False) -> pd.DataFrame`
  — variable selection via mean minimal split depth across the forest, with
  the forest-averaged null-distribution threshold from Ishwaran et al.
  (2010, JASA, "High-Dimensional Variable Selection for Survival Data",
  Theorem 1 + Section 3).
- Sentinel for unused variables follows the paper's Eq. (2) convention
  (depth = D(T), the deepest leaf depth in the tree). The threshold is
  computed once from forest-averaged ℓ̄_d and D̄ per Section 3, not as a
  per-tree mean — matching the paper's recommendation. `randomForestSRC`'s
  default `max.subtree` aggregation is tree-averaged and produces a
  different numeric threshold; variable rankings tend to agree.
- Works on all three tree backends (default `FlatTree`,
  `equivalence='rfsrc'` `HistTreeNode`, `mode='reference'` `RefTreeNode`).
- Bit-equivalent ranking + per-feature mean minimal depth values vs
  `randomForestSRC::max.subtree(max.order=1)` under `equivalence='rfsrc'`
  with matched fit config (`bootstrap=False`, `min_samples_split=2*nodesize`,
  `min_samples_leaf=1`, `max_depth=None`). Verified on the bundled `follic`
  dataset (oracle: `tests/fixtures/rfsrc_var_select_follic.json`); per-tree
  trees are bit-identical at ntree=100. Note: the threshold *scalar* differs
  because comprisk implements the paper's forest-averaged threshold
  (Section 3) while rfSRC defaults to tree-averaged; rankings agree.
- Known limitation: `bootstrap=True` retains a residual ~0.003 p95 ΔCIF
  (RNG stream B shift); SUN-44 tracks the fix.

## [0.2.0] — 2026-05-02

Performance + scope expansion. Single-machine fit is ~6–7× faster than
0.1.2 on real EHR-shaped data; cross-library speedup vs randomForestSRC
is now anchored on real-cohort matched-pair benchmarks (CHF n=75k,
SEER n=238k) instead of synthetic Gaussian data.

### Added

- `predict_oob_risk()` and `oob_score()` on `CompetingRiskForest`,
  exposing the existing per-tree OOB infrastructure for out-of-bag risk
  prediction and OOB-based hyperparameter selection (no inner CV
  required). Drops fits-per-candidate from 3 to 1 in forest-internal
  hyperparameter tuning, with outer-val C-index equivalent to 3-fold CV
  within ±0.001 across folds.
- Real-cohort matched-pair benchmark harnesses:
  - SEER breast cancer 2010–2015, n=238 057 / p=17, paired with rfSRC
    (`validation/comparisons/seer_path_b.py`,
    `_seer_path_b_rfsrc.R`, `validation/gen_seer_breast.py`,
    `validation/comparisons/SEER_README.md`).
  - n75k path-b matched-pair (CHF cohort, n=75 278 / p=58),
    reproducible across mac M4 / i7-WSL2 / HPC Xeon.
- `bench/` subtree: aligned vs-rfSRC reference benchmark scripts
  (R + Python) and results CSV.
- Scaling-curve figure (`docs/figures/scaling_curve.svg`) plus
  reproducible generator (`validation/figures/scaling_curve.py`).
- Profiling helper `validation/profile_fit.py` (RSS + wall + per-stage
  timing).
- Tests: `test_estimators.py` (sklearn estimator interface) and
  `test_oob_predict_score.py` (OOB API contract).
- `CITATION.cff` for canonical citation metadata.

### Changed

- Per-leaf Aalen–Johansen prediction is now vectorized — eliminates the
  previous ntree cliff at large forests. Single-machine fit on the
  partner CHF feature-selection workload is ~6–7× faster than 0.1.2
  with bit-identical outputs (validated fold-5 outer-val C-index
  unchanged at 0.8650 to four decimal places).
- Cross-library perf claim revised to honest real-data band. README
  headline now reads "10–22× faster than randomForestSRC on real
  EHR-shaped data" with per-cohort breakdown (CHF 14–22× across three
  machines; SEER 11.6× on HPC). The previous synthetic-Gaussian
  ~200–375× headline is supplementary; that workload doesn't represent
  clinical-EHR feature mixes.
- README split into a tight homepage + `docs/benchmarks.md` for the
  deep tables.
- Project status bumped pre-alpha → alpha
  (`Development Status :: 3 - Alpha`).

### Fixed

- pyproject `description` field updated from the stale "4.5–6× faster"
  tagline to match the current README headline (same bug class as the
  v0.1.1 README fix — corrected at the source this time).
- Validation scripts pass CI ruff lint (`seer_path_b.py`,
  `gen_seer_breast.py`).

## [0.1.2] — 2026-04-28

### Changed

- PyPI license metadata now uses the PEP 639 SPDX expression
  (`license = "Apache-2.0"` + explicit `license-files = ["LICENSE", "NOTICE"]`)
  instead of the legacy `license = { file = "LICENSE" }` form, which
  caused the entire Apache-2.0 license body to be dumped into the
  rendered `License:` field on the PyPI project page. Drops the now-
  redundant `License :: OSI Approved :: Apache Software License`
  classifier per PEP 639. Bumps build requirement to `hatchling>=1.27`
  for SPDX support.

### Note

This release is also the first one Zenodo archives — the GitHub-Zenodo
integration was enabled after 0.1.1, so 0.1.0 and 0.1.1 do not have
DOIs. Cite v0.1.2 (or later) as the canonical reference.

## [0.1.1] — 2026-04-28

### Fixed

- README tagline cited "5–7× faster than randomForestSRC", inconsistent
  with the Highlights bullet ("4.5–6×") and the pyproject Summary
  metadata that already shipped the corrected number. README tagline
  now matches.

## [0.1.0] — 2026-04-27

Initial public release. Pre-alpha; API may change before 1.0.

### Added

- **`CompetingRiskForest`** — scikit-learn-compatible competing-risks
  random forest. Two split modes (`mode="default"`: histogram with
  uint8-binned features; `mode="reference"`: pure-NumPy exact splitting)
  and two split rules (`splitrule="logrankCR"` composite competing-risks
  log-rank with Lau-inclusive at-risk, and `splitrule="logrank"`
  cause-specific log-rank with optional `cause_weights`).
- **sklearn drop-in surface** — `fit(X, y)` and `score(X, y)` accept the
  scikit-survival-style structured ``y`` (build via ``Surv.from_arrays(event,
  time)``); the legacy ``fit(X, time, event)`` form keeps working.
  ``predict(X)`` aliases ``predict_risk(X, cause=1)`` so the estimator
  drops into ``cross_val_score`` / ``KFold`` / ``Pipeline`` without a
  wrapper.
- **Predict API** — `predict_cif`, `predict_chf`, `predict_risk`, `score`.
  Cumulative incidence (Aalen-Johansen) and cumulative hazard
  (Nelson-Aalen) tables are materialised lazily on first predict from
  per-leaf integer event/at-risk counts; right-continuous step
  interpolation onto user-supplied times.
- **Permutation variable importance** (`compute_importance`) — OOB
  Breiman or held-out, scored with the Uno IPCW C-index. Returns a
  DataFrame with per-cause and composite columns. Bit-equivalent across
  `n_jobs` for a fixed `random_state`.
- **Concordance metrics** (`comprisk.metrics`) — Wolbers cause-specific
  C-index, Uno IPCW weights with ESS-truncation gating, and Uno IPCW
  cause-specific C-index for competing risks.
- **rfSRC equivalence preset** — `equivalence="rfsrc"` reproduces
  randomForestSRC's per-tree mtry/nsplit RNG stream and exposes the
  `inbag_` attribute for `bootstrap="by.user"` paired fits.
- **Thread-parallel fit** — `n_jobs` parallelises tree building over
  joblib threads in default mode (numba split kernel releases the GIL);
  fit output is bit-identical across `n_jobs` for a fixed `random_state`.
- **Coarse-grid split search** — `split_ntime` parameter coarsens the
  log-rank time grid for split selection while leaves keep the full
  grid for CIF/CHF output. Default `10`.
- **CUDA preview** — optional `device="cuda"` backend for default-mode
  fitting via the `comprisk[gpu]` extra (cupy + CUDA 12). Faster only at
  low feature count today; full GPU rewrite scheduled for v1.1.

### Performance (v0.1 reference workload)

Same-machine benchmark, real CHF cohort with HF/death competing risks
(n=75 000, p=58, ntree=100, 24-thread CPU): comprisk **22.5 s** vs
randomForestSRC 111.7 s = **4.96× faster** at tied HF Harrell C-index
(0.8642 vs 0.8643). Apples-to-apples vs rfSRC's best `ntime` config:
**6.13× faster**. UKB-scale feasibility check (n=1 000 000) completes in
122 s on commodity CPU.

### Documentation

- README with runnable Quickstart.
- `docs/quickstart.md` — data format, prediction shapes, scoring,
  cross-validation, VIMP, performance levers, GPU preview, rfSRC
  migration recipe.
- `docs/REFERENCES.md` — algorithmic provenance with full paper
  citations (Park-Miller, Bays-Durham, Numerical Recipes, Knuth,
  Wolbers 2009, Uno 2011, Cole & Hernán 2008, Kaplan-Meier 1958,
  Breiman 2001, Ishwaran 2008/2014).
- `docs/equivalence-vs-rfsrc.md` — cross-library validation methodology.
- `docs/prd.md` — product requirements scope through v1.0.

### License

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
