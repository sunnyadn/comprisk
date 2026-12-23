# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Project rename in 0.3.1**: this package was published as `crforest` for
> 0.1.0 → 0.3.0. From 0.3.1 it is named `comprisk`. All earlier entries
> describe releases that shipped on PyPI as `crforest`; the import path
> `from crforest import …` was the supported form for those versions. See
> the 0.3.1 entry below for the migration recipe.

## [Unreleased]

## [0.13.1] — 2026-12-23

### Fixed

- Fitting on many cores is faster than in 0.13.0. When two splits were
  too close for floating point, 0.13.0 compared them in Python, one
  thread at a time. Small nodes now do this in compiled code.
  On a cohort of 75,278 patients and 58 features (100 trees, 32 threads),
  fitting took 4.5 s in 0.12.0, 6.5 s in 0.13.0 and now takes 4.4 s. The
  predictions are identical to 0.13.0.

## [0.13.0] — 2026-12-23

### Changed (results can change)

What to do with results from 0.12.0:

- Refit forests that use `cause_weights` in reference mode with
  `splitrule="logrank"`. When all the weights were small, for example
  [6e-7, 3e-7], 0.12.0 left out valid splits, and the cumulative incidence
  could be wrong while the C-index stayed almost the same.
- Refit forests that use `equivalence="rfsrc"` or
  `rng_mode="rfsrc_aligned"`.
- Other forests can also grow different trees, for example where two
  splits tie exactly. Refit them if you need the trees of this version.
- Compute integrated risks, C-indices and permutation importance again. A
  saved forest is enough for this. It keeps its splits.
- Compute calibration again if a requested time was not exactly on the
  time grid of the predictions.

The changes:

- With cause weights (`splitrule="logrank"`, reference mode), the forest
  uses each weight at its exact binary value and compares candidate splits
  on exact values from the counts. It does not split when the weighted
  causes cancel exactly, for example with weights [1, 2, 3]. When two
  splits have the same statistic, it keeps the first one it found. So
  exactly proportional weights select the same split at any scale, for
  example [4, 3], [2, 1.5] and [4 * 2^-1074, 3 * 2^-1074]. A decimal weight
  is its nearest float: [0.3, 0.1] is not exactly 3:1, and [0.1, 0.2, 0.3]
  does not cancel. For an exact ratio pass whole numbers up to 2^53, for
  example [3, 1].
- Without cause weights, every forest outside `equivalence="rfsrc"`
  chooses its splits by one exact rule, in reference and default mode and
  on the GPU. Each candidate's
  log-rank statistic gets a rounding bound. When the bounds cannot tell
  the best candidate from the others, or from zero, the forest compares
  those candidates exactly from the integer counts. When two candidates
  tie exactly, it keeps the one tried first: features in the order drawn
  at the node, and within a feature, cut points in the order tried. A node whose best statistic is exactly
  zero is a leaf. Before, rounding noise could pick a later candidate of
  an exact tie, and a statistic of zero up to rounding could split a node.
  Trees can therefore change where candidates tie exactly, and their
  predictions with them. The single-tree, fully deterministic comparison
  with randomForestSRC on pbc and hd gives the same predictions as
  before this change.
  `cause=k` splits exactly as the one-hot weight vector with 1 at cause
  k. Candidates with the same counts at every event time, or mirrored
  counts, tie without exact arithmetic. Fitting is still faster than in
  0.12.0, because the split search now skips empty bins and reference mode
  counts each node once (100 trees in default mode, one thread: pbc 0.20 s
  to 0.15 s, hd 0.30 s to 0.21 s).
- With `equivalence="rfsrc"`, the forest chooses splits by
  randomForestSRC's own rules. Each cut scores
  |num| / √var in floating point, as randomForestSRC computes it. A later
  cut, or a later feature in draw order, replaces the best only when its
  statistic is larger by more than 1e-9. A node with only censored rows,
  or with one event type and a single time, is a leaf. Any other node
  splits on its best valid cut, even at a statistic of zero. Before,
  rounding noise decided between features with equal statistics, cuts
  with zero variance were skipped, and these nodes could draw features
  that randomForestSRC does not draw, which moved the rest of the tree.
  In the node-by-node comparison with randomForestSRC 3.6.2 and 3.10.0
  (`validation/alignment/rfsrc_nodes.py`, seeds 1 to 3, one tree or five
  trees, `nsplit` 0 or 10, with and without subsampling), every tree on
  pbc, follic, hd and synthetic is now identical. With 0.12.0, 6,833 of the 15,515
  `logrankCR` nodes of randomForestSRC 3.6.2 differed.
- `equivalence="rfsrc"` no longer bins features. It ignores `n_bins` and
  keeps every distinct value, as randomForestSRC does. Before, a feature
  with more than 256 distinct values was binned, so on synthetic every
  tree differed from randomForestSRC at the root. Now every tree on it is
  identical too.
- `mode="reference"` with `equivalence="rfsrc"` now raises a
  `ValueError`. Use the default mode, where the preset now tries every
  distinct value itself.
- `equivalence="rfsrc"` cuts at a training value, as randomForestSRC does,
  and not halfway to the next one. A new row whose value lies between two
  training values now goes the same way as in randomForestSRC. Held-out
  rows of all four datasets now get the same cumulative incidence in both
  libraries, to within 1e-15.
- `equivalence="rfsrc"` grows trees more than 10 times faster than 0.12.0
  on simulated data with 500 to 50,000 rows (one thread; 50,000 rows and
  six features: 2.2 s to 0.1 s for one tree).
- The default `cause` of a forest is now `None`. It means cause 1, as
  before, except for the splits of `equivalence="rfsrc"`. There it weights
  every cause by 1, as randomForestSRC's default does, and a `cause` you
  give splits on that cause alone, under both split rules. For other
  weights pass `cause_weights`, for example `[2, 1]` for randomForestSRC's
  `cause = c(2, 1)`; it now works in this mode for both split rules, and
  only the ratios of the weights matter.
  Before, the preset split `splitrule="logrank"` on cause 1 only, so every
  such tree differed from randomForestSRC at the root, and it ignored
  `cause` under `splitrule="logrankCR"`. Now every node agrees, also with
  the weights [2, 1], [1, 0] and [0.5, 3]. A forest pickled by an earlier
  version with `splitrule="logrankCR"` and `cause=1`, its default then,
  gets `cause=None` on load, so a new fit still splits on every cause. One
  with another `cause` keeps it, and a new fit splits on that cause alone.
- `equivalence="rfsrc"` turns
  `random_state` into one seed per tree as randomForestSRC 3.10.0 does by
  default, so the same seed grows different trees than before. The new
  parameter `rfsrc_rng_version="3.2.3"` keeps the earlier protocol, which
  randomForestSRC used before 3.10.0 and uses after
  `rfsrc.RNGversion("3.2.3")`. In the node-by-node comparison every tree
  on pbc, follic, hd and synthetic agrees with randomForestSRC 3.10.0 under both
  protocols, and with 3.6.2 under `"3.2.3"`. A forest pickled by an
  earlier version keeps `"3.2.3"` if it is fitted again.
- The random numbers inside these trees are rounded to single precision, as
  in randomForestSRC. Before, about one draw in 5,000 differed when a feature
  had 20,000 candidate cuts.
- `rng_mode="rfsrc_aligned"` now means `equivalence="rfsrc"` and gives a
  warning that says so. Before, it used randomForestSRC's random numbers
  but the bins and the time grids of the default mode, so its trees agreed
  with neither.
- A cumulative incidence is exactly 1 when the counts show that one cause
  removed every subject at risk. Before, it could be 1 or 2 units in the
  last place below 1, which can reverse a ranking between leaves.
- `predict_risk` with `kind="integrated_cif"` (the default),
  `predict_oob_risk`, `score`, `oob_score` and permutation importance
  integrate each leaf's cumulative incidence exactly from the counts,
  average the trees exactly, and round once. Before, two subjects with the
  same integrated risk could differ in the last place, for example 0.6 and
  0.6000000000000001, so they were ranked apart and the C-index and
  importance changed. This happened within one leaf and, when each leaf
  was rounded before the average, between subjects in different leaves
  with the same forest mean. Trees saved without counts use their stored
  values.
- Forests reject missing and infinite features before they route a row.
  Before, such a row followed one branch and got a finite prediction.
  Forests, Fine–Gray models and the Aalen–Johansen estimator reject NaN
  query times. Before, a NaN time gave a finite estimate.
- `cause_weights` must be non-negative, with at least one positive
  weight. Before, the forest accepted negative weights, and all-zero
  weights gave a tree with one leaf.
- A forest `cause` must be an integer.
  Before, `cause=True` meant cause 1, and `cause=1.0` failed with a
  Numba or indexing error.
- Numeric arrays, `cause`, `cencode` and `tau` must hold real numbers, not
  dates, durations or complex numbers. Before, NumPy converted dates and
  durations to counts of their storage unit, and a missing one (`NaT`) to
  about -9.2e18, so a missing feature or query time could still give a
  finite prediction. It also dropped the imaginary part of a complex
  number. Pass a duration as a number, for example of days.
- Missing labels in `group` and `cengroup` raise an error. Before, some
  missing labels became a group of their own, for example a NaN in a list
  of strings, and others failed with an unrelated error.
- `cause` in the C-index functions, `score_cr`, `calibration_cr` and
  `gray_test`, and each of the `cause_codes` of `CumulativeIncidence`, must
  be a positive whole number. Before, a NaN `cause` gave a result in some of
  them, and a float `cause` above 2^53 could match the next code too.
- `tau` in `concordance_index_ci`, `concordance_index_delta_ci` and
  `concordance_index_uno_cr` must be a non-negative number or None.
  Before, a NaN `tau` gave a NaN result.

### Fixed

- Forests with `equivalence="rfsrc"` or `rng_mode="rfsrc_aligned"` store
  leaf counts in types wide enough for them. Their leaves stored a time
  index and an event count in 16 bits. With `equivalence="rfsrc"` the time
  grid keeps every event time, so with more than 65,536 distinct event
  times prediction failed. A leaf with more than 65,535 events of one cause
  at one time got a wrapped count: in a leaf with 70,000 tied events of
  one cause and 2 later events of another, the cumulative incidence was
  0.064 instead of 70,000/70,002. Other forests already used wide enough
  types and are unchanged. A forest saved by an earlier version with such
  a leaf already holds the wrapped count, which loading cannot repair:
  refit it.
- Forests with `equivalence="rfsrc"` and `max_depth=None` can grow trees
  with more levels than Python's recursion limit. Prediction, importance,
  SHAP values, pickling and copying now work on them.
- `separation_check="thorough"` no longer falls back on SciPy's
  interior-point solver, which can run far past its time limit. On a busy
  machine, a fit of 20,000 people near a separating direction ran for more
  than 11 minutes; it takes 2 s when the machine is idle. If the simplex
  solver does not finish in time, the fit now says so and goes on.
- `predict_oob_risk`, `oob_score` and out-of-bag importance refuse a
  forest whose saved training data are not finite, and say to refit.
  comprisk 0.12.0 kept a reference to the caller's array instead of a
  copy, so values changed after the fit, for example set to NaN, went into
  the forest and into files saved from it, and these methods used them.
  Forests fitted by this version keep a copy. A change to other finite
  values cannot be detected, so refit forests saved by 0.12.0 if their
  training array may have changed after the fit.
- `concordance_index_delta_ci` refuses masked estimates. Before, it
  used the hidden values. A list that holds masked values is also
  refused in every public input. Before, NumPy changed masked float
  values in a list to NaN.
- Forests correct roundoff above 1 in cumulative incidence estimates.
  You can pass these predictions to `score_cr` and `calibration_cr`.
- Reference forests scale the cause weights by a power of two before
  they compute the weighted log-rank statistic. This scaling is exact, so
  it adds no rounding error. Both forest modes keep
  adjacent feature values apart when a midpoint rounds to an endpoint.
- Forests check cause labels without allocating space for missing labels.
  They keep a copy of the training features for out-of-bag prediction.
- Forests integrate each curve in the same order for single rows and
  batches, in any memory layout. This keeps batch size from changing ties in permutation importance.
  The endpoint is the last time on the fitted grid.
- Regression models preserve distinct integer event codes when they
  recode censoring. Censoring codes must be finite integers in the signed
  64-bit range.
- `score_cr` and `calibration_cr` require probabilities in [0, 1].
  Calibration uses the same grid time for predictions and outcomes.
  It accepts an exact match or one unambiguous floating-point step.
- `Surv.from_arrays` keeps the roles of custom field names. It rejects
  the use of `time` for events or `event` for times. It reads each event
  code of a list on its own, so a list of different integer types such as
  `[np.uint64(1), 2]` no longer fails as a float array.
- A `FineGrayRegression` fitted with `cengroup` labels that are strings,
  numbers or booleans in an object array, for example a pandas column of
  strings, can be saved and loaded. With other objects, such as dates,
  `save` raises an error. Before, `save` wrote a file that `load` refused.
- `load` rejects a Fine–Gray archive if its format requires a baseline
  array that is missing. Version 1 archives remain readable.
- A `FineGrayRegression` fitted by this version is saved as `.crm` format
  version 4, which 0.12.0 refuses. The file lists the optional arrays the
  model does not have, and `load` rejects a version 4 file that lacks any
  other array. Fits now always keep their centre, with 0 for columns they
  did not centre, so a file that lost the centre is rejected instead of
  loading as a model that centred nothing. Predictions do not change, and
  versions 1 to 3 remain readable.
- Reference forests do not save leaf tables in a pickle. They discard the
  tables in pickles from earlier versions and compute them again from the
  stored counts.
- `save()` writes the file only after the whole model is converted. Before,
  a `save()` that raised, for example for a reference forest, left an
  earlier file at that path empty.
- Composite importance leaves out causes with weight 0. Before, it was NaN
  when the importance of such a cause was undefined.
- Composite importance scales the cause weights before it adds them, so
  very large weights do not overflow. Scaling a weight far below the
  largest no longer stops a fit run under `np.errstate(all="raise")`; such
  a weight already goes to exact arithmetic.
- Forests accept `cause` in fitting and prediction, and the `causes` list
  of `compute_importance`, in any NumPy or Python integer type, mixed in
  one call. Before, a list such as `[1, np.uint64(2)]` made out-of-bag
  importance fail with an IndexError.
- Forests keep a copy of `cause_weights` at fit. Before, changing the
  caller's array after the fit changed composite importance.
- Estimators and evaluation functions reject NumPy masked entries in
  features, times, events, groups, cause weights and predicted
  probabilities. This includes structured outcome arrays and masked arrays
  inside a list. All these inputs go through one conversion function. A
  masked element stored inside an ordinary NumPy object array is not
  detected: NumPy converts it to NaN, as in 0.12.0.
- A forest pickled by an earlier version drops its cached importance on
  load, because its predictions now come from this version.

## [0.12.0] — 2026-12-16

Includes the responses to pyOpenSci review #340 (reviewer 2, third round), among other changes.

### Removed

The APIs deprecated in 0.11.0 for removal in 0.12.0. Passing a removed
argument now raises `TypeError`.

- `compute_uno_weights`: `concordance_index_uno_cr` computes its own censoring
  weights from `time` and `event`.
- The `weights=` argument of `concordance_index_uno_cr`, with the earlier
  per-subject weighting it kept. Omit it for the Wolbers et al. (2014)
  estimator; use `tau` to truncate the cases.
- The `gmin`, `ess_frac`, `ess_min`, `eps` and `eps_keep` arguments of
  `concordance_index_ci` and `concordance_index_delta_ci`, which had no effect
  since 0.11.0. Use `tau` to truncate the right tail.

### Changed (results change)

- `FineGrayRegression` and `CauseSpecificCox` raise `ValueError` before the
  fit when the design is rank-deficient among the subjects in the risk sets:
  a column of ones, a full set of dummy columns with no reference level, age
  in years and in months, or columns that are linearly dependent to within a
  relative `1.3e-6` (smallest singular value of the centred, unit-length
  columns at most `1.3e-6`). The cutoff is fixed, but the smallest singular
  value depends on the whole design, so adding a column, even one almost
  uncorrelated with the rest, can move a borderline design across it. The
  decision does not depend on column order, and the error names the columns involved in the dependence; for powers of a variable such as year, year² and
  year³ it suggests centring the variable first). Exact dependence raises as
  in `cmprsk::crr` ("computationally singular"). The cutoff for near
  dependence is a numerical policy of comprisk, not `coxph`'s rule (a
  tolerance on the Cholesky pivots of the information), nor `crr`'s: some
  identified but nearly dependent designs that `coxph` fits raise here.
  Uncentred calendar-year cubics are refused by `crr` too; two
  near-identical measurements are not (a 480-person design
  `[x, 3*x + 5.5e-6*z]`, smallest normalized singular value `1.264e-6`,
  raises here while `crr` and `coxph` both return estimates). Closer to
  dependence than the cutoff, one example gave a robust variance
  19% off the equivalent well-conditioned fit. A
  design with at least as many columns as subjects in the risk sets raises
  without a decomposition. Before,
  the fit ran on the singular information: Fine-Gray reported the dependent
  columns' standard errors as 0 or about `1e6`, depending on the sign of the
  round-off, with `converged_` True and no warning, and a constant column
  raised only some of the time. Strongly correlated but identified columns
  (one column equal to another plus `1e-5` times a third) still fit, with
  the standard errors of the equivalent design. A negative variance from
  round-off is now NaN rather than 0.
- The robust (sandwich) covariance of `FineGrayRegression` is formed as
  `B'B` with `B = U I^-1` instead of `I^-1 (U'U) I^-1`, which loses less
  to round-off: with nearly collinear columns the old product gave a
  negative variance for a contrast (`-0.00035` where `crr` gives `0.0115`).
  On ordinary data the change is at rounding level. Close to the rank
  check's cutoff, a contrast along the near-dependence can still lose all
  its digits (even its sign) in the stored `var_` (in one example:
  `-1.5e-8` where the true value is `+3.0e-8`). The new
  `FineGrayRegression.contrast_var(C)` gives `C @ var_ @ C.T` from the
  information and the score residuals instead, without the stored matrix:
  `+2.98998e-8` on that example, and equal to `var_` to rounding on ordinary
  data. Saved models keep what it needs; models saved by earlier versions
  fall back to `var_`. `CauseSpecificCox` has no `contrast_var` (its
  model-based `var_` is the inverse information); its docstring says to
  refit on an equivalent full-rank design for such a contrast.
- When the information of `FineGrayRegression` or `CauseSpecificCox` is
  singular where the iterations stopped, the fit now warns, reports
  `converged_ = False` and NaN standard errors instead of raising
  `RuntimeError`. The information counts as singular when, with the columns
  scaled to unit curvature, its smallest eigenvalue is at most `eps`
  (`2.2e-16`), a numerical policy. Assembled from the risk-set sums, the
  information keeps only rounding of either sign (which differed between
  platforms) of the curvature along a flat combination of columns, while
  an identified design whose information sits in a few subjects can have a
  true curvature near `1e-13`, so where the assembled information is close
  to singular (smallest eigenvalue of the unit-diagonal information at most
  `sqrt(eps)`) it is recomputed with centred moments on the columns rotated
  to its eigenvectors, at the fit's linear predictors, and the decision and
  the standard errors use that. A singular fit has NaN standard errors for
  every column, including columns unrelated to the near-dependence; that
  can happen to an identified design whose near-dependence is broken only
  by subjects carrying little information. Dropping or combining the
  near-duplicate column avoids it.
- The Newton line search of `FineGrayRegression` and `CauseSpecificCox`
  takes the full step first when the predicted decrease is itself within
  the rounding of the likelihood (and the step does not raise the
  likelihood by more than that). The sufficient-decrease test cannot
  separate steps there, and it used to accept halved steps that left the
  likelihood unchanged: `CauseSpecificCox` at its default `gtol` then
  crawled at the maximum and could report `converged_ = False` after 25
  iterations with the coefficients already at `coxph`'s (a binary covariate
  present in 3 of 200 subjects). On 100 simulated data sets the Cox
  iterations fall from 5.9 to 3.9 on average; `FineGrayRegression` at its
  default `gtol` is unchanged to the last bit.
- `FineGrayRegression` and `CauseSpecificCox` stop their Newton iteration
  when the step still to take is below `gtol` standard errors (the Newton
  decrement), instead of on cmprsk's scaled gradient,
  `max |score_j| * max(|beta_j|, 1) < gtol * max(|nll|, 1)`. That rule
  depends on the covariates' units: with one column of pbc, follic or
  simulated data multiplied by `2**40`, every fit reported
  `converged_ = False` (and suggested a larger `max_iter`, which did not
  help) although its coefficients were exact to about `1e-13` standard
  errors; and in a two-time cohort it stopped 0.43 standard
  errors from the closed-form estimate. The iteration also works in a unit
  of its own (each column scaled by the power of two that brings its span
  over the risk sets' members into [0.5, 1)), and standard errors come from
  that unit: with six subjects at `x = +-2**512` the information overflowed
  to `inf`, the solve gave a zero step, and the fit returned coefficient 0
  as converged. Now a column rescaled by a power of two converges in the same
  number of steps to the same estimate and standard error, as long as they
  stay within float64's range. Fine-Gray fits take about one more step than
  before and move by up to about `1e-4` standard errors, from crr's
  stopping point to the root; comparisons with `cmprsk::crr` agree to
  crr's own stopping precision rather than to `1e-9`. The "unchanged to the
  last bit" statements in this list compare with the solver before this
  change; with it, Fine-Gray fits move as just described.
- The decision to centre a column far from zero (`FineGrayRegression`,
  `CauseSpecificCox`, `PenalizedFineGrayRegression`) compared the squared
  median with the variance in the column's own unit, where for values near
  `2**531` both overflow. A column shifted far from zero in such a unit was
  then left uncentred: in an 18-subject example an exact shift of
  `2**52` with the column in units of `2**531` moved the penalized
  cumulative incidence at time 6 from 0.6871 to 0.7453 while both fits
  reported convergence, and the Fine-Gray fit did not converge. In units of
  `2**971` the two middle values were both near the largest float, the
  median overflowed, and the centre was `inf` (NaN cumulative incidence).
  The median is now the exact mean of the two middle values at that size,
  and the comparison runs on each column scaled by the power of two that
  brings its median's magnitude into [0.5, 1), so in the units and shifts
  tested (up to `2**1023`) the centre and the cumulative incidence do not
  change, also with one member far above the rest. A column whose members
  lie at both ends of float64's range, so that a member minus the median
  overflows, is not centred (the fit's working units handle it); a subject
  outside every risk set does not take part in that decision. A prediction
  row whose linear predictor would lose more than `1e-9` to rounding (a
  difference from the training centre or from the subjects a risk set is
  taken relative to that overflows, or large terms that cancel) is computed
  exactly from the stored coefficients and rounded once. In one
  example two terms of order `1e19` cancelled to a linear predictor of
  -1.75, and the cumulative incidence was 0.342 instead of 0.0702 with no
  warning. Other rows are computed as before, bit for bit. Models fitted or
  saved by 0.11.0 keep its plain dot product, so they still predict exactly
  as 0.11.0 does on the same machine. How a row is
  computed depends only on that row. The null
  log-likelihood is computed without the covariates (it does not depend on
  them), which removes a numpy `RuntimeWarning` in such units.
- `PenalizedFineGrayRegression(penalty="mcp" | "scad")`: the coordinate update
  used the closed-form thresholding rules of Breheny & Huang (2011, eqs. 3.6
  and 3.7) at every curvature, but they hold only while the scalar objective is
  convex, for working curvature above `1/gamma` (MCP) or `1/(gamma - 1)`
  (SCAD). Below it, which with Fine-Gray working weights is common, the
  objective can have its minimum away from zero, and the rule returned zero
  whenever `|z| <= lambda`. Below the bound a step now goes from the current
  value to the local minimum reached by descent on the penalized objective
  itself, not on its quadratic approximation (safeguarded Newton steps on
  the exact derivatives, piece by piece of the penalty). Where the
  coefficient and the closed-form step both lie inside one piece on which
  the penalty is convex (the flat tail, SCAD's linear piece), or a zero is
  held by `|z| <= lambda`, the step is the closed form on that piece (a step
  of the quadratic approximation, as in 0.11.0). Zero stays where it
  is a local minimizer, as in the reviewer's 40-subject example, so once the
  steps of a `lambda` have converged every coordinate is also searched along
  its whole length. The loss is convex, so only the side where it decreases
  from zero can beat zero. On that side the minimum on the flat tail and on
  SCAD's linear piece is found exactly (with the search bounded in units of
  the linear predictor so it does not depend on the units of `x`), and on
  the concave middle piece by a branch and bound search to within 1e-4 of
  the piece's width. The coordinate whose search lowers the objective most
  moves there and the local steps resume. A lower point inside the piece of
  the penalty that holds the coefficient does not count when it is the local
  minimum reached by descent there (on a convex piece, always): it is the
  local steps' own minimum, which they reach to `tol`. (Counting it, an earlier
  version of this round restarted the steps for gains of about 1e-10 per
  subject, 155 times on a 10-`lambda` path, and took 85 times 0.11.0's time
  on a simulated 400-subject, 60-covariate cohort with a shared factor.) A `lambda` is reported as
  converged only after a sweep of exact local steps moves no coefficient by
  more than `tol` (relative, the test every sweep uses) and no coordinate has
  a lower point along it outside that basin. This is a
  coordinate-wise check: a lower point that needs two coefficients to move
  together can remain. Steps that rely on the quadratic approximation were
  tried and fail: ranking its candidates did not converge for SCAD on pbc at
  the 0.11.0 `lambda_max`, stopped at 0 when its far candidate overshot the
  true minimizer, and cannot help when zero is its only candidate (both
  cases from our own pre-release checks, now regression tests). Taking the search
  along the whole coordinate as every step, as an earlier version of this
  round did, fails with correlated covariates: the first coordinate visited
  takes up the signal they share, and the fit converges at a higher point
  that depends on the column order (SCAD at `lambda = 0.24` on a 53-subject
  cohort: [-0.834, 0], objective 1.5073, against 0.11.0's [0, -1.260],
  1.3884; MCP on an 86-subject cohort: 1.1960 against 1.1077; both
  regression tests now). With one binary covariate (90 of 100 subjects
  exposed) and MCP at `lambda = 0.101`, 0.11.0 stopped at 0 with
  `converged_` True; the coefficient is now 1.466, the unpenalized estimate
  (`cmprsk::crr` gives the same), and the penalized objective falls from
  1.8421 to 1.8385. With 24 of 35 exposed and MCP at `lambda = 0.209` it
  stopped at 0.0195 instead of 1.785. On the reviewer's 40-subject example
  at `lambda = 0.03` the coefficient is 0.373 instead of 0 (penalized
  objective 0.2710 instead of 0.2748 for MCP); at `lambda = 0.30` it stays 0.
- Fine–Gray and cause-specific Cox fits check for a sharp loss of curvature
  before accepting a small Newton decrement. A single column containing
  0, 1 and 2^42 could give a coefficient near zero instead of log(2).
  Centring now preserves contrasts in a second cluster far from the median,
  so the fitted baseline can distinguish 0 from 1 even with a median near 2^55.
- Gray's test and unweighted concordance keep distinct integer cause codes
  above 2^53 when a Python list also contains a floating-point censoring code.
- For positive ridge penalties, `PenalizedFineGrayRegression` now solves
  for all coefficients together. If rounding could change which penalty
  wins, the fit checks the competing values at higher precision. If the
  choice is still uncertain, the fit warns, sets `selection_resolved_` to
  `False` and uses the largest value in `lambda_candidates_` for prediction.
  Checking the solution now groups risk contributions by event time.
  These fits can still be slower than in 0.11.0, especially when closely
  spaced penalties require high-precision arithmetic.
- MCP and SCAD: the objective is not convex, so which coordinate-wise
  minimum the descent reaches depends on its steps. Local steps alone still
  end above 0.11.0 on some correlated designs: a step to the minimizer along
  a coordinate is longer than 0.11.0's closed-form step (on one simulated
  cohort -1.63 against -0.78 from zero) and can lead to a higher minimum,
  even at a single `lambda` from zero; and the warm start from the previous
  `lambda` can follow a basin that later lies above the one 0.11.0's steps
  follow. On the 17-column pbc in `validation/data` (cause 2, MCP, 0.11.0's
  grid) an earlier version of this round was above 0.11.0 at two `lambda`
  values (1.8064 against 1.8059, 1.7964 against 1.7952; one subject's
  5-year incidence 0.369 against 0.569). 0.11.0's coordinate
  descent (its closed-form steps and centring, in this release's partial
  likelihood) now runs beside the path from its own warm starts. Where its
  point is lower, the `lambda` is refitted from that point, and the refit is
  kept if its objective is lower, unless it did not converge where the first
  fit did.
  Compared with 0.11.0 run separately on the same grids, both column orders,
  at the default `tol` and at 1e-8: on the 6-column pbc of the `cmprsk`
  example (cause 1), the 17-column pbc (cause 2) and follic (4 columns,
  cause 1), each on 0.11.0's default 100-`lambda` grid, no objective is
  higher by more than 1e-8 (relative); on pbc 1 to 14 per path are lower (by
  up to 0.84%), and follic is unchanged. On 200 simulated cohorts (40 to 150
  subjects, 2 to 6 covariates with pairwise correlation 0.5 to 0.97; MCP and
  SCAD, a 10-`lambda` path and three single `lambda` values, both column
  orders, `tol=1e-8`) and 280 simulated two-covariate cohorts on the same
  path, none of 21,600 fitted `lambda` values is higher and 770 are lower
  (with an earlier version's local steps but without 0.11.0's descent
  beside them, 68 were
  higher). These are the paths run;
  the result is not proved for others. On these paths every fit that
  converged in 0.11.0 converges, except at `lambda` values now flagged as
  having no finite minimizer (separation, see below), which 0.11.0 reported
  as converged. Elsewhere a fit can now reach `max_iter` where 0.11.0
  reported convergence, at a lower objective: our pre-release checks found two
  MCP `lambda` values on a wide cohort with a shared factor; one that did not (SCAD, six covariates correlated about 0.96,
  `tol=1e-8`, `lambda = 0.01`) still reaches `max_iter`. On the first 6
  columns of the 17-column pbc (cause 1), where one covariate has no finite
  estimate (`coxph` also warns), 95 of the 100 MCP `lambda` values on
  0.11.0's grid are flagged (SCAD 91; 0.11.0: none), and BIC selects
  `lambda` = 0.055 (MCP; tied with 0.059, the same coefficients) and 0.059
  (SCAD) instead of 0.025. A numerical tie in BIC can also move the
  selected `lambda`: on follic, MCP selects 0.0707 instead of 0.0659, whose
  BIC agrees to 5e-13 (cumulative incidences change by less than 2e-9). The objective still depends on the column order,
  at 2,199 of 10,800 simulated `lambda` values by more than 1e-8 (0.11.0:
  2,459). MCP/SCAD paths are slower than in 0.11.0: each
  `lambda` ends with a search along every coordinate, a sweep of exact steps
  and the check in the original risk sets, and 0.11.0's steps run beside the
  path (9-14% of the time on the shared-factor cohort below). Default
  100-`lambda` paths on one laptop core with single-threaded BLAS (median of
  3; `cv=5` one run), 0.11.0 to this release: the `cmprsk` example's
  6-column pbc 0.11 s (MCP)
  and 0.04 s (SCAD) to 0.25 s and 0.34 s; the 17-column pbc 0.06-0.09 s to
  0.58-0.70 s; 400 simulated subjects with 60 independent covariates
  0.14-0.20 s to 1.8-2.2 s (13 and 11 times); 400 subjects with 60
  covariates sharing a factor (`seed=127`) 0.49 s
  and 1.19 s to 4.1 s and 6.5 s (8.4 and 5.5 times; MCP on 0.11.0's
  10-`lambda` grid 0.16 s to 0.83 s); with `cv=5`, 0.19-0.30 s to
  1.5-1.7 s, 0.55-0.56 s to 3.3-4.2 s and 0.77-1.02 s to 10.5-12.8 s. These
  are the paths run, not a bound for other data.
- For MCP and SCAD, `lambda_max` (the start of the automatic path) is the
  smallest `lambda` at which the search along each coordinate from zero
  keeps every coefficient there. It
  can be larger than the KKT bound used before, so the default grid can shift
  (pbc MCP 0.282 to 0.300; follic and pbc SCAD unchanged).
- `PenalizedFineGrayRegression(cv=...)` now scores each fold by the
  cross-validated partial likelihood of Verweij & van Houwelingen (1993), which
  the documentation already cited, adapted to the weighted Fine-Gray
  likelihood: the full-data weighted log partial likelihood minus that of
  the other folds, both at the coefficients fitted without the fold
  (glmnet's default for Cox models, `grouped=TRUE`). 0.11.0
  scored only the held-out events' terms on the full-data risk sets. That
  leaves out the held-out subjects' places in the training events' risk sets,
  and it is not the cited criterion. `cv_deviance_`, `cv_deviance_se_`,
  `lambda_min_` and `lambda_1se_` change: on the reviewer's 10-subject example
  `lambda_min_` is 0.30 instead of 0.10; with 10-fold CV the LASSO
  `lambda_min_` moves from 0.0005 to 0.0086 on pbc and from 0.012 to 0.018 on
  follic. The training term uses censoring weights estimated on the training
  folds, as the training fit does.
- A CV deviance beyond float64's range (a held-out value near `2**1020`)
  is now no score, with a warning; alone it raised an empty-array error in
  the one-standard-error rule. The sum over folds and its standard error
  are taken in a unit scaled by a power of two, so a standard error near
  `3e306` is no longer `inf`.
- `cv` larger than the number of subjects now raises. Empty folds scored 0
  at every `lambda` and counted as valid, which changed `cv_deviance_se_`
  (with 10 subjects, `cv=20` reported 20 folds).
- With that criterion a fold needs no cause-of-interest events of its own:
  its subjects still enter the full-data risk sets. Only a fold whose training
  part (the other folds) has none is skipped, because no model can be fitted
  without them. 0.11.0 also skipped folds without held-out events, and raised
  when none was left. With one target event and `cv=2`, the fold without the
  event is now scored (with a warning that the other was skipped) instead of
  `fit` raising. That warning now says when the CV deviance comes from a
  single fold (no standard error, no `lambda_1se_`). Whether a fold is valid
  depends only on its events, never on the `lambda` grid: a valid fold that
  cannot score a `lambda` (its training fit did not converge, has no finite
  estimate, or is too far apart for float64, below) is not dropped, and that
  `lambda` gets a NaN CV deviance, as in 0.11.0. That NaN now comes with a
  warning that names the cause. When no `lambda` can be scored, `fit` raises
  with the causes and suggests `cv=None` (BIC) if some full-data fit converged
  or every `lambda` was flagged for separation, and otherwise warns and leaves
  `lambda_min_` and `lambda_1se_` unset. Results change where a fold's
  training fit has no finite estimate at any `lambda` (separation within the
  fold, now detected for MCP/SCAD): cross-validation raises there.
- `FineGrayRegression(robust_se=True)` now gives the robust variance of Fine &
  Gray (1999) that `cmprsk::crr` reports. Each subject's score residual gains
  the term for estimating the censoring distribution in the weights (`psi_i`).
  0.11.0 left it out, which is the robust variance of `coxph` on
  `survival::finegray` data (Geskus 2011); the documentation nevertheless said
  it agreed with `crr` to about 0.001. At the same coefficients, the standard
  errors now match `crr` to machine precision on the bundled pbc, follic and
  synthetic data (0.11.0 differed by up to 0.6%) and on the reviewer's
  10-subject example (0.11.0 differed by 0.0042 and 0.0067). Without censoring
  the term is zero and nothing changes. With several censoring strata
  (`cengroup`) `crr` sums the term over the events of each stratum only;
  comprisk sums over all events, a first-order approximation that keeps each
  stratum's censoring estimate in the risk sets of events in every stratum.
  The standard errors differ by less than 0.1% on the bundled stratified data
  (`tests/cross_check_crr_cengroup.R` now records `crr`'s standard errors
  too). In 6,000 simulated data
  sets with very different censoring rates in two strata, the median absolute
  relative difference was 0.04% to 0.22% across designs and coefficients, at
  most 2.99%, and in each set of 2,000 the two intervals disagreed on covering
  the true value at most once per coefficient. As in `crr`, a censoring tied with a target
  event time enters this term although the weights (`G` just before each time)
  do not see it, so moving it to just after that time can change the
  coefficients and both standard errors slightly (see the docstring).
- `PenalizedFineGrayRegression(penalty="mcp" | "scad")` reports separation.
  When a coefficient on the flat part of the penalty keeps improving the
  partial likelihood as it grows, there may be no finite minimizer. 0.11.0 and
  earlier versions of this round could stop at an arbitrary large value with
  `converged_` True and a standard error of 0 (or 3e7). Separation is now
  recognized from the risk sets: the loss decreases for ever in a direction
  exactly when every target event's subject has the largest covariate value
  in its risk set and some risk set has a smaller one. The tail's limiting
  objective (the loss's limit plus the flat penalty) is then compared with the
  finite candidates. Zero can still win for a large enough `lambda`, and a
  ridge part (`l1_ratio < 1`) keeps the minimizer finite. Only when the limit
  is lower does that `lambda` get `converged_path_` False, NaN standard errors
  and a NaN `bic_path_`; BIC does not select it, a cross-validation fold does
  not score it, and `fit` warns (`ConvergenceWarning`). If every `lambda` is
  separated, `lambda_` is the largest, `coef_` is where the search stopped and
  the warning says that none could be selected. Cross-validation selects
  `lambda_min_` and `lambda_1se_` only among `lambda` values whose full-data
  fit has a finite estimate (fold scores of the others stay in
  `cv_deviance_`). Every MCP/SCAD update of a coefficient separated in either
  direction searches the penalized objective along it, whatever the closed
  form returns (zero included), because the working curvature of the
  coordinate descent does not see the likelihood flatten. When the tail wins
  there, the coefficient stays at its best finite value, since the other
  coefficients may still move. Whether a `lambda` has no finite minimizer is
  decided at its fitted point, with every other coefficient at its fitted
  value, and at the start of the automatic path. Earlier versions of this
  round decided it at the update itself, so the verdict could depend on the
  column order: in one example a finite minimum (MCP at
  `lambda = 0.285`, SCAD at 0.089) was rejected in one order and selected in
  the other. A `lambda` flagged this way reports the coefficient where the
  search towards infinity stopped. The fitted linear-predictor direction
  `X @ coef`, after slow sweeps and at the end of each `lambda`, is checked
  too: if the loss decreases for ever along it and the limit, with every
  nonzero coefficient on the flat tail, is not above the objective at the
  fit, that `lambda` is treated the same way. Separation along a combination
  of covariates is not detected in general, only along a single covariate or
  along the fitted direction itself. A jointly separated fit can still be
  reported as converged, or reach `max_iter`, with very large coefficients
  and standard errors, and on such data which `lambda` values are flagged can
  depend on the column order. LASSO and ridge always have a finite minimizer.
- `PenalizedFineGrayRegression` now only considers converged fits when it
  selects `lambda` by BIC or cross-validation (`lambda_`, `lambda_min_` and
  `lambda_1se_` all need `converged_path_` True). A `lambda` that stopped at
  `max_iter` stays in the path attributes for diagnosis, and the warning
  counts it among those not selected. Cross-validation does not score a
  training fit that did not converge, and its warnings tell that apart from
  a fit with no finite minimizer. When no `lambda` on the path converged,
  `lambda_` is the largest, `converged_` is False and the warning says which
  `lambda` values reached `max_iter` (increase it and refit) and which
  stopped early. Cross-validation that can score no `lambda` still raises,
  except when no full-data fit converged and some only ran out of
  iterations. On a seed-37
  joint-separation example BIC selected a `lambda` that had reached
  `max_iter`, and which one depended on the column order (0.0196 or 0.249
  for MCP). Both orders now select 0.358 by BIC; 3-fold CV raises the same
  error in both orders, because a fold is separated at every `lambda`. On pbc,
  follic and the other test data the selections are unchanged.
- `FineGrayRegression` warns (`ConvergenceWarning`) when the partial
  likelihood keeps increasing along a single covariate or along the fitted
  linear predictor `X @ coef_` (separation): the coefficients may be
  infinite, and the estimates and standard errors are only where the
  iterations stopped, as `coxph` warns on `finegray` data. `cmprsk::crr`
  gives the same numbers without a warning. The warning can come with
  `converged_` True and standard errors at the stopping point. The new
  option `separation_check="thorough"` (default `"basic"`, also on
  `CauseSpecificCox`) also looks for separation along any combination of
  the columns, whether or not the fit converged: a linear program over the
  risk sets proposes a direction, which is then checked in floating point.
  It warns, for example, on a factor whose reference level has no target
  events (all 800 fits of 200 simulated cohorts: both models, at the
  default `max_iter` and at 100), which the default checks often miss. It
  is off by default because it can make `fit` several times slower and its
  time limit depends on the machine (see Known issues). Turn it on when a coefficient or standard
  error is very large, or a categorical covariate has levels with few or no
  target events. A fit
  that warns that its information is singular now has NaN for every
  variance, robust ones included (the robust standard errors were finite). A standard error the information cannot
  resolve (a singular information as above, or a variance that is not
  positive, as when the likelihood is flat along a combination of columns)
  is now treated like a singular information: the fit warns, `converged_`
  is False and every standard error is NaN. Before, a variance that was not
  positive gave a standard error of 0 without a warning, or, when rounding
  left it positive, finite and huge (1.0e6 on a 29-subject example; 11078
  on an 8192-subject fit separated along the sum of two columns that
  stopped at the default `gtol`) with `converged_` True.
- `CauseSpecificCox` gives the same separation warning, from the same check
  with unit weights. Before, a covariate that separated the events gave a
  huge coefficient and standard error with `converged_` True and no warning,
  where `coxph` warns.
- The automatic `lambda` path with every predictor constant (or dropped as
  near-constant) now returns a path of zero coefficients. 0.11.0 raised
  `ValueError` (a maximum over an empty array).
- Unpenalized fits with the default options are 1.5 to 2.3 times slower than
  in 0.11.0.
  Median of three fits on one laptop core, simulated data with three event
  types, 0.11.0 to this release: `FineGrayRegression` 2,000 subjects and 6
  covariates 0.002 s to 0.004 s, 20,000 and 30 0.06 s to 0.10 s, 100,000
  and 30 0.33 s to 0.69 s; `CauseSpecificCox` 0.001 s to 0.003 s, 0.04 s
  to 0.10 s and 0.30 s to 0.67 s. MCP/SCAD timings are above.

### Known issues

- With `gtol` near the rounding of the score (`1e-11` on an 8192-subject
  example), the iterations of a fit separated along a combination of
  columns can stop early: the assembled information overstates the
  curvature along that combination, so the Newton decrement looks smaller
  than it is (4.5e-12 against 4.0e-11 computed in 80 digits). At the
  default `gtol` they stop where they should; the standard errors are
  decided on the recomputed information either way.
- By default, `FineGrayRegression` and `CauseSpecificCox` look for
  separation only along each column and along the fitted linear predictor,
  so separation along another combination of columns can give no
  separation warning (0.11.0 gave none at all). On the 200 simulated
  cohorts above (a factor whose reference level has no target events), the
  default checks warned on 1 fit per model at the default `max_iter`; the
  other 199 stopped at `max_iter` and warned of that. At `max_iter=100`, 199
  Fine-Gray and 25 `CauseSpecificCox` fits gave no warning.
  `separation_check="thorough"` warned on all of them. The warning for a
  fit that reaches `max_iter` now suggests it.
- With `separation_check="thorough"`, the check decides in floating point.
  On 12,480 simulated fits whose answer is known by construction
  (separated designs, and finite ones where one subject is moved by a
  relative gap from 1e-3 down to 1e-15), it found all the separated designs
  and was right on every finite one down to a gap of 1e-13; it warned on 6
  of 480 finite fits at 1e-14 and on 132 of 480 at 1e-15. It gave no
  separation warning on 882 ordinary fits. The check has one time budget,
  calibrated on one machine (an Apple M4 Mac). When it runs out, or the
  solvers fail, `fit` warns that the check did not finish; the estimates do
  not depend on it. On 72 finite fits within `1e-8` to `1e-12` of a
  separating direction (2,000 to 100,000 people, 3 to 30 columns, 1 to 100
  censoring strata, both models), the check took at most 9.5 times the
  ordinary check on data of the same size; the longest took 32 s (100,000
  people, 12 strata, against 4.7 s). On a machine 4 times slower, one
  separated 20,000-person Fine-Gray check did not finish. On ordinary data
  the option makes `fit` slower: in one simulation with 30 columns, a
  Fine-Gray fit took 0.76 s against 0.09 s without it at n = 20,000, and
  5.3 s against 0.59 s at n = 100,000 (`CauseSpecificCox`: 3.6 s against
  0.56 s).
- `PenalizedFineGrayRegression(standardize=False)` computes standard errors
  in the unit of `X`. For a column multiplied by about `2**512` or
  `2**-512`, they can be `inf` with `converged_` True, or the fit raises
  `numpy.linalg.LinAlgError`, although the standard errors are representable.
  `standardize=True` (the default) is not affected. The docstring says so.
- `PenalizedFineGrayRegression(standardize=False)` at `lambda = 0` can
  report a zero coefficient and standard error with `converged_` True for
  some columns on a very small scale (for example, multiplied by `1e-309`).
  With the default `standardize=True`, a coefficient beyond float64's range
  in the unit of `X` gives a warning and `converged_` False.
- The exact recomputation of a prediction's linear predictor covers new rows
  only. The baseline cumulative hazard is built at fit time from float64
  linear predictors of the training subjects; where large terms of a
  training subject's covariates cancel, its rounding carries into the
  baseline and into every prediction from it. Rescale or centre such
  covariates.
- `PenalizedFineGrayRegression(standardize=True)` scales each column by its
  spread over all subjects, including those outside every risk set. A
  single such subject with a value near `1e200` collapses the other
  subjects' scaled values; at `lambda = 0` the fit then returns coefficient
  0 with `converged_ = False` and a `ConvergenceWarning`, where the
  closed-form estimate is 0.549. `standardize=False` gives the closed form.

### Fixed

- A coefficient can be beyond float64's range in the unit of `X` while the
  fit itself is fine. For example, a column scaled by `2**-1025` gives
  `coef_ = inf` where the original unit gives 0.642. `FineGrayRegression`
  and `CauseSpecificCox` now warn (`ConvergenceWarning`) and set
  `converged_ = False` for such a fit. `coef_` is not finite, and `se_`, `var_`,
  `predict` and `score` are NaN. The cumulative incidence is 0 before the
  first target event and NaN from it on. `PenalizedFineGrayRegression`
  with the default `standardize=True` warns and marks such a lambda as not
  converged, so it is not selected. Its standard errors and BIC are
  reported as NaN, and the same predictions apply when it is the lambda
  reported. The other lambdas on the path are unchanged. A column
  scaled by `2**-1024` still converges, with finite coefficients and
  standard errors.
- `score_cr` and `calibration_cr` accepted a NaN or infinite value in
  `eval_times`. A NaN horizon gave a Brier score of 0.0, and calibration
  rows at a NaN horizon. Both now raise `ValueError`.
- `predict_cumulative_incidence` of `FineGrayRegression` and
  `PenalizedFineGrayRegression` returned NaN before the first target event
  for a row whose linear predictor overflows (a covariate value near the
  largest float). The baseline there is exactly 0, and so is the cumulative
  incidence.
- `PenalizedFineGrayRegression` with `cv`: the warning that some folds could
  not be scored was a `UserWarning`; it is now a `ConvergenceWarning` like
  the other cross-validation warnings (a subclass of `UserWarning`, so
  existing filters still catch it).
- Follow-up times and event codes are checked by one validator at every
  entry point that fits or scores: `fit` of `CumulativeIncidence`,
  `FineGrayRegression`, `PenalizedFineGrayRegression`, `CauseSpecificCox` and
  `CompetingRiskForest` (also in the `fit(X, y)` form), every estimator's
  `score`, `CompetingRiskForest.compute_importance`, `gray_test`,
  `concordance_index_cr`, `concordance_index_uno_cr`, `concordance_index_ci`,
  `concordance_index_delta_ci`, `score_cr` and `calibration_cr`. Times must be
  finite and non-negative. Event codes must be whole numbers (`1.0` is cause
  1) and non-negative, except a negative
  `cencode` chosen by the user. Before, `CumulativeIncidence.fit` accepted
  negative times (a negative time gave a cumulative incidence above zero at
  time zero), negative codes and fractional codes (`1.5` was counted as cause
  1); the regression estimators, `gray_test` and the C-index functions
  accepted negative codes (as competing events), and `gray_test` and the
  C-index functions negative times and fractional codes. These now raise
  `ValueError`. The C-index functions still drop rows with a NaN estimate,
  but a NaN time or event code now raises there too, as in
  `CumulativeIncidence.fit` and `gray_test`. They dropped such rows and
  returned a value (`concordance_index_cr` gave 0.0 on times `[1, 2, nan, 4]`). Boolean event arrays are accepted everywhere (as 0 and 1).
  Event codes must be numbers: strings such as `"1"`, which
  `CumulativeIncidence.fit` and `concordance_index_cr` read as integers,
  now raise `ValueError` (convert them first, for example with
  `astype(int)`). Numbers held in an object array (`df.to_numpy()` on a
  frame of mixed types) are checked one by one, so an integer code is kept
  exactly; other number types (`Fraction`, `Decimal`) raise.
  Event codes are checked before they are cast to integers: infinite codes
  and codes outside the 64-bit integer range raise, where before an infinite
  code became cause 9223372036854775807. `Surv.from_arrays` rejects unsigned
  codes above that range instead of wrapping them to negative numbers.
- Risk-set sums of the Fine-Gray partial likelihood no longer underflow when
  linear predictors are far apart. They were computed with one offset for all
  risk sets, the largest linear predictor. A subject with a large one (a
  covariate of 1000 or 2000, say) that leaves early, censored before the
  first target event or after an early event, made every later sum 0, so the
  log partial likelihood was -inf: `FineGrayRegression` stopped short of the
  estimate without converging, and `PenalizedFineGrayRegression` lost CV
  lambdas or whole folds, with a warning that blamed missing target events.
  The offset now covers only subjects that enter a risk set, and where a sum
  would still fall below 1e-150 every risk set is scaled by its own largest
  term (log-sum-exp) in the one helper all five risk-set computations share
  (likelihood, score and information, the penalized solver's working
  quantities and line search, baseline hazard, robust score residuals).
  `predict_cumulative_incidence` combines the log baseline cumulative hazard
  with the linear predictor before exponentiating, so a tiny hazard times a
  huge `exp(x'b)` is no longer 0 times infinity. Results on ordinary data are
  identical to the last bit. On a 21-subject case with one covariate of 2000
  the estimates now match an independent log-sum-exp computation to 1e-9.
  Cross-validation now says why a fold was skipped (no target events in its
  training part) and why a `lambda` was not scored. The ordinary-scale baseline hazard is formed without
  floating-point overflow errors (fits also run under
  `np.errstate(over="raise")`). With linear predictors this far apart the
  attainable precision is lower: `gtol` near 1e-9 can stop short with
  `converged_` False where the default tolerance converges. The baseline
  increments are always built from their logs, without exponentiating an
  offset or a risk-set sum on the way, so fits and predictions do not depend
  on a shift of a covariate (checked for shifts of +-700, +636 with 44,000
  subjects, and +620 with a zero-weight censoring stratum).
  `predict_cumulative_incidence` computes `1 - exp(-H)` as `-expm1(-H)`, so a
  small cumulative incidence keeps its precision, and chooses between the
  direct product and the log scale for each entry, so a row's prediction does
  not depend on the other rows. Fitted coefficients are unchanged; baselines
  and predictions of newly fitted models move by at most a few ulp (3e-16
  absolute, 1.5e-15 relative on pbc, follic and the synthetic data). Models
  saved by 0.11.0 have no log baseline, so they predict exactly as 0.11.0 does on the
  same machine (0 where the cumulative incidence underflows), and their robust standard errors
  stay the 0.11.0 ones until refitted. In 0.11.0, `FineGrayRegression` and
  `PenalizedFineGrayRegression` predicted NaN cumulative incidence for every
  subject once a training subject's linear predictor exceeded about 700 in
  size (for example with a column about 5e4 from zero). Such a saved model
  still predicts NaN after loading and should be refitted.
- The observed information and the score of the Fine-Gray and Cox partial
  likelihoods (`FineGrayRegression`, `CauseSpecificCox`, the standard errors
  and curvature check of `PenalizedFineGrayRegression`) were formed as a
  risk-set second moment minus a squared mean, which cancels when a
  covariate is far from its risk-set means relative to its spread there.
  Where that would lose more than about 1e-12 of their precision they are now
  computed from moments centred per risk set, accumulated one subject at a
  time. In a 21-subject Cox example with one subject dominating its risk set
  (covariate 1e5) the standard error was 6.8% high, and with 3e5 the fit did
  not converge and reported a standard error of 0. Both now give the exact
  maximum `log(4)` and standard error 0.79056942. A covariate shift of 4e7
  moved the `FineGrayRegression` standard error from 0.14267 to 0.17678 with
  `converged_` True (also in 0.11.0). On that 102-subject example (one
  covariate, competing events, two censoring strata) the coefficient and the
  model-based and robust standard errors are now unchanged to 1e-8 by shifts
  of 1e5, 1e7 and 4e7, and the 21-subject example gives the same robust
  standard error with a shift of 1e6. With every covariate of the
  21-subject example shifted by 1e7 the fit did not converge (coefficient
  off by 2e-5): the linear predictors were of that size and the log partial
  likelihood kept too little precision for the line search. Shifts from 1e6
  up could do this. `FineGrayRegression` and `CauseSpecificCox` now centre a
  column at its median before fitting when the median is far from zero
  relative to its spread (median squared above 1e3 times the variance).
  `coef_` and `predict` keep their meaning, and the fitted model keeps the
  centre, so `predict_cumulative_incidence` uses `X` minus the centre and
  keeps its precision. Shifted by 1e7 or 1e9 the example converges to
  `log(4)` within 3e-10, and predictions on shifted data equal those on the
  unshifted data to the precision of the shifted inputs. Saved models keep
  the centre (see the format versions below). Other columns are
  not touched, so fits on pbc, follic and the other test data are unchanged
  to the last bit. The Newton iterations of `FineGrayRegression` and `CauseSpecificCox`
  also take a full step whose likelihood change is within rounding when no
  shorter step passes the Armijo test, where they used to stop short of the
  maximum. The score residuals behind the robust standard error (its
  middle term) are computed with each covariate centred at its median when
  the covariate's median is far from zero relative to its spread. Every
  term is a covariate minus a risk-set mean, so this does not change them
  mathematically, but it keeps them from cancelling. With the 21-subject
  example shifted by 1e6 the robust standard error was off by 1.6e-9 and is
  now within 1e-10 of `sqrt(1.088) / 1.6`. Results on pbc, follic and the
  other test data are identical to the last bit. On the log scale a
  subject's terms keep a relative precision of about `eps * |eta|`, so with a
  linear predictor around 1e9 its residual, a difference of two terms of the
  size of its covariate, could be far off: in the new 16-subject regression
  test a subject with covariate 1e9 has all the weight in its own risk set
  and contributes nothing, yet the robust standard error was 2.90 instead of
  0.406, with no warning about it, and the fit did not converge, because the
  log partial likelihood summed the linear predictors and the `log S0`
  separately, two totals of about 1e9. Each event's term is now formed
  first, and each subject's residual is computed with the linear predictor
  shifted near its own: that fit converges and equals the fit without the
  subject to 1e-10.
- The censoring weights use the Kaplan-Meier left limit `G(t-)` over the
  observed times strictly before `t`. They evaluated the curve at
  `t * (1 - 100 eps)`, as `cmprsk::crr` does, which at `t = 0` is 0 itself
  and includes a censoring at time 0. With a censoring and a competing event
  at time 0, adding 10 to every time moved a coefficient from -0.81896 to
  -0.81921 (also in 0.11.0); fits are now unchanged by a shift of the time
  origin. The left limit is computed from the times as given. `crr` evaluates
  its curve just below each time and `survival::survfit` merges very close
  times, so the two can differ when observed times are at 0 or very close
  together.
- `PenalizedFineGrayRegression` with ridge, LASSO or elastic net did not
  check for separation at `lambda = 0`, where there is no penalty. On a
  nine-subject example in which every target event's subject has the
  largest covariate in its risk set, `lambda = 0` was selected by BIC and by
  CV with `converged_` True, a coefficient of 12.8 and a standard error of
  2.6e7, without a warning. A `lambda = 0` fit of any penalty is now checked
  as `FineGrayRegression` checks its fit: along the fitted linear predictor
  and along each fitted covariate. Where the likelihood keeps improving, the
  fit warns, the `lambda` has `converged_path_` False and NaN standard
  errors, and it is not selected.
- `PenalizedFineGrayRegression` scored cross-validation folds and predicted
  cumulative incidence from `X @ coef_` on the scale of `X`. With covariates
  shifted by `(2**42, -2**43)`, which leaves their differences exact, the
  CV-selected `lambda` moved from 0.048 to 0.105, and with a shift of
  `(2**49, -2**50)` a predicted cumulative incidence moved from 0.2913 to
  0.3240. Predictions now use `X` minus the centre of columns far from zero,
  as `FineGrayRegression` does, and fold scores are computed in the design
  the solver fitted (the columns centred at their means, or medians for far
  columns). Predictions on other data are unchanged to the last bit; CV
  deviances move by about 1e-12 (pbc, follic), with the same selections.
- When cross-validation could score no `lambda`, `PenalizedFineGrayRegression.fit`
  raised after setting `coef_path_`, the CV results and the other path
  attributes, so a refit that failed left them from the failed fit next to
  `coef_` from the earlier one. A refit that raised also replaced
  `feature_names_in_`, and when a `ConvergenceWarning` was turned into an
  error the model kept the new coefficients with the old baseline (a
  predicted cumulative incidence moved by 0.45). In all three regression
  estimators, fitted attributes, column names included, are now set only
  after everything that can raise or warn.
- `PenalizedFineGrayRegression` reported a lambda as converged, and could
  select it, when a coefficient was beyond float64 only in the unit of `X`
  (a column spanning `2**-1023`: the standardized coefficient at lambda
  0.1 is `-log(3)`, in the unit of `X` `-1.97e308`), so `coef_` was `-inf`
  and predictions NaN. Such a lambda now has `converged_path_` False, is
  not selected, and warns when it is the only one.
- `PenalizedFineGrayRegression(standardize=True)` squared a column's
  deviations in the unit of `X`. With an event at 0 and a censored subject
  at `2**-537` the squares underflowed, the standard deviation came out 0
  and the column was dropped as constant; at `2**1023` they overflowed.
  The standard deviation is now taken in a unit scaled by a power of two,
  exact otherwise, and both fits reach the analytic optimum (`-log(9)` at
  lambda 0.1). With events at `-2**1023` and censored subjects at
  `+2**1023` even the differences overflowed: the column was dropped and
  lambda 0.6 selected, where the same data at -1 and +1 select 0.03.
  Columns near float64's limit are now standardized, and scored in CV, in
  a unit smaller by the least power of two that keeps their differences
  and sums finite (in CV, over the subjects that enter a risk set: a far
  value censored before every event set a unit in which a fold's finite
  coefficient overflowed); fits, predictions and CV deviances equal those
  at -1 and +1.
- `PenalizedFineGrayRegression(standardize=True)` took the mean and standard
  deviation of a column on the scale of `X`. A 0/(1/512) column shifted
  exactly by `2**42` had its standard deviation move from 0.450 to 0.530
  spacings, which changed the ridge coefficient and the CV deviance. The
  solver's design is now `(x - ref) - center` per column. `ref` is a value
  of the column (an order statistic over the subjects that enter a risk set:
  the lower median, or a quartile, the minimum or the maximum when that
  keeps more values apart), and `center` is the mean of the rest unless it
  would round some of them into their neighbours. A value is kept apart when
  the rounding of its design value stays below `2**-26` of its distance to
  the nearest distinct value. An exact shift of a column shifts `ref` by the
  same amount, so the design, and with it the whole path, the convergence
  and resolution checks and the CV scores, is the same to the last bit. In
  constructed examples a shift of 12 had moved the mean across the point where
  the centre switched from mean to median (with `max_iter=18` BIC selected
  another `lambda`), and a column with 37 of 73 subjects at `3 * 2**52` and
  the rest at 0 or 1 was centred at the median, which made 0 and 1 the same
  float64: the fit stayed near 0 and reported convergence where the direct
  solution is 0.616. It now gives 0.616. The resolution check also treats
  only rows with equal covariates as tied, not rows whose design values
  rounded together. On ordinary data this moves `PenalizedFineGrayRegression`
  results by rounding: with lasso and ridge on pbc, follic and the synthetic
  data, coefficients, standard errors and predictions by at most 5e-16 and CV
  deviances by about 1e-12, with the same selections; MCP and SCAD fits,
  whose CV deviances can move by up to about 1e-7 relative, stay within the
  solver tolerance. This supersedes the "unchanged to the last bit"
  statements in this list for that estimator.
- The centring keeps the values of a column apart only to its rounding, and
  no choice of reference does so for every column. In one example
  ten subjects at `3 * 2**52` and one at `-3 * 2**52` end at time 0, and the
  last risk set holds a 0 and a 1. Every candidate reference is at
  `+-3 * 2**52`, where 0 and 1 are the same float64: the ridge fit stopped at
  2.6e-15 and reported convergence where the direct solution is 0.323. With
  40 subjects a gap of 3, 5 or 9 in place of 1 gave the same, although those
  values stay distinct in the design, and so did gaps of `2**28` to `2**32`,
  where the far subjects dominate the curvature and the fit stopped 2 to 15
  times short of the solution. The solver stops on the relative change of the
  coefficients in its centred design, which is not the first-order condition
  of the objective. Every converged `lambda` is now checked in the original
  risk sets. For each column, the score is summed over the events from
  differences of the original values within each risk set, which the design
  does not round, and Newton steps are taken along the coefficient in the
  original risk sets (the likelihood's curvature there plus the ridge part
  of the penalty; the bend of MCP and SCAD is left out of the curvature but
  not of the slope; from zero as well as from a nonzero coefficient, and
  until a step moves the coefficient by less than a hundredth of the limit
  below, since where a few far values dominate the curvature it falls by
  orders of magnitude as the coefficient grows). A step that would cross
  zero stops there when the penalty has a kink at zero and continues the
  way the score points if zero does not hold it; with ridge it crosses.
  Steps that have not settled after 50, or that leave the coordinate
  without curvature, do not verify the fit. The steps move the linear predictors
  by the column minus one risk-set member's value (of those that keep every
  member's difference exact, the one nearest the middle of their range; if
  none does, the nearest one anyway, whose rounded differences an exact
  shift also leaves unchanged):
  with columns shifted by `2**52`, adding the shift times the step had
  rounded the predictors' differences away, and the check left `lambda = 0`
  of a standardized ridge path at `tol=0.1` unverified only after the
  shift. Because the constant is a member's value, an exact shift of a
  column leaves the steps unchanged; with 0 as a candidate, 13 subjects with
  eleven values at +-3 * 2**90 and two at 0 and 5 had kept 2**52 in the two
  late subjects' steps after that shift, and at `tol=0.01` the check moved
  the selected lasso `lambda` from 0.1 to 0.4; with the two at 1 and 6 no
  member's value gives exact differences, and falling back to 0 did the
  same. Where the rounding of that column, times the steps taken, could move
  a linear predictor by more than 2**-26, the steps are taken again risk set
  by risk set, each relative to its member with the largest weight: with 13
  subjects whose central value is 2**57, the two late subjects at 1 and 6
  (the only ones in the last risk set) became one value, and a lasso fit
  stopped at a coefficient of 9e-27 was reported converged at the default
  `tol`, where fixing the other coefficient the optimum is 0.036 and the
  penalized negative log-likelihood falls from 1.94516 to 1.94196. The
  bound also counts the rounding of adding each step to the linear
  predictors: with 18 subjects of whom the six late ones share a second
  covariate of 2**48 (linear predictors near -1.6e14), steps of a
  coefficient whose covariate runs from -3 to 3 were added away, and a
  lasso fit at 0 was reported converged where the conditional optimum is
  0.0183. The per-risk-set steps form each subject's linear predictor
  exactly (on an integer grid), add the log censoring weights exactly, and
  round only the log weights relative to the member with the largest one,
  so large terms that cancel keep the small difference between them,
  whatever the row order; weights that underflow still count where times
  the covariate (or its square) they do not, the exponent of the covariate
  kept apart until the product is formed. They are also taken where the linear
  predictors spread over more than 700, where the one-frame weights can
  underflow: with x = [0, 2**500] and the coefficient at -750 / 2**500,
  the steps had stopped at once where the lasso optimum is 748.6 / 2**500
  away, and the first-order screen, which now also takes its score and
  information risk set by risk set there, had passed the fit. The same
  holds where a covariate spreads over more than 2**500 or a step's score
  or information is not finite: with two subjects at 0 and 1.125 * 2**512,
  the squared difference overflowed in one row order and the steps
  stopped at once. The check compares the effects (a coefficient times its
  covariate's spread) as logs: with columns times 2**900 the largest effect
  fell below float64's range and the check passed every fit without
  taking a step. Covariates beyond 2**1021 are differenced in halves (at
  -2**1023 and 2**1023 their difference overflowed and the check found no
  descent). A score that is still not finite leaves the fit unverified.
  The check works in its own unit: every column is first multiplied by the
  power of two that brings its span within the risk sets into [0.5, 1), so
  a column given in any power-of-two unit reaches the check as the same
  numbers (unless that unit had already rounded it). In the release
  candidates it worked in the unit of X, and a column multiplied by
  2**-537 or 2**513 lost its curvature to underflow, or to an overflowing
  ridge term: four subjects lost both `lambda` values and every CV score.
  An information
  that is still not finite, or that rounds to 0 where a step is needed,
  leaves only that step unverified (an information that overflowed after
  a first step had given a wrong move). A zero coefficient is first checked
  on its score alone: within the penalty it passes, beyond it the fit is
  not taken as converged even if the information is 0. On 110 ordinary fits
  (467 folds) the per-risk-set steps were never needed, and forcing them
  for all 263 checks changed none of the 990 output arrays. They cost one
  pass over every risk set per step: 1.3 s for a 2,000-subject fit with
  1,989 event times that needed 41 of them. The `lambda` has converged
  unless the steps move some coefficient by more than `10 * tol` of itself, kept
  between 1e-5 and 0.5, and also move the linear predictor, per unit of the
  covariate's spread within the risk sets, by more than that fraction of
  the largest effect (a coefficient times its covariate's spread); from
  zero only the second condition applies. Spreads are measured in the risk sets, so the
  far values of subjects with negligible weight there do not set the scale.
  On pbc, follic, the synthetic data, shifted and rescaled columns and
  simulated cohorts, with each penalty, standardized or not, converged fits
  move by at most 0.42 times `tol` at a `tol` of 1e-4 to 0.1, and the
  fits that stopped short move by 1 or more. A `lambda` that fails gets
  `converged_path_` False and a warning that the objective still decreases
  along a covariate in the original risk sets (rescale or centre the
  covariates), is not selected, and gets no CV deviance when a fold's
  training fit fails the check. These cases are now reported as not
  converged with ridge and lasso, shifted or not, alone or beside an
  ordinary covariate (with lasso, gaps of 1 and 2 had also converged
  silently). Standardized, the penalty on these data holds the coefficient
  near 3e-17 (1e-17 with 40 subjects, 0 with lasso at gaps of 3 or more),
  which matches the direct solution to 1e-7 at `tol=1e-7`, and those fits
  still converge. A single event inside its risk set (`x = 1` among 0, 0, 1,
  2, root `log(2) / 2`) converges with every penalty, and in two-fold CV of
  80 such subjects the unpenalized `lambda` keeps the best deviance and is
  selected; a check that measured the gap against the residuals' own size
  had rejected both. Beside a second covariate of moderate values, ridge
  left the far coefficient of the 13-row case at 0 with a first step of
  4e-14, which a single step had accepted (with values of 3 * 2**90 the
  steps had not reached it after 20); the steps from zero reach the
  coordinate's optimum near 0.32 and the fit is reported as not converged.
  With ridge at `lambda=0.001` and `tol=0.01` the same coefficient stopped
  at -1e-15 and its optimum is near 3.15; the steps now cross zero and the
  fit is reported as not converged.
  Fits that passed before are unchanged to the last bit. Only the diagonal
  of the information is formed and stored for the check: a 10-`lambda` lasso
  path of 240 subjects and 768 covariates takes 1.07 times as long as
  without it, 64 covariates 1.20 times, and a fit of 64 subjects and 1536
  covariates allocates no more at its peak (5.2 MiB). The check moves one
  coefficient at a time, so it does not see a decrease that needs two
  nearly collinear covariates to move together.
- A far value of a subject that enters no risk set (censored before the
  first event) no longer lets a fit stall. Whether a fit can stall was
  judged over all subjects, so at `tol=1e-11` a cross-validation fold of 15
  subjects stalled when one censored at time 0 had covariates of -1.4e17,
  and its `lambda` lost its CV deviance; the spread is now measured over the
  risk sets' members, and the fold converges as it does with 0 there.
- `score` of the three regression estimators ranked `X @ coef_` on the scale
  of `X`. After an exact shift of `(2**49, -2**50)` two rows with distinct
  risks rounded to a tie and the C-index of the pair fell from 1.0 to 0.5.
  `score` now ranks rows of finite values by the exact dot product of `X` and
  `coef_`, computed in integers over a shared power-of-two denominator, so
  equal risks stay tied and different ones never round into a tie. Rows with
  an infinite value in a column with a nonzero coefficient keep their
  `X @ coef_`. Rows with no defined risk in `predict` (a missing covariate, or
  an infinite value in a zero-coefficient column, since `0 * inf` is NaN) are
  left out with a warning, where they were dropped silently, so `score` and
  `predict` agree on which rows are usable. `predict` still returns
  `X @ coef_`. On pbc, follic
  and the synthetic data the scores are unchanged.
- Columns were centred only when their median was far from zero relative to
  their variance. One far value, such as a subject at `2**57` censored before
  any event, inflated the variance: after an exact shift of `2**51`,
  `PenalizedFineGrayRegression` CV selected 0.15 instead of 0.03 and a
  predicted cumulative incidence moved from 0.180 to 0.200 with `converged_`
  True, and `FineGrayRegression` and `CauseSpecificCox` did not converge. The
  test now also compares the median with the median absolute deviation (or,
  where that is 0, the smallest nonzero deviation), which one value cannot
  move, and the median and both spreads are taken over the subjects that
  enter a risk set, as subjects outside every risk set do not change the
  partial likelihood (the standardization scale of penalized fits still uses
  every subject). Other data are unchanged to the last bit.
- `PenalizedFineGrayRegression` centred each column at its mean over all
  subjects, including those censored before the first target event, who
  enter no risk set. With such a subject's covariate at 1000
  (`standardize=False`) the centre was far from every risk set, the
  coordinate descent's quadratic approximation stepped far off, and the
  LASSO deviance rose from 34 to 92 with `converged_path_` False from the
  second `lambda`. The centre is now the mean over the subjects that enter a
  risk set, so the path is the same as with that covariate at 0. A
  competing-event subject counts only if its censoring stratum is still
  followed at a later event time: one whose stratum ended before the first
  target event has weight 0 in every risk set, and with its covariate at 1e10
  a ridge coefficient converged to -0.0141 instead of -0.0380. Also, a
  sweep of closed-form coordinate updates that raises the penalized
  objective (beyond rounding) is now undone, and that `lambda` continues
  with exact minimization along each coordinate, which cannot go uphill.
  On pbc and follic every fit is unchanged to the last bit except the pbc
  SCAD path with `n_lambda=30`, which had such a sweep at one `lambda` (the
  objective rose by 9e-4 there). Its coefficients there move by 2e-6, and
  its BIC selection moves between two `lambda` values whose BIC agrees to
  the last digit (0.0062 to 0.0031). Fits on data with subjects censored
  before the first event move within the convergence tolerance.
- `CauseSpecificCox` offset its risk-set sums by the largest linear
  predictor of all subjects, like Fine-Gray before the fix above. A large
  covariate of a subject censored before every event made them underflow. In
  the new 80-subject regression test the coefficient was 0.866 with that
  covariate at 0, and 0.364 at 2000 down to 0.0007 at 1e6 with `converged_`
  False, while `coxph` is unaffected (the subject enters no risk set). Its partial likelihood is now the Fine-Gray one with no
  competing events and unit weights, so it shares the offset over risk-set
  members and the per-risk-set log scale. Fits on ordinary data are
  identical to the last bit (pbc and follic, both causes).
- `PenalizedFineGrayRegression`: the coordinate descent's diagonal working
  curvature (Simon et al. 2011) drops the risk sets' mean-square term. With a
  covariate far from the risk-set means it can be many times the exact second
  derivative, and the solver crawled (the 21-subject case above had not
  converged after 200,000 sweeps). It is now checked against the exact
  curvature, and where they differ by more than a factor of 4 the update is
  the exact minimizer along that coordinate. A cheap bound rules out the case
  where the working curvature is too small; too large only slows the steps,
  so it is checked once a `lambda` takes more than 10 sweeps and before
  convergence is accepted. On the bundled data they agree within 30% and
  the fits do not change. These checks add work on LASSO
  and elastic-net paths and can change the fit on extreme covariates.
- Covariates far larger than their differences gave wrong fits reported as
  converged. In a 10-subject example two subjects with `x = far`
  form the first risk set and the others have `x` of 0 or 1; the coefficient
  is `log(3)` and the cumulative incidence at time 0 is `1 - exp(-0.5)`. At
  `far = 2**40` the unpenalized `PenalizedFineGrayRegression` returned a
  coefficient of 0 and a cumulative incidence of 0.095; at `2**54`
  `FineGrayRegression` and `CauseSpecificCox` also lost the first risk set's
  `log 2` (cumulative incidence 0.632 instead of 0.393), all with
  `converged_` True and no warning. Each risk set's `log S0` was
  stored as one number of the size of the linear predictor, so its O(1) part
  (`log 2` for a tied pair) was rounded away, and the risk-set means of the
  score were formed on the scale of `x` and rounded to its spacing. `log S0` is
  now kept as the risk set's largest linear predictor plus an O(1) log-sum, and
  every quantity built from it uses the two parts; the risk-set means are kept
  relative to the dominant subject's covariates. In `PenalizedFineGrayRegression`
  the snap of tiny coefficients to zero (an absolute 1e-10, which zeroed the
  first step and declared convergence), the centring of a far column and the
  bracket of the coordinate line search are now in units of the linear
  predictor or of the gaps between covariate values, so they do not depend on
  the covariates' units. On that example all three estimators now give
  `log(3)` to the solver tolerance, with the right standard errors, log
  likelihood and cumulative incidence, at every `far` from `2**12` to `2**54`,
  and fits, CV deviances and predictions are unchanged by rescaling a covariate
  by `2**k`. Fits on pbc, follic and the synthetic test data are identical to
  the last bit. The baseline also keeps the covariates of the training
  subjects whose linear predictors are its offsets, and a new row is
  predicted from `(x - x_ref) @ coef`: a row at `2**50 + 1` in that example
  got a cumulative incidence of 0.7431 instead of 0.7769, because `x @ coef`
  rounds away the one unit. The subject is looked up among those in the
  risk set, so one outside every risk set with the same rounded linear
  predictor cannot stand in for it and make predictions depend on the row
  order. Rows whose terms are large and nearly cancel are computed exactly
  (see the centring entry above).
- `PenalizedFineGrayRegression` standard errors inverted the penalized
  information in the covariates' own units, and the pseudo-inverse's cutoff,
  relative to the largest singular value, dropped the direction of a column
  in small units: with `standardize=False` and one column times `2**27`, the
  other column's standard error was 3e-19 instead of 0.129. The matrix is now
  scaled to unit diagonal before the pseudo-inverse. Standard errors on the
  bundled data move by at most 4e-15 relative.
- Where float64 cannot resolve the differences that decide the risk sets (the
  dominant subjects differ only by amounts that `X @ coef` rounds away, for
  example a far pair split only by a second covariate, from about `2**25`), the
  difference cannot be recovered from the rounded linear predictors (only a
  computation in higher precision from the covariates could). The fit now bounds the error this
  causes in the log likelihood and, when it is above `1e-8 * max(1,
  |loglik|)`, warns (`ConvergenceWarning`, "too large for float64 to resolve
  ... Rescale or centre the covariates") and sets `converged_` False. Rows
  equal in every covariate are exempt, ignoring columns whose coefficient is
  exactly 0. A coefficient that is not exactly 0, however small, still counts,
  because a sum's rounding can then differ between the two subjects by one
  unit in the last place of the linear predictor, so an unpenalized fit with a
  negligible coefficient on a column that splits the far subjects can be
  flagged although its estimates are right. For `PenalizedFineGrayRegression`
  every `lambda` on the path is checked before one is selected, so
  `converged_` is the selected entry of `converged_path_` (in one
  example BIC and CV selected a `lambda` that a check run after selection, in
  another design, then reported unresolved); an unresolved one gets
  `converged_path_` False and is not selected. The bound is conservative:
  in that 80-subject example it marks 0.08 and 0.012 of
  `[0.22, 0.08, 0.012]` unresolved, so BIC selects 0.22 and 2-fold CV
  raises, although a computation in higher precision puts the log
  likelihood at those values within 4.3e-8 of float64's and BIC is lowest
  at 0.012 (305.30186, against 305.31517 at 0.08 and 305.38840 at 0.22).
  The check, and the cross-validation scores, are computed in the solver's
  design (see the centring entry above), so an exact shift of a column
  changes neither which `lambda` values pass nor which is selected.
  A fit whose objective cannot improve beyond rounding for 100 sweeps (only
  possible with a column far outside its own spread among the subjects that
  enter a risk set) stops as stalled, with
  `converged_path_` False and a warning that more iterations will not help,
  instead of running to `max_iter`. (In the release candidates the count
  started from `inf` minus its rounding, NaN, and never reset, so every such
  fit stopped after 100 sweeps while its objective still fell.) Cross-validation applies the same
  check to each fold's training fit and to the score of its coefficients on all
  the data, whose risk sets hold subjects the fold did not see; a `lambda`
  unresolved in either has no CV deviance and gets its own warning (it was
  counted with `max_iter`, whose advice does not help there). In one
  example such a score lost a tied pair's contribution and selected another
  `lambda`, with every fit converged and no warning.
- `PenalizedFineGrayRegression` dropped every column with standard deviation at
  most 1e-6 (the absolute floor of `ncvreg`), so a covariate in small units
  (`x * 2**-20`) got coefficient 0 with `converged_` True. A column is now
  dropped only when it is constant up to rounding (standard deviation within
  `1e3 * eps` of its largest deviation from its median, so that an exact
  shift of the column does not change the decision). Columns with a small but
  real spread are kept, which differs from `ncvreg`.
- `.crm` format versions follow how a model predicts. A `FineGrayRegression`
  fitted by this version predicts from its log baseline (and from the centre
  when one was kept), which 0.11.0 would ignore, so it is saved as format
  version 2, or 3 when its baseline needs the two-part log scale above; 0.11.0
  refuses both rather than predict differently. A model loaded from a 0.11.0
  file still predicts as 0.11.0 did and is saved as version 1.

## [0.11.0] — 2026-12-08

Responses to pyOpenSci review #340 (reviewer 2, second round), and an audit of
the same kind of problem across the package.

### Changed (results change)

- **Competing-risks C-index now follows Wolbers et al. (2014).** One estimator
  serves `concordance_index_cr` (unweighted, Section 3.2), `concordance_index_uno_cr`
  (inverse-probability-of-censoring weighted, eq. 3.4), `concordance_index_ci`,
  `concordance_index_delta_ci`, `score` on every estimator, `oob_score`, and OOB
  permutation importance (only the deprecated `weights=` path keeps the 0.10.0
  calculation). Two changes from 0.10.0:
  - Subjects with a competing event before a case's event are comparators, as
    they never have the event of interest. The 0.10.0 unweighted index
    (`concordance_index_cr`, `score`, `oob_score`) dropped them; the weighted
    index already kept them.
  - Censoring weights use the Kaplan-Meier estimate of the censoring
    distribution, where only `event == 0` is censoring. 0.10.0 followed
    randomForestSRC, which counts every event code other than 1 as censoring,
    so results changed when causes were renumbered.
  The weighted C-index matches `pec::cindex(..., cause=, cens.model="marginal")`,
  the implementation cited by Wolbers et al., to 1e-12 on 23 of 24 reference
  points (`tests/cross_check_pec_cindex.R`). The 24th has a case with zero
  censoring survival, where pec returns NaN and comprisk leaves the case out.
  Numbers differ from randomForestSRC's C-index; see the documentation.
- `concordance_index_ci` and `concordance_index_delta_ci` derive their standard
  errors from the influence function of the new estimator, including the
  censoring term. It is the exact derivative of the estimator with respect to
  each subject's weight, tied censoring times included. Checked against that
  derivative computed numerically, the bootstrap, and simulated coverage (95%
  intervals covered 94-95% of the time in the designs tested). Under heavy
  censoring without `tau`, the sparse right tail makes the standard error too
  small: with 70% censoring and 400 subjects it was about 20% low and 95%
  intervals covered about 87-90%. Setting `tau` fixes this (coverage 94-95%);
  the docstrings and the C-index page recommend it.
- `tau` truncates the cases only (`time <= tau`); comparators are not restricted.
  0.10.0 dropped comparators beyond `tau` as well.
- Rows with a NaN estimate, time or event code are dropped consistently by every
  C-index function. A cause with no events gives 0.5 with a warning from
  `concordance_index_cr`, `score` and `oob_score`, however the causes are
  numbered (0.10.0 raised only when the code was above the largest one).
  A case with zero estimated censoring survival (an infinite weight) is left
  out with a warning.
- Ties: a case and a subject censored at the same time form a usable pair (the
  `pec` convention); two cases at the same time do not. Data with such ties can
  give different values from 0.10.0.
- `PenalizedFineGrayRegression` standard errors use the full information of the
  weighted partial likelihood in the sandwich, instead of the diagonal working
  curvature of the coordinate descent (crrp's approximation). As `lambda -> 0`
  they now equal `FineGrayRegression`'s model-based standard errors, and they no
  longer depend on where covariates are centred with `standardize=False`. As in
  Fan & Li (2001, eq. 3.10, here in its model-based form) the sandwich covers
  the coefficients an L1-type penalty selects; those it sets to zero have no standard error (NaN). Ridge
  selects nothing and keeps every standard error. On the bundled datasets the
  selected coefficients' standard errors differ from crrp's LASSO path by up to
  7% (pbc) and 2% (follic).
- `compute_uno_weights` uses the same censoring estimate, so its weights no
  longer depend on how causes are numbered.
- `CompetingRiskForest.predict_risk`, `predict` and `score` now default to
  `kind="integrated_cif"`: the cumulative incidence integrated over the time
  grid, which accounts for competing causes. This is randomForestSRC's
  `predicted` and the score `predict_oob_risk` already returned. The 0.10
  default, the cause-specific cumulative hazard summed over the grid, remains
  available as `kind="integrated_chf"`; its docstring had wrongly said it
  mirrored randomForestSRC. On two clinical cohorts (18,820 and 47,612
  held-out patients) the new default ranked patients better under both the
  weighted and unweighted C-index; risk scores and `score()` values change.

### Documentation

- `CompetingRiskForest(max_depth=...)` and the benchmarks page ("Tree depth")
  say that tree depth changes held-out discrimination in either direction
  depending on the cohort, compare the default depth with randomForestSRC
  3.10.0 on two cohorts, and recommend tuning it per cohort. The default (15)
  is unchanged.

### Deprecated

- `concordance_index_uno_cr(weights=...)`: still honours the given weights, with
  the earlier per-subject weighting, and warns. Weights saved from 0.10.0
  reproduce the 0.10.0 value; weights recomputed with `compute_uno_weights` in
  0.11.0 can differ, since it now uses the censoring-only Kaplan-Meier. Omit `weights` for the Wolbers
  estimator. Removal in 0.12.0.
- `gmin` and weight keyword arguments of `concordance_index_ci` and
  `concordance_index_delta_ci`: no effect, warn; use `tau`. Removal in 0.12.0.
- `compute_uno_weights`: its weights were only used by the deprecated
  `weights=` argument. Warns; removal in 0.12.0.

### Fixed

- `PenalizedFineGrayRegression`: ridge and elastic-net standard errors used the
  lasso penalty correction because the mixing parameter was not passed to the
  standard-error step; MCP and SCAD with a ridge admixture had the same problem.
  The penalty is now one specification shared by the solver and the standard
  errors.
- `PenalizedFineGrayRegression(standardize=False)` fitted uncentred covariates
  directly, where the coordinate descent converges slowly or not at all (a
  covariate shifted by 50 did not converge in 10,000 sweeps). Covariates are
  now always centred, which leaves the model and coefficients unchanged.
- `PenalizedFineGrayRegression(cv=...)`: folds without cause-of-interest events
  on both sides are skipped explicitly; every lambda is summed over the same
  valid folds; `fit` raises when no fold is valid (it used to select a lambda
  from all-NaN fold deviances turned into zeros). New `cv_n_valid_folds_`,
  and a warning when folds are skipped; `lambda_1se_` is `None` with a single
  valid fold.
- `CompetingRiskForest` default (histogram) mode counted subjects censored
  before the first event time as at risk at the first grid time, so its CIF
  drifted from Aalen-Johansen with early censoring. It now matches
  Aalen-Johansen and reference mode. The split statistics no longer count them
  as at risk either, so default-mode trees can change too. Such subjects still
  count toward `min_samples_leaf` on the side of the split they fall, on CPU
  and GPU.
- `oob_score` counted rows that were never out-of-bag as risk 0. Such rows now
  have no OOB prediction (NaN) and are left out. `predict_oob_risk` documents
  that it returns the integrated CIF.
- `CumulativeIncidence.timepoints` and `CIFCurve.evaluate` return NaN beyond
  the stratum's last observed time, as `cmprsk::timepoints` does (new
  `CIFCurve.last_time`). Fitting `CumulativeIncidence` on empty input now
  raises instead of returning empty curves.
- `score_cr`: iAUC and IBS average over a window fixed by the point estimate and
  shared by every bootstrap replicate; warnings say when AUC is undefined at
  some eval times and when replicates that cannot score the whole window are
  left out of the iAUC/IBS intervals.
- `CompetingRiskForest` and `gray_test` reject a cause with no events in the
  data (`gray_test` returned p = 1).
- Regression estimators' `score` honours `cencode`; the forest's `score` and
  `oob_score` default to the forest's `cause` (`oob_score` used cause 1).

- `FineGrayRegression` and `PenalizedFineGrayRegression` with `cencode != 0`
  and the cause of interest coded 0 fitted the censored subjects as the cause:
  the censoring code was recoded but the cause was not. Events and cause are
  now recoded together (also in `score`), and `cause == cencode` raises.
- With `cengroup`, the censoring survival of a stratum past its last observed
  time is 0, as in `cmprsk::crr`; it used to stay at its last value, which
  changed the fit when cause-of-interest events fell after another stratum's
  follow-up. `cengroup` labels need not be integers (non-integer labels were
  truncated, merging strata).
- `CauseSpecificCox` accepts `cencode`, so its `score` tells censoring from
  competing events (the fit does not depend on it).

- `CompetingRiskForest.compute_importance` validates `causes` on the OOB path
  too (`causes=[0]` silently scored the last cause against censored rows), and
  a forest with `cause_weights` can score a subset of causes (it raised).
  Refitting clears the cached `feature_importances_`.
- `CompetingRiskForest.shap_values(time_aggregate="integrated_cif")` explains
  the default `predict_risk` score (base plus SHAP values equals it); the docs
  no longer point to `"sum"` for that.
- `CompetingRiskForest.predict_risk` and `predict_oob_risk` default to the
  forest's `cause`, as `score` and `oob_score` do (`predict` stays cause 1).
- `minimal_depth` selects no variable that no tree splits on (an all-stump
  forest selected every variable).

- `score_cr` and `calibration_cr` validate their inputs: `cause=0`, negative
  or non-integer event codes, and missing or non-finite times or predictions
  raise (they were scored silently); a cause with no events in the test set
  warns.
- `score_cr` at eval times beyond the last observed time reports NaN with a
  warning. Before, the Brier score there was NaN or a number depending on
  whether the last observed time was censored.
  At the last observed time, where the censoring survival can be 0 but nobody
  is followed past it, AUC and Brier are now reported (they were NaN). Per-time
  bootstrap intervals are NaN where the point estimate is, and replicates left
  out of an interval are counted in a warning. The docs state the IBS span
  (eval times only, not from time 0 as in `riskRegression`).

- The forest no longer depends on how the causes are numbered. The composite
  (`logrankCR`) split statistic summed the per-cause terms in cause-number
  order, and floating-point rounding of that sum could break an exact tie
  between candidate splits differently after renumbering. Per-cause sums are
  now combined in value order (CPU, GPU and reference mode), so renumbering
  the causes gives identical trees. Forests fitted with the same seed can
  differ from 0.10 at such ties. `equivalence="rfsrc"` keeps rfSRC's
  cause-order sum.
- On the GPU, the split kernel failed to launch when its shared memory went
  over CUDA's 48 KB default per block (many causes on a fine split grid,
  e.g. 5 or more causes with `split_ntime=None`). It now opts in to the
  device's larger limit, and raises a clear error if even that is too small.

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
