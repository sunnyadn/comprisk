# Algorithmic References

This document lists the published references that ground each non-trivial
algorithm in `src/comprisk/`. It is the authoritative source for the
mathematical provenance of the package; every numerical literal,
distributional assumption, and algorithmic step in the cited modules
traces to one of the entries below.

The package is also informed by reference behaviour from
[`randomForestSRC`](https://cran.r-project.org/package=randomForestSRC)
(rfSRC; Ishwaran & Kogalur, GPL-3 licensed), which was used as a
benchmarking target during development. The implementation under
`src/comprisk/` is independent, and its public API uses the string
`equivalence='rfsrc'` purely as a behavioural label, not as a
redistributed component.

The validation harness under `validation/alignment/_rfsrc_patches/`
contains GPL-3 patches against the rfSRC C source for instrumentation
during equivalence diagnostics. That subtree is **excluded from the
PyPI sdist allowlist** (`pyproject.toml [tool.hatch.build.targets.sdist]
include`); see `validation/alignment/_rfsrc_patches/README.md`.

---

## Random number generation (`src/comprisk/_aligned_rng.py`)

* **Park, S.K. & Miller, K.W.** (1988). "Random number generators: good
  ones are hard to find." *Communications of the ACM* 31(10): 1192–1201.
  → Source of the minimum-standard LCG parameters
  `(IA, IM, IQ, IR) = (16807, 2**31 − 1, 127773, 2836)` used by `_Ran1Stream`.

* **Bays, C. & Durham, S.D.** (1976). "Improving a poor random number
  generator." *ACM Transactions on Mathematical Software* 2(1): 59–64.
  → 32-slot shuffle-table convention layered on top of Park-Miller.

* **Press, W.H., Teukolsky, S.A., Vetterling, W.T., Flannery, B.P.** (1992).
  *Numerical Recipes in C: The Art of Scientific Computing*, 2nd ed.,
  Cambridge University Press. §7.1 ("Uniform Deviates").
  → Combines Park-Miller + Bays-Durham as the routine named `ran1`
    (constants and warmup procedure exactly as implemented here);
    fixes the endpoint cap `RNMX = 1 − 1.2e-7`; tabulates the auxiliary
    Lehmer-LCG parameters `(m, a, c) = (714025, 1366, 150889)` used by
    `derive_per_tree_seeds`.

* **Knuth, D.E.** (1997). *The Art of Computer Programming, Vol. 2:
  Seminumerical Algorithms*, 3rd ed., Addison-Wesley. §3.4.2.
  → Reservoir sampling / partial Fisher-Yates SWOR procedure used by
    `AlignedRng.choice` (swap-with-last index pool).

* **Lehmer, D.H.** (1951). "Mathematical methods in large-scale computing
  units." *Proc. 2nd Symposium on Large-Scale Digital Computing
  Machinery*, 141–146.
  → Foundational reference for the multiplicative-congruential LCG
    family used throughout `_aligned_rng.py`.

### Implementation choice not from a publication

The two-stage seed-derivation bookkeeping in `derive_per_tree_seeds`
(advance the auxiliary LCG `2*ntree` times, discard; then advance
another `2*ntree` times and record the negation of each post-step
state, with a skip-zero loop) is empirically determined to align our
stream-B output with a specific reference implementation we benchmark
against. It is six lines of integer arithmetic and is documented inline at
the function's docstring.

---

## Cumulative incidence and K-sample testing (`src/comprisk/cumulative_incidence.py`, `src/comprisk/gray_test.py`)

* **Aalen, O.O. & Johansen, S.** (1978). "An empirical transition matrix for
  non-homogeneous Markov chains based on censored observations."
  *Scandinavian Journal of Statistics* 5(3): 141-150.
  → Source of the Aalen-Johansen estimator of the cause-specific cumulative
  incidence function used throughout the package, including the forest's
  leaf-level CIF tables.

* **Gray, R.J.** (1988). "A class of K-sample tests for comparing the
  cumulative incidence of a competing risk." *The Annals of Statistics*
  16(3): 1141-1154. DOI 10.1214/aos/1176350951.
  → Source of the K-sample test statistic and its variance implemented in
  `gray_test.py`, validated against `cmprsk::cuminc`'s Tests output.

## Concordance metrics (`src/comprisk/metrics.py`)

* **Kaplan, E.L. & Meier, P.** (1958). "Nonparametric estimation from
  incomplete observations." *Journal of the American Statistical
  Association* 53(282): 457–481.
  → Underlying KM estimator for the censoring distribution used by
    `_km_censoring_cr`.

* **Wolbers, M., Koller, M.T., Witteman, J.C.M., Steyerberg, E.W.** (2009).
  "Prognostic models with competing risks: methods and application to
  coronary risk prediction." *Epidemiology* 20(4): 555–561.
  → First adaptation of Harrell's concordance to competing risks; the
    pair structure is formalised in Wolbers et al. (2014) below.

* **Uno, H., Cai, T., Pencina, M.J., D'Agostino, R.B., Wei, L.J.** (2011).
  "On the C-statistics for evaluating overall adequacy of risk
  prediction procedures with censored survival data." *Statistics in
  Medicine* 30(10): 1105–1117.
  → IPCW C-statistic principle. The per-subject weight `1/G(t^-)^2` is used
    only by the deprecated `compute_uno_weights` / `weights=` path.

* **Wolbers, M., Blanche, P., Koller, M.T., Witteman, J.C.M., Gerds, T.A.**
  (2014). "Concordance for prognostic models with competing risks."
  *Biostatistics* 15(3): 526–539.
  → Definition and weights (eq. 3.4) of the cause-specific concordance used
    by `concordance_index_cr` (unweighted) and `concordance_index_uno_cr`
    (weighted); matched against `pec::cindex`.
  → Asymptotic linearity (Lemma 3.1) and the closed-form influence function
    / consistent asymptotic-variance estimator (Web Appendix D) for the
    cause-specific IPCW concordance. Basis for the deterministic variance in
    `concordance_index_ci` / `concordance_index_delta_ci` (pair term +
    censoring-`G` term), checked against the numerical derivative of the
    estimator, the nonparametric bootstrap, and simulated coverage.

* The paired comparison `concordance_index_delta_ci` forms
  `C(A) - C(B)` from the two influence-function expansions above. Its
  standard error is the sample second moment of `phi_A - phi_B`, which is
  the usual influence-function variance of a difference of two asymptotically
  linear estimators evaluated on the same subjects under the same IPCW
  weights. No additional method is introduced.

* **Cole, S.R. & Hernán, M.A.** (2008). "Constructing inverse probability
  weights for marginal structural models." *American Journal of
  Epidemiology* 168(6): 656–664.
  → ESS-truncation principle used by `_choose_gmin_auto` (the
    `gmin='auto'` lower-clip selection).

### Implementation choices not from a publication

* The "events-first" tie convention in the KM-of-censoring (events of
  every cause leave the risk set before censorings at the same time; only
  `event == 0` is censoring) is the de-facto standard in the R `survival`
  and `prodlim` packages, but is rarely spelled out in published papers.
  Annotated inline in `_km_censoring_cr`.

* The symmetric `sqrt(w_i) * sqrt(w_j)` weighting of case-vs-competing
  pairs in the deprecated `weights=` path of `concordance_index_uno_cr`
  was an implementation choice rather than a published formula. The
  default path uses the Wolbers et al. (2014) weights instead.

* The time-tie tolerance `_EPS_T = 1e-9` is an empirically chosen
  IEEE-754 double-comparison threshold, defensible across the range
  `1e-12..1e-6`. Annotated inline.

---

## TreeSHAP attributions (`src/comprisk/_shap.py`, `src/comprisk/_shap_alg2.py`)

* **Lundberg, S.M., Erion, G., Chen, H., DeGrave, A., Prutkin, J.M., Nair, B.,
  Katz, R., Himmelfarb, J., Bansal, N., Lee, S.-I.** (2020). "From local
  explanations to global understanding with explainable AI for trees."
  *Nature Machine Intelligence* 2(1): 56-67. DOI 10.1038/s42256-019-0138-9.
  → Source of the exact TreeSHAP path-dependent algorithm ("Algorithm 2",
  EXTEND / UNWIND / unwound-path-sum recursion) implemented in
  `_shap_alg2.py`.

  comprisk applies that published algorithm unchanged to leaves whose value
  is a `(n_causes, n_times)` cumulative-incidence tensor rather than a
  scalar. Because a Shapley value is linear in the leaf value, the
  recursion produces structural weights `W` once and the attributions are
  recovered as `phi = W @ leaf_table`. This is a computational
  reorganisation of the cited algorithm, not a different attribution
  estimand: for any fixed `(cause, time)` the returned values are the
  TreeSHAP values of that scalar output.

## Permutation variable importance (`src/comprisk/_importance.py`)

* **Breiman, L.** (2001). "Random forests." *Machine Learning* 45(1):
  5–32.
  → OOB permutation-importance algorithm used by
    `_compute_importance_oob_impl`.

* **Ishwaran, H., Kogalur, U.B., Blackstone, E.H., Lauer, M.S.** (2008).
  "Random survival forests." *Annals of Applied Statistics* 2(3):
  841–860.
  → Random Survival Forest extension; mortality scoring concept.

* **Ishwaran, H., Gerds, T.A., Kogalur, U.B., Moore, R.D., Gange, S.J.,
  Lau, B.M.** (2014). "Random survival forests for competing risks."
  *Biostatistics* 15(4): 757–773.
  → Competing-risk extension of RSF; integrated CIF (left-Riemann
    integral over the time grid) used by `_predict_tree_mortality` as
    the per-cause mortality score for OOB scoring.

### Implementation discipline not from a publication

* Per-(tree, feature) permutation seed matrix derived once upfront
  (`_derive_perm_seeds`) so the result is bit-equivalent across
  `n_jobs` values. Implementation invariant tested by
  `tests/test_importance_oob.py`.

* `prefer="threads"` for the per-feature joblib outer loop (so the
  forest's per-tree process pool isn't over-subscribed). Standard
  joblib-nesting hygiene; no specific paper.

---

## Survival-tree primitives

The histogram-tree builder, splitting heuristics, time-grid coarsening,
GPU kernels, and persistence layers under `src/comprisk/_*.py` are
project-internal designs informed by the RSF literature above and by
standard gradient-boosted-tree histogram engineering (LightGBM,
XGBoost, scikit-learn). They are not ports of any specific
implementation.
