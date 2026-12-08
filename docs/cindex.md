# Concordance under competing risks

comprisk scores discrimination for a cause of interest with the cause-specific
concordance index of Wolbers et al. (2014). Every C-index in the package uses
the same estimator: `concordance_index_cr` (unweighted), `concordance_index_uno_cr`
(weighted), `concordance_index_ci` and `concordance_index_delta_ci` (with
intervals), `score` on every estimator, `oob_score`, and OOB permutation
importance. The one exception is the deprecated `weights=` argument of
`concordance_index_uno_cr`, which keeps the 0.10 calculation until its removal
in 0.12.0.

## Definition

A pair of subjects `(i, j)` is usable when `i` has the event of interest at
`T_i` and either

- `T_j > T_i`, or `j` is censored at `T_i` (the `pec` convention for a tie
  between an event and a censoring), or
- `j` had a competing event at or before `T_i`.

A subject with a competing event never has the event of interest, so it stays a
comparator. The pair is concordant when the model gives `i` the higher risk;
equal risks count 1/2. C is the share of concordant pairs.

With censoring, each pair is weighted by the inverse probability that both of
its outcomes are observed, estimated with the Kaplan-Meier estimate `G` of the
censoring distribution: `1 / (G(T_i-) G(T_i))` for the first kind of pair and
`1 / (G(T_i-) G(T_j-))` for the second (Wolbers et al. 2014, eq. 3.4). Only
`event == 0` is censoring; competing events are observed outcomes. `tau`
restricts the cases to `T_i <= tau`, so it also changes what is estimated:
concordance for events up to `tau`. The Kaplan-Meier weights assume censoring
independent of the covariates. Set `tau` under heavy censoring: without it
the standard error of `concordance_index_ci` can be about 20% too small (95%
intervals covered about 87-90% with 70% censoring and 400 subjects, 94-95% with
`tau`). It also stabilises the right tail, where few
subjects remain uncensored.

The weighted estimator matches `pec::cindex(..., cause=, cens.model="marginal")`,
the implementation cited by Wolbers et al. (2014), to 1e-12 on 23 of the 24
reference points in `tests/cross_check_pec_cindex.R`. At the 24th a case has
zero estimated censoring survival, so its weight is infinite: pec returns NaN
and comprisk leaves that case out. `concordance_index_ci` adds an
influence-function standard error that includes the uncertainty from estimating
`G`.

## Why the numbers differ from randomForestSRC

randomForestSRC reports two competing-risks C-indices, and both differ from the
definition above:

- **Unweighted (`use.uno = FALSE`)** drops every subject with a competing event
  before scoring, so those subjects are never comparators.
- **Weighted (`use.uno = TRUE`, the default in 3.10.0)** builds its censoring
  weights treating every event code other than 1 as censoring. Weights then
  change when causes are renumbered, and differ from 1 even when nobody is
  censored.

Four people, nobody censored: two are hospitalised (cause 1) and two die before
hospitalisation (cause 2), with times 1-4, causes 2, 1, 2, 1, and cause-1 risks
0.5, 0.8, 0.9, 0.1. By the definition above there are five usable pairs, two of
them concordant.

| Implementation | Unweighted C | Weighted C |
|---|---:|---:|
| comprisk, `pec` | 0.40 | 0.40 |
| randomForestSRC 3.10.0 | 1.00 | 0.28 |

Given the correct weights (all 1 here), randomForestSRC's weighted calculation
also returns 0.40. Reproduce with `python -m validation.cindex.compare_with_rfsrc`;
`validation/cindex/rfsrc_3.10.0_weighted_cindex.R` checks the weighted score on
a 40-person forest fitted with `rfsrc()`.

Therrien and Cao (2022) also report differences between competing-risks C
scores computed by randomForestSRC and by another implementation.

For a paper, it is enough to state the measure and the version, for example:
"Discrimination was assessed with the inverse-probability-of-censoring weighted
cause-specific concordance index of Wolbers et al. (2014), with death before
hospitalisation as a competing event, computed with comprisk 0.11.0."

## References

Wolbers M, Blanche P, Koller MT, Witteman JCM, Gerds TA (2014). Concordance for
prognostic models with competing risks. *Biostatistics* 15(3):526-539.
https://doi.org/10.1093/biostatistics/kxt059

van Geloven N, Giardiello D, Bonneville EF, et al. (2022). Validation of
prediction models in the presence of competing risks: a guide through modern
methods. *BMJ* 377:e069249. https://doi.org/10.1136/bmj-2021-069249

Therrien J, Cao J (2022). Random competing risks forests for large data.
arXiv:2207.11590.
