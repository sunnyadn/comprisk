# Use of generative AI

comprisk is developed with Claude Code, Anthropic's command-line coding agent,
using Claude Opus and Claude Sonnet models. It works from written
specifications, edits files in this repository, and runs the test suite and the
benchmarks itself. The authors read its diffs and decide what merges.

Roughly 80% of the test suite, 50% of the library source and 90% of the
documentation began as agent drafts, and agent-drafted code appears in every
module. The authors decided the statistical methodology, the choice and
formulation of each estimator, and the validation described below.

Two mechanical checks run on top of that review.

- **In CI, on every push to `main` and every pull request that changes code.** The regression and non-parametric estimators are
  compared with R-generated fixtures committed to the test suite (`cmprsk`,
  `crrp`, `survival`, `riskRegression`). For the forest, CI checks the split
  search against pinned `randomForestSRC` split-level fixtures
  (`tests/test_rfsrc_split_equivalence.py`). A regression in any of these
  fails CI.
- **Run by the maintainer, not in CI.** The end-to-end forest comparison with
  `randomForestSRC` (per-sample risk and pointwise CIF on paired seeds) lives
  in `validation/alignment/` and needs R and `rpy2`. It is run before
  releases that touch the forest.

The authors understand this implementation and take responsibility for the
correctness of the software and the accuracy of the claims made about it.
