# comprisk

[![PyPI version](https://img.shields.io/pypi/v/comprisk.svg)](https://pypi.org/project/comprisk/)
[![CI](https://github.com/sunnyadn/comprisk/actions/workflows/ci.yml/badge.svg)](https://github.com/sunnyadn/comprisk/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/sunnyadn/comprisk/graph/badge.svg)](https://codecov.io/gh/sunnyadn/comprisk)
[![Python versions](https://img.shields.io/pypi/pyversions/comprisk.svg)](https://pypi.org/project/comprisk/)
[![docs](https://github.com/sunnyadn/comprisk/actions/workflows/docs.yml/badge.svg)](https://sunnyadn.github.io/comprisk/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19876282-blue)](https://doi.org/10.5281/zenodo.19876282)
[![arXiv](https://img.shields.io/badge/arXiv-2607.09431-b31b1b.svg)](https://arxiv.org/abs/2607.09431)

A Python toolkit for **competing-risks** survival analysis: a scalable,
scikit-learn-compatible competing-risks random survival forest plus the canonical
regression / non-parametric methods — Fine-Gray, Aalen-Johansen CIF, cause-specific
Cox — so applied researchers can drop the Python → R round-trip.

> **Status: alpha** — API may change before v1.0. Renamed from `crforest` in 0.3.1
> (`pip install comprisk`; `from comprisk import CompetingRiskForest`).

## Highlights

- **Four canonical CR methods, native Python** — Fine-Gray (+ penalized),
  cause-specific Cox, Aalen-Johansen CIF, Gray's test — each validated to
  floating-point tolerance against `cmprsk` / `crrp` / `survival`.
- **The only native-Python CR forest** — composite & cause-specific CR log-rank
  splitting, AJ CIF, Nelson-Aalen CHF, Wolbers concordance (matches `pec`), OOB
  Breiman VIMP, Ishwaran minimal depth, exact TreeSHAP.
- **CR-aware evaluation** — `score_cr` (IPCW time-dependent AUC/Brier + bootstrap
  CIs) and `calibration_cr`, replacing the CR-mode `riskRegression::Score()` block;
  `concordance_index_ci` gives a closed-form (no-bootstrap) CI for the Wolbers C-index
  and a paired model-comparison `concordance_index_delta_ci`.
- **Fast** — 10–22× vs randomForestSRC on real EHR, 16.6–544× vs scikit-survival
  (n = 5k → 50k), n = 10⁶ in 63 s — with held-out C-index comparable to
  randomForestSRC. [Benchmarks →](docs/benchmarks.md)
- **Reproducible** — `equivalence="rfsrc"` reproduces rfSRC's per-tree mtry/nsplit
  RNG stream bit-for-bit. [Methodology →](docs/equivalence-vs-rfsrc.md)

## Install

```bash
pip install comprisk          # or:  uv add comprisk
pip install "comprisk[gpu]"   # CUDA 12 preview (faster only at low p today)
```

Python ≥ 3.10. Core deps: numpy, scipy, pandas, joblib, numba, scikit-learn.

## Quickstart

```python
import numpy as np
from comprisk import CompetingRiskForest

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 6))                 # (n, p) features
t1 = rng.exponential(np.exp(-(X[:, 0] + 0.5 * X[:, 1])))  # cause 1, depends on X
t2 = rng.exponential(2.0, size=500)           # cause 2 (competing)
tc = rng.exponential(4.0, size=500)           # censoring
time = np.minimum.reduce([t1, t2, tc])        # (n,) follow-up time
event = np.where((t1 <= t2) & (t1 <= tc), 1, np.where(t2 <= tc, 2, 0))  # 0 = censored

# Defaults: 100 trees, logrankCR, n_jobs=-1.
forest = CompetingRiskForest(n_estimators=200, random_state=42).fit(X, time, event)

cif  = forest.predict_cif(X[:5])          # (5, n_causes, n_times) — Aalen-Johansen
print(forest.oob_score(cause=1))          # out-of-bag Wolbers cause-specific C-index
shap, base = forest.shap_values(X[:10])   # exact TreeSHAP (n, p, n_times, n_causes)
```

Prediction shapes, scoring, cross-validation, VIMP, minimal depth, GPU, and rfSRC
migration — all with runnable code — are in the
**[quickstart](docs/quickstart.md)**. Every estimator here is a real sklearn
estimator — `get_params` / `set_params` / `clone`, and `cross_val_score` /
`Pipeline` / `GridSearchCV` without a wrapper. Fit on a `DataFrame` and
`feature_names_in_` carries your column names through to VIMP output.

Like every survival library, these estimators cannot pass sklearn's full
`check_estimator` suite: it supplies a plain numeric `y`, while competing-risks
data needs both a time and an event per subject (use
[`Surv.from_arrays`](docs/quickstart.md)). Everything outside that constraint —
and sparse `X`, which is unsupported — is covered by
`tests/test_sklearn_compat.py`.

### Regression & non-parametric models

```python
from comprisk import FineGrayRegression

fg = FineGrayRegression(cause=1, robust_se=True).fit(X, time, event)
print(fg.coef_, fg.se_)                    # log subdistribution-HRs
risk = fg.predict_cumulative_incidence(X[:5], times=[1.0])  # cause-1 absolute risk by t = 1
```

`predict` returns a risk score on every estimator: the linear predictor `X @ coef_`
on the regression models and a cause-1 score on the forest. For absolute risk use
`predict_cumulative_incidence` (Fine-Gray) or `predict_cif` (forest).
`CauseSpecificCox` gives hazard ratios only.

| Estimator | Estimates | R parity |
|---|---|---|
| `FineGrayRegression` | subdistribution-hazard ratios | `cmprsk::crr()` (β̂ to `crr()`'s own stopping precision, robust SE at the same β̂ with one censoring stratum) |
| `PenalizedFineGrayRegression` | LASSO / ridge / EN / MCP / SCAD path | `crrp::crrp()` LASSO path to ~1e-6 |
| `CauseSpecificCox` | cause-specific hazard ratios | `survival::coxph()` to 1e-9 |
| `CumulativeIncidence` | non-parametric Aalen-Johansen CIF | `cmprsk::cuminc()` |
| `gray_test` | K-sample test for equal CIFs | `cmprsk::cuminc()$Tests` to 1e-12 |

Worked code for every row is in
[`examples/02_regression_models.ipynb`](examples/02_regression_models.ipynb).

## comprisk vs alternatives

|                                    | comprisk                  | randomForestSRC | scikit-survival       |
|------------------------------------|:-------------------------:|:---------------:|:---------------------:|
| Language                           | Python                    | R               | Python                |
| Native competing risks             | ✓                         | ✓               | ✗ (single-event)      |
| Aalen–Johansen CIF output          | ✓                         | ✓               | n/a                   |
| Cumulative hazard at scale         | ✓                         | ✓               | ✗ (low-memory only)   |
| OOB permutation VIMP               | ✓                         | ✓               | ✗                     |
| Bit-identical reproducibility mode | ✓ (`equivalence="rfsrc"`) | —               | n/a                   |
| Scales to n = 10⁶                  | ✓ (63 s on i7)            | memory-bound    | ✗ / OOM               |
| GPU preview                        | ✓ (CUDA 12)               | ✗               | ✗                     |

scikit-survival's CHF/survival outputs and scaling caveats are detailed in the
[benchmarks](docs/benchmarks.md#vs-scikit-survival-paired-same-machine).

## Benchmarks

Matched-pair, real EHR data (full tables + methodology in [docs/benchmarks.md](docs/benchmarks.md)):

| Cohort | n × p | comprisk | rfSRC (OMP-on) | Speedup |
|---|---|---|---|---|
| CHF (cardio) | tens of thousands × several dozen | 5.6–9.4 s | 84.8–207.3 s | **14–22×** |
| SEER breast | 190k × 17 | 7.0 s | 81.6 s | **11.6×** |

n is the training set. On the held-out patients, scored with the same C-index,
comprisk and rfSRC reach 0.842 and 0.842 (CHF) and 0.837 and 0.827 (SEER). The
speed-up band tracks feature count. Also 16.6–544×
vs scikit-survival (n = 5k → 50k) and n = 10⁶ in 63 s on a consumer i7.

## Roadmap

comprisk is intentionally CR-focused — for non-CR survival (general Cox, AFT,
deep-survival), use [lifelines](https://lifelines.readthedocs.io/) or
[scikit-survival](https://scikit-survival.readthedocs.io/).

- **Shipped (v0.3–0.6):** CR forest, Fine-Gray (+ penalized), cause-specific Cox,
  Aalen-Johansen CIF, Gray's test, `score_cr` / `calibration_cr`.
- **v1.0 (planned):** API freeze + JMLR MLOSS submission.
- **v1.1 (planned):** full GPU rewrite.

## Documentation

📖 **[Full documentation site](https://sunnyadn.github.io/comprisk/)** — searchable, autogenerated API reference.

- [Quickstart](docs/quickstart.md) — common tasks with runnable code
- [API reference](https://sunnyadn.github.io/comprisk/reference/) — full parameter lists
- [Benchmarks](docs/benchmarks.md) — full tables, methodology, reproduction scripts
- [Equivalence vs rfSRC](docs/equivalence-vs-rfsrc.md) — cross-library validation
- [References](docs/REFERENCES.md) — algorithmic provenance
- [Use of generative AI](docs/generative-ai.md) — tools, scale, and what the authors decided

## Examples

Runnable notebooks in [`examples/`](examples) (rendered on GitHub; open in Colab to run):

- [`01_forest_quickstart.ipynb`](examples/01_forest_quickstart.ipynb) — fit → CIF → OOB scoring → VIMP → minimal-depth selection
- [`02_regression_models.ipynb`](examples/02_regression_models.ipynb) — Fine-Gray, cause-specific Cox, AJ by group, Gray's test, penalized FG
- [`shap_explain.py`](examples/shap_explain.py) — interactive [marimo](https://marimo.io) TreeSHAP app

## Development

Requires [`uv`](https://docs.astral.sh/uv/).

```bash
uv venv && uv pip install -e ".[dev]"
uv run pre-commit install
uv run pytest && uv run ruff check .
```

## Use of generative AI

comprisk is developed with an AI coding agent under author review. Roughly 80%
of the test suite and 50% of the library source began as agent drafts. Full
disclosure:
[Use of generative AI](https://sunnyadn.github.io/comprisk/generative-ai/).

## License & citation

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). If you use comprisk in your
research, please cite the paper:

```bibtex
@article{yang_comprisk_2026,
  author        = {Yang, Sunny and Zhao, Weiyan and Zhao, Wanqi},
  title         = {{comprisk: A scikit-learn-compatible Python toolkit for competing-risks survival analysis}},
  year          = {2026},
  eprint        = {2607.09431},
  archivePrefix = {arXiv},
  primaryClass  = {stat.CO},
  url           = {https://arxiv.org/abs/2607.09431},
}
```

To cite a specific release, use the archived Zenodo DOI (concept-level
[10.5281/zenodo.19876282](https://doi.org/10.5281/zenodo.19876282), resolves to
latest) or GitHub's "Cite this repository" button ([`CITATION.cff`](CITATION.cff)).
