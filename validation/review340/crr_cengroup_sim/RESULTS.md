# Robust SE with several censoring strata: crr vs comprisk (Monte Carlo)

Question: with `cengroup`, cmprsk::crr adds the censoring-weight term q_k(u) only
over cause-1 events in stratum k (crrvv, loop 42, `qu(k,icg(j1))`). comprisk
(branch review-340-r3, 3dc2607) sums over all cause-1 events, which is the
derivative of the score in each subject's weight (tests/test_fine_gray.py::
test_score_residuals_are_the_derivative_of_the_score). Which SE tracks the
sampling SD of beta-hat?

Data (gen.py): true Fine-Gray model (Fine & Gray 1999, Section 5 design),
b1 = (0.5, -0.5) on (x1, x2). Two censoring groups g ~ Bernoulli(0.5),
exponential censoring by group, x1 = shift * g + N(0,1), x2 ~ N(0,1).
Censoring depends only on g, so stratified IPCW is valid and unstratified is not.

- A: p = 0.4, censoring rates (0.05, 1.5), shift 1, n = 500, 2000 replicates
- B (aimed at the largest gap): p = 0.2 (more competing events), rates
  (0.02, 3.0), shift 2, n = 500 and n = 150, 2000 replicates each

Every fit converged. beta-hat from crr(cengroup) and comprisk agree to 5e-15.
R 4.5, cmprsk 2.2-12. Whole run about 2 minutes, single process, nice -n 10.

## Results (SE/SD with Monte Carlo error, 95% coverage ± MC SE)

| design | coef | emp SD | crr cengroup SE/SD | comprisk SE/SD | crr cov | comprisk cov | paired SE diff (crr vs comprisk) | coverage disagreements |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A n=500 | x1 | 0.0744 | 0.977±0.016 | 0.976±0.016 | 0.946±0.005 | 0.946±0.005 | +0.05% (SD 0.15%) | 0/2000 |
| A n=500 | x2 | 0.0790 | 1.005±0.016 | 1.005±0.016 | 0.948±0.005 | 0.948±0.005 | +0.01% (SD 0.08%) | 0/2000 |
| B n=500 | x1 | 0.0844 | 0.964±0.015 | 0.963±0.015 | 0.936±0.005 | 0.936±0.005 | +0.13% (SD 0.32%) | 0/2000 |
| B n=500 | x2 | 0.1057 | 0.999±0.016 | 0.999±0.016 | 0.950±0.005 | 0.950±0.005 | +0.02% (SD 0.10%) | 0/2000 |
| B n=150 | x1 | 0.1557 | 0.965±0.016 | 0.965±0.016 | 0.943±0.005 | 0.943±0.005 | +0.04% (SD 0.41%) | 1/2000 |
| B n=150 | x2 | 0.2049 | 0.956±0.016 | 0.956±0.016 | 0.944±0.005 | 0.943±0.005 | +0.02% (SD 0.19%) | 1/2000 |

Reference, crr without cengroup (misspecified censoring model): coverage for x1
0.907 (A), 0.657 (B n=500), 0.864 (B n=150), from bias in beta-hat, as expected.

## Conclusion

The two SEs are indistinguishable at these sample sizes. Per replicate they
differ by about 0.1-0.4% (at most 3%), while the Monte Carlo error of SE/SD is
about 1.6% and the intervals disagree on coverage in at most 1 of 2000
replicates. Both slightly underestimate the SD for x1 in design B (about 0.96),
equally. The simulation cannot show crr's stratum-restricted term to be worse.
The case for comprisk's version rests on the derivative argument (it is the
influence of each subject's weight through G_k), not on this simulation.

Files: gen.py, fit_crr.R, fit_comprisk.py, analyze.py, run.sh; per-replicate
results crr_*.csv, comprisk_*.csv; summaries summary_*.txt.
