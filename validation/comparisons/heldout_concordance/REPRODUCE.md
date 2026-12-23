# Reproduce the CHF and SEER held-out concordance benchmarks

These scripts reproduce the ARC comparison of the default risk rankings from two 100-tree forests. Both forests use the same training and test patients within each cohort. The scripts use comprisk commit `89682a2` unless `SRC370` names another source tree, and the R fits use randomForestSRC 3.6.2. The three fit seeds are 42, 43 and 44. Run the jobs on a system with authorized access to the benchmark inputs.

## Inputs and environment

- The CHF staging step imports `load_chf()` from the original benchmark installation at `~/crforest-bench/validation/spikes/kappa/exp1_chf_smoke.py`. The institution-held loader returns the feature matrix, follow-up times, event codes and feature names in the original row order. The historical loader imputes missing feature values using medians computed before the train/test split. Reproducing its numbers requires that same preprocessing. The loader and cohort are supplied by the data custodian.
- SEER staging uses the original cleaned full-cohort Parquet file and the two original zero-based index files. Expected paths are in `stage.py`. Use the original row order and index files. The target is heart failure admission for CHF and breast cancer death for SEER.
- The Slurm files contain the original ARC module, environment, partition and directory names. For a new authorized installation, point those paths to equivalent local resources. The staging/report environment used Python 3.10.4, NumPy 2.2.6, pandas 2.3.3 and PyArrow 24.0.0. The scoring environment used Python 3.12.5, NumPy 2.4.6, pandas 3.1.2 and Numba 0.65.1. The R environment used R 4.4.1. The primary jobs used 32 CPU threads on an Intel Xeon 6767P.
- `report.py` additionally reads two archived April timing summaries to cross-check the original native rfSRC C-index. These summaries are optional for computing the new estimates. The estimates and intervals are available directly in the per-seed aggregate JSON files.

## Run on ARC

Place the seven scripts in a fresh working directory matching the path in the Slurm files (historically `~/comprisk-bench-370`). Run these commands from that directory. Existing per-seed outputs are reused, so use a fresh output location when changing an input, version or fit configuration.

```bash
for cohort in chf seer; do
    primary=$(sbatch --parsable run.sbatch "$cohort")
    sbatch --dependency="afterok:$primary" sensitivity.sbatch "$cohort"
done
```

The primary job runs `stage.py`, then `predict.R` and `score.py` for each seed. The R prediction is `pred$predicted[, 1]`, the integrated cumulative incidence for the target event. The Python prediction is the default `predict_risk(cause=1)`. At commit `89682a2` that default summed the cause-specific cumulative hazard on the model's time grid (comprisk C 0.838 on CHF, 0.836 on SEER). From comprisk 0.11 the default is the integrated cumulative incidence, the same summary as rfSRC's (comprisk C 0.841 and 0.838 with 0.11, 0.842 and 0.837 with 0.13). Those numbers come from fitting each release on the same staged split and scoring it against the same rfSRC predictions; to repeat them, set `SRC370` to that release's source tree. With 0.11 or later, pass `kind="integrated_chf"` to reproduce the earlier numbers.

For each seed, `aggregate-<seed>.json` contains the full-follow-up weighted and unweighted Wolbers C values and the paired 95% interval for the weighted difference (comprisk minus rfSRC). The sensitivity job reuses the same predictions and writes `tau90-aggregate-<seed>.json`. Its cutoff is the 90th percentile of all observed event times on the holdout, using both event types and linear interpolation. Each cohort uses one cutoff for every seed and both libraries. Report the mean point estimate across seeds and the interval for each seed separately, since all three seeds use the same patients.

Once both jobs in each cohort finish, the historical aggregate cross-check can be run with the archived summaries in place:

```bash
~/crforest-bench/.venv/bin/python report.py > combined-aggregate.json
```

All fitting and scoring intermediates, including the staged CSV and patient-level risks, stay inside the authorized compute environment. The archive contains only this run guide and the seven scripts.
