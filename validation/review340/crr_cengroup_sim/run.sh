#!/bin/sh
# Run from the repo root: sh validation/review340/crr_cengroup_sim/run.sh
# Light on purpose: single process, nice -n 10.
set -e
D=validation/review340/crr_cengroup_sim
N_REP=${N_REP:-2000}
N=${N:-500}
for design in A B; do
  nice -n 10 uv run python $D/gen.py $D/data_$design.csv $design $N_REP $N 2026
  nice -n 10 Rscript $D/fit_crr.R $D/data_$design.csv $D/crr_$design.csv
  nice -n 10 uv run python $D/fit_comprisk.py $D/data_$design.csv $D/comprisk_$design.csv
  nice -n 10 uv run python $D/analyze.py $design $D/crr_$design.csv $D/comprisk_$design.csv > $D/summary_$design.txt
  rm $D/data_$design.csv
done
# Small-sample variant of B (seed 7), as in RESULTS.md:
nice -n 10 uv run python $D/gen.py $D/data_B150.csv B $N_REP 150 7
nice -n 10 Rscript $D/fit_crr.R $D/data_B150.csv $D/crr_B150.csv
nice -n 10 uv run python $D/fit_comprisk.py $D/data_B150.csv $D/comprisk_B150.csv
nice -n 10 uv run python $D/analyze.py "B, n=150" $D/crr_B150.csv $D/comprisk_B150.csv > $D/summary_B_n150.txt
rm $D/data_B150.csv
