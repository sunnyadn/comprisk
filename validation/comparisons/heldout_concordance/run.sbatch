#!/bin/bash
#SBATCH --job-name=cr-bench370
#SBATCH --partition=cpu2019,cpu2021,cpu2022,cpu2023,cpu2025
#SBATCH --cpus-per-task=32
#SBATCH --mem=115G
#SBATCH --time=01:00:00
#SBATCH --output=job-%j.log
set -euo pipefail
umask 077
cohort="${1:?cohort}"
case "$cohort" in chf|seer) ;; *) exit 2 ;; esac
root="$HOME/comprisk-bench-370"
export SRC370="${SRC370:-$HOME/comprisk-gpu-366/comprisk-89682a2}"
export R_LIBS_USER="$HOME/crforest-bench/r-libs"
module load python/3.12.5 R/4.4.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMBA_CACHE_DIR="$root/cache-$cohort"
mkdir -p "$root/$cohort"
cd "$root/$cohort"
if [[ ! -s cohort.npz ]]; then
    "$HOME/crforest-bench/.venv/bin/python" "$root/stage.py" "$cohort"
fi
for seed in 42 43 44; do
    [[ -s "aggregate-$seed.json" ]] && continue
    if [[ ! -s "rf-$seed.csv" || ! -s "native-$seed.txt" ]]; then
        Rscript "$root/predict.R" "$seed"
    fi
    PYTHONPATH="$SRC370/src" "$HOME/comprisk-gpu-366/.venv/bin/python" "$root/score.py" "$seed" "$cohort"
done
