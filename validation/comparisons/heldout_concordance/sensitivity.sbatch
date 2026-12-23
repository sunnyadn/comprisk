#!/bin/bash
#SBATCH --job-name=cr-tau370
#SBATCH --partition=cpu2019,cpu2021,cpu2022,cpu2023,cpu2025
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=tau-%j.log
set -euo pipefail
umask 077
cohort="${1:?cohort}"
case "$cohort" in chf|seer) ;; *) exit 2 ;; esac
root="$HOME/comprisk-bench-370"
export SRC370="${SRC370:-$HOME/comprisk-gpu-366/comprisk-89682a2}"
module load python/3.12.5
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export NUMBA_CACHE_DIR="$root/cache-$cohort-tau"
cd "$root/$cohort"
PYTHONPATH="$SRC370/src" "$HOME/comprisk-gpu-366/.venv/bin/python" "$root/sensitivity.py" "$cohort"
