"""comprisk's competing-risks C-index next to randomForestSRC's, on four people.

Two hospitalisations (cause 1) and two deaths before hospitalisation (cause 2),
nobody censored. Wolbers et al. (2014) compare each case with every later
subject and every earlier competing event: five usable pairs, two concordant,
C = 0.40. Run ``python -m validation.cindex.compare_with_rfsrc``; with R and
randomForestSRC installed it also prints randomForestSRC's two scores.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np

from comprisk import concordance_index_cr, concordance_index_uno_cr

TIME = np.array([1.0, 2.0, 3.0, 4.0])
EVENT = np.array([2, 1, 2, 1])
RISK = np.array([0.5, 0.8, 0.9, 0.1])

R_CODE = """
suppressPackageStartupMessages(library(randomForestSRC))
t <- c(1, 2, 3, 4); e <- c(2, 1, 2, 1); s <- c(.5, .8, .9, .1)
p <- cbind(s, -s)
w <- randomForestSRC:::get.uno.weights.train(t, e)$weight
cat(sprintf("randomForestSRC %s unweighted C (competing events dropped): %.4f\\n",
            packageVersion("randomForestSRC"), 1 - get.cindex(t, e, p)[1]))
cat(sprintf("randomForestSRC weighted C (cause 2 counted as censoring): %.4f\\n",
            1 - get.cindex(t, e, p, weight = w)[1]))
"""


def main() -> None:
    print(f"comprisk unweighted C: {concordance_index_cr(EVENT, TIME, RISK, cause=1):.4f}")
    print(f"comprisk weighted C:   {concordance_index_uno_cr(EVENT, TIME, RISK, cause=1):.4f}")
    if shutil.which("Rscript"):
        subprocess.run(["Rscript", "-e", R_CODE], check=False)


if __name__ == "__main__":
    main()
