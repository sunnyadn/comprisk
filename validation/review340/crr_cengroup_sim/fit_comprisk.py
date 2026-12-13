"""Usage: python fit_comprisk.py IN.csv OUT.csv  (comprisk from branch review-340-r3)"""

import sys

import pandas as pd

from comprisk import FineGrayRegression

d = pd.read_csv(sys.argv[1])
out = []
for r, s in d.groupby("rep", sort=True):
    X = s[["x1", "x2"]].to_numpy()
    f = FineGrayRegression(robust_se=True).fit(
        X, s.time.to_numpy(), s.event.to_numpy(), cengroup=s.g.to_numpy()
    )
    for j in range(2):
        out.append((r, j + 1, f.coef_[j], f.se_[j], f.converged_))
pd.DataFrame(out, columns=["rep", "coef", "b_cr", "se_cr", "conv_cr"]).to_csv(
    sys.argv[2], index=False
)
