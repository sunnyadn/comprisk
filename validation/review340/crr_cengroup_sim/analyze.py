"""Usage: python analyze.py DESIGN crr.csv comprisk.csv  -> prints a summary table."""

import sys

import numpy as np
import pandas as pd

design, rf, pf = sys.argv[1:4]
TRUE = np.array([0.5, -0.5])
r = pd.read_csv(rf)
p = pd.read_csv(pf)
m = r.merge(p, on=["rep", "coef"])
ok = m.groupby("rep").apply(
    lambda s: bool(s.conv_cg.all() and s.conv.all() and s.conv_cr.all()), include_groups=False
)
m = m[m.rep.isin(ok[ok].index)]
R = m.rep.nunique()
print(f"design {design}: {R} replicates with all fits converged")
print("check: max |beta crr(cengroup) - beta comprisk| =", float(np.abs(m.b_crr_cg - m.b_cr).max()))
z = 1.959963984540054
for j in (1, 2):
    s = m[m.coef == j]
    beta = TRUE[j - 1]
    print(f"\ncoefficient x{j} (true {beta:+.2f})")
    print(
        f"  {'method':32s} {'mean b':>8s} {'emp SD':>8s} {'mean SE':>8s} {'SE/SD':>7s} {'95% cov':>8s}"
    )
    for lab, b, se in (
        ("crr, cengroup (stratum-restricted)", s.b_crr_cg, s.se_crr_cg),
        ("comprisk, cengroup (all events)", s.b_cr, s.se_cr),
        ("crr, no cengroup (misspecified G)", s.b_crr, s.se_crr),
    ):
        sd = b.std(ddof=1)
        # Monte Carlo SE of SE/SD via the delta method (SD of normal sample ~ SD/sqrt(2(R-1)))
        ratio = se.mean() / sd
        ratio_mce = ratio * np.sqrt(1 / (2 * (R - 1)) + se.var(ddof=1) / (R * se.mean() ** 2))
        cov = np.mean(np.abs(b - beta) <= z * se)
        cov_mce = np.sqrt(cov * (1 - cov) / R)
        print(
            f"  {lab:32s} {b.mean():8.4f} {sd:8.4f} {se.mean():8.4f} {ratio:5.3f}±{ratio_mce:.3f} {cov:.3f}±{cov_mce:.3f}"
        )
    d = (s.se_crr_cg - s.se_cr) / s.se_cr
    print(
        f"  paired SE difference crr(cengroup) vs comprisk: mean {d.mean():+.4%}, "
        f"SD {d.std(ddof=1):.4%}, range [{d.min():+.3%}, {d.max():+.3%}]"
    )
    # coverage disagreement: replicates where exactly one method covers
    c1 = np.abs(s.b_crr_cg - beta) <= z * s.se_crr_cg
    c2 = np.abs(s.b_cr - beta) <= z * s.se_cr
    print(
        f"  replicates where the two intervals disagree on coverage: {int((c1 != c2).sum())} of {R}"
    )
