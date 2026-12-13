"""Generate replicates from a true Fine-Gray model with two censoring groups.

Cause-1 subdistribution (Fine & Gray 1999, Section 5):
    F1(t | x) = 1 - (1 - p (1 - exp(-t)))^exp(x b1)
Cause 2 has probability (1 - p)^exp(x b1) and exponential time with rate exp(x b2).
Censoring depends only on the group g, and x1 is correlated with g, so
censoring is independent of (T, cause) given g: IPCW stratified by g is valid,
unstratified IPCW is not.

Usage: python gen.py OUT.csv DESIGN N_REP N SEED
"""

import sys

import numpy as np

DESIGNS = {
    # A: a moderate design. Group 1 heavily censored, group 0 lightly.
    "A": dict(p=0.4, b1=(0.5, -0.5), b2=(0.3, 0.3), cens_rate=(0.05, 1.5), shift=1.0),
    # B: aimed at the largest crr/comprisk gap. Many competing events (small p),
    # extreme censoring contrast, strong group-covariate link.
    "B": dict(p=0.2, b1=(0.5, -0.5), b2=(0.5, 0.5), cens_rate=(0.02, 3.0), shift=2.0),
}


def one(rng, n, d):
    g = rng.integers(0, 2, n)
    x1 = d["shift"] * g + rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    e1 = np.exp(d["b1"][0] * x1 + d["b1"][1] * x2)
    p = d["p"]
    p1 = 1 - (1 - p) ** e1  # P(cause 1 | x)
    cause = np.where(rng.random(n) < p1, 1, 2)
    u = rng.random(n)
    inner = (1 - u * p1) ** (1 / e1)
    t1 = -np.log(1 - (1 - inner) / p)
    rate2 = np.exp(d["b2"][0] * x1 + d["b2"][1] * x2)
    t2 = rng.exponential(1 / rate2)
    t = np.where(cause == 1, t1, t2)
    c = rng.exponential(1 / np.asarray(d["cens_rate"])[g])
    time = np.minimum(t, c)
    event = np.where(t <= c, cause, 0)
    return time, event, x1, x2, g


if __name__ == "__main__":
    out, design, n_rep, n, seed = (
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
    )
    d = DESIGNS[design]
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_rep):
        time, event, x1, x2, g = one(rng, n, d)
        rows.append(np.column_stack([np.full(n, r), time, event, x1, x2, g]))
    a = np.vstack(rows)
    np.savetxt(
        out,
        a,
        delimiter=",",
        header="rep,time,event,x1,x2,g",
        comments="",
        fmt=["%d", "%.10g", "%d", "%.10g", "%.10g", "%d"],
    )
