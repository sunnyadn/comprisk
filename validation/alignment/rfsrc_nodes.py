"""Node-by-node comparison of ``equivalence="rfsrc"`` forests with randomForestSRC.

Fits the same data, seed and settings in comprisk (``equivalence="rfsrc"``)
and in randomForestSRC (run through ``Rscript``, so no rpy2 is needed), then
walks every tree of both forests in lockstep from the root. Two nodes match
when both are leaves, or when both split on the same feature and send the
same training rows to the left. A node that does not match ends the walk of
its subtree; every node of the randomForestSRC subtree below it counts as
unmatched. The report gives, per configuration, the number of nodes in the
randomForestSRC trees, the number of unmatched nodes, the number of trees
that match completely, and the 95th percentile of the absolute CIF
difference on held-out rows.

Settings that align the two libraries:

* comprisk ``min_samples_split = 2 * nodesize`` and ``min_samples_leaf = 1``
  (randomForestSRC splits a node of at least ``2 * nodesize`` rows and puts
  no floor on the daughters), ``max_depth=None``.
* Without subsampling (``sampsize=1.0``) randomForestSRC runs with
  ``bootstrap="none"``. With subsampling, randomForestSRC runs with
  ``bootstrap="by.user"`` and comprisk's ``inbag_`` matrix.
* randomForestSRC ``ntime=0`` (every event time), comprisk uses every event
  time under the preset.

Features with more distinct values than ``n_bins`` are binned by comprisk
and not by randomForestSRC; nodes that split on such a feature can differ
for that reason alone (all ten features of ``synthetic``, two of ``pbc``).

Run (maintainer):
    python -m validation.alignment.rfsrc_nodes --datasets pbc hd --seeds 1 2 3
    python -m validation.alignment.rfsrc_nodes --rlib /path/to/lib --rng 3.2.3

``--rlib`` selects the randomForestSRC library directory (default: R's own
library path). ``--rng`` passes a protocol to ``rfsrc.RNGversion`` (3.10.0
and later only); leave it out to use the package default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

R_SCRIPT = r"""
a <- commandArgs(TRUE)
lib <- a[1]; dir <- a[2]
if (nzchar(lib)) {
  suppressMessages(library(randomForestSRC, lib.loc = lib))
} else {
  suppressMessages(library(randomForestSRC))
}
cfg <- jsonlite::fromJSON(file.path(dir, "cfg.json"))
if (nzchar(cfg$rng)) rfsrc.RNGversion(cfg$rng)
tr <- read.csv(file.path(dir, "train.csv")); te <- read.csv(file.path(dir, "test.csv"))
args <- list(formula = Surv(time, event) ~ ., data = tr, ntree = cfg$ntree,
             nodesize = cfg$nodesize, nodedepth = -1, mtry = cfg$mtry,
             nsplit = cfg$nsplit, splitrule = cfg$splitrule, ntime = 0,
             seed = -cfg$seed)
if (!is.null(cfg$cause) && length(cfg$cause) > 0) args$cause <- cfg$cause
if (cfg$subsample) {
  samp <- as.matrix(read.csv(file.path(dir, "samp.csv"), header = FALSE))
  args$bootstrap <- "by.user"; args$samp <- samp
} else {
  args$bootstrap <- "none"
}
fit <- do.call(rfsrc, args)
na <- fit$forest$nativeArray
write.csv(na[, c("treeID", "nodeID", "parmID", "contPT")], file.path(dir, "nodes.csv"),
          row.names = FALSE)
pr <- predict(fit, newdata = te)
write.csv(data.frame(t = fit$time.interest), file.path(dir, "grid.csv"), row.names = FALSE)
write.csv(as.vector(pr$cif), file.path(dir, "cif.csv"), row.names = FALSE)
cat(as.character(packageVersion("randomForestSRC", lib.loc = if (nzchar(lib)) lib else NULL)),
    file = file.path(dir, "version.txt"))
"""


@dataclass(frozen=True)
class Config:
    name: str
    ntree: int
    nsplit: int
    nodesize: int = 5
    subsample: bool = False
    splitrule: str = "logrankCR"
    mtry: str = "sqrt"  # "sqrt" -> ceil(sqrt(p)); always below p


CONFIGS: tuple[Config, ...] = (
    Config("one_tree", ntree=1, nsplit=0),
    Config("one_tree_logrank", ntree=1, nsplit=0, splitrule="logrank"),
    Config("five_trees_nsplit10", ntree=5, nsplit=10),
    Config("five_trees_subsample", ntree=5, nsplit=10, subsample=True),
)


def _mtry(cfg: Config, p: int) -> int:
    return min(p - 1, max(1, math.ceil(math.sqrt(p)))) if p > 1 else 1


def fit_comprisk(X, time, event, cfg: Config, seed: int, **extra):
    from comprisk import CompetingRiskForest

    kw = dict(
        n_estimators=cfg.ntree,
        min_samples_split=2 * cfg.nodesize,
        min_samples_leaf=1,
        max_depth=None,
        max_features=_mtry(cfg, X.shape[1]),
        samptype="swor",
        sampsize=None if cfg.subsample else 1.0,
        random_state=seed,
        nsplit=cfg.nsplit,
        splitrule=cfg.splitrule,
        equivalence="rfsrc",
        n_jobs=1,
    )
    kw.update(extra)
    return CompetingRiskForest(**kw).fit(X, time, event)


def comprisk_trees(forest, X):
    from comprisk._binning import apply_bins

    Xb = apply_bins(np.asarray(X, dtype=np.float64), forest.bin_edges_)
    n = X.shape[0]
    out = []
    for t, tree in enumerate(forest.trees_):
        if getattr(forest, "inbag_", None) is not None:
            rows = np.repeat(np.arange(n), forest.inbag_[:, t])
        else:
            rows = np.arange(n)
        out.append(_walk_cr(tree, rows, Xb))
    return out


def _walk_cr(node, rows, Xb):
    if node.is_leaf:
        return {"leaf": True, "n": len(rows)}
    f = int(node.feature)
    go_left = Xb[rows, f] <= node.bin_idx
    return {
        "leaf": False,
        "f": f,
        "left": tuple(sorted(rows[go_left].tolist())),
        "n": len(rows),
        "l": _walk_cr(node.left, rows[go_left], Xb),
        "r": _walk_cr(node.right, rows[~go_left], Xb),
    }


def _walk_rf(recs, pos, rows, X):
    parm, cut = recs[pos[0]]
    pos[0] += 1
    if parm == 0:
        return {"leaf": True, "n": len(rows)}
    f = parm - 1
    go_left = X[rows, f] <= cut
    return {
        "leaf": False,
        "f": f,
        "left": tuple(sorted(rows[go_left].tolist())),
        "n": len(rows),
        "l": _walk_rf(recs, pos, rows[go_left], X),
        "r": _walk_rf(recs, pos, rows[~go_left], X),
    }


def rfsrc_trees(nodes: pd.DataFrame, X, inbag):
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    out = []
    for t, grp in nodes.groupby("treeID", sort=True):
        recs = list(zip(grp["parmID"].to_numpy(int), grp["contPT"].to_numpy(float), strict=True))
        rows = np.repeat(np.arange(n), inbag[:, t - 1]) if inbag is not None else np.arange(n)
        out.append(_walk_rf(recs, [0], rows, X))
    return out


def _size(node):
    return 1 if node["leaf"] else 1 + _size(node["l"]) + _size(node["r"])


def match(rf, cr):
    """Return (matched, unmatched) node counts of the randomForestSRC tree."""
    if rf["leaf"] and cr["leaf"]:
        return 1, 0
    if rf["leaf"] or cr["leaf"] or rf["f"] != cr["f"] or rf["left"] != cr["left"]:
        return 0, _size(rf)
    ml, ul = match(rf["l"], cr["l"])
    mr, ur = match(rf["r"], cr["r"])
    return 1 + ml + mr, ul + ur


def run_rfsrc(dirpath, train_df, test_df, cfg: Config, seed, mtry, inbag, rlib, rng, cause):
    train_df.to_csv(os.path.join(dirpath, "train.csv"), index=False)
    test_df.to_csv(os.path.join(dirpath, "test.csv"), index=False)
    if cfg.subsample:
        pd.DataFrame(inbag).to_csv(os.path.join(dirpath, "samp.csv"), index=False, header=False)
    c = dict(asdict(cfg), seed=seed, mtry=mtry, rng=rng or "", cause=cause or [])
    with open(os.path.join(dirpath, "cfg.json"), "w") as fh:
        json.dump(c, fh)
    script = os.path.join(dirpath, "fit.R")
    with open(script, "w") as fh:
        fh.write(R_SCRIPT)
    env = dict(os.environ, OMP_NUM_THREADS="1", RF_CORES="1")
    subprocess.run(["Rscript", script, rlib or "", dirpath], check=True, env=env)
    nodes = pd.read_csv(os.path.join(dirpath, "nodes.csv"))
    grid = pd.read_csv(os.path.join(dirpath, "grid.csv"))["t"].to_numpy(float)
    cif = pd.read_csv(os.path.join(dirpath, "cif.csv")).iloc[:, 0].to_numpy(float)
    with open(os.path.join(dirpath, "version.txt")) as fh:
        version = fh.read().strip()
    return nodes, grid, cif.reshape(len(test_df), len(grid), -1, order="F"), version


def compare_cell(X, time, event, tr, te, cfg, seed, *, rlib=None, rng=None, cause=None, extra=None):
    """One dataset split, one seed: node counts and the CIF gap."""
    from validation.alignment.equivalence_gate import build_reference_grid, eval_on_ref_grid

    p = X.shape[1]
    forest = fit_comprisk(X[tr], time[tr], event[tr], cfg, seed, **(extra or {}))
    inbag = getattr(forest, "inbag_", None)
    if cfg.subsample and inbag is None:
        raise RuntimeError("subsampled fit has no inbag_")
    cols = [f"x{j}" for j in range(p)]
    train_df = pd.DataFrame(X[tr], columns=cols)
    train_df["time"] = time[tr]
    train_df["event"] = event[tr].astype(int)
    test_df = pd.DataFrame(X[te], columns=cols)
    d = tempfile.mkdtemp(prefix="rfsrc_nodes_")
    try:
        nodes, grid, cif_rf, version = run_rfsrc(
            d, train_df, test_df, cfg, seed, _mtry(cfg, p), inbag, rlib, rng, cause
        )
    finally:
        shutil.rmtree(d, ignore_errors=True)
    rf_trees = rfsrc_trees(nodes, X[tr], inbag if cfg.subsample else None)
    cr_trees = comprisk_trees(forest, X[tr])
    total = unmatched = identical = 0
    for a, b in zip(rf_trees, cr_trees, strict=True):
        m, u = match(a, b)
        total += m + u
        unmatched += u
        identical += u == 0 and _size(b) == _size(a)
    ref = build_reference_grid(time, event)
    cif_cr = forest.predict_cif(X[te])[:, 0, :]
    gap = np.abs(
        eval_on_ref_grid(cif_cr, np.asarray(forest.time_grid_, float), ref)
        - eval_on_ref_grid(cif_rf[:, :, 0], grid, ref)
    )
    return dict(
        nodes=total,
        unmatched=unmatched,
        trees=len(rf_trees),
        identical_trees=int(identical),
        p95_cif=float(np.percentile(gap, 95)),
        rfsrc=version,
    )


def run(datasets, seeds, configs, *, rlib=None, rng=None, logrank_cause=None):
    from validation.datasets import load as load_dataset
    from validation.splits import _SPLITS_DIR

    rows = []
    for ds in datasets:
        X, time, event = load_dataset(ds)
        sp = pd.read_parquet(_SPLITS_DIR / f"{ds}.parquet")
        for cfg in configs:
            for seed in seeds:
                r = sp[sp["seed"] == seed % 10]
                tr = np.sort(r.loc[r["fold"] == "train", "sample_id"].to_numpy(np.int64))
                te = np.sort(r.loc[r["fold"] == "test", "sample_id"].to_numpy(np.int64))
                cause = logrank_cause if cfg.splitrule == "logrank" else None
                res = compare_cell(
                    X, time, event, tr, te, cfg, seed, rlib=rlib, rng=rng, cause=cause
                )
                res.update(dataset=ds, config=cfg.name, seed=seed)
                print(json.dumps(res), flush=True)
                rows.append(res)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["dataset", "config"], sort=False)
        .agg(
            nodes=("nodes", "sum"),
            unmatched=("unmatched", "sum"),
            identical_trees=("identical_trees", "sum"),
            trees=("trees", "sum"),
            p95_cif=("p95_cif", "median"),
        )
        .reset_index()
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=["pbc", "follic", "hd", "synthetic"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--rlib", default=None)
    ap.add_argument("--rng", default=None)
    ap.add_argument("--out", default=None, help="write per-cell results as JSON lines")
    a = ap.parse_args(argv)
    configs = CONFIGS if not a.configs else tuple(c for c in CONFIGS if c.name in a.configs)
    import comprisk

    print(f"comprisk {comprisk.__version__} from {os.path.dirname(comprisk.__file__)}", flush=True)
    df = run(a.datasets, a.seeds, configs, rlib=a.rlib, rng=a.rng)
    if a.out:
        df.to_json(a.out, orient="records", lines=True)
    print(summarize(df).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
