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

Numbers pass between Python and R as binary doubles, so a cut read back from
randomForestSRC separates the same rows here as it did there.

Run (maintainer):
    python -m validation.alignment.rfsrc_nodes --datasets pbc hd --seeds 1 2 3
    python -m validation.alignment.rfsrc_nodes --rlib /path/to/lib --rng 3.2.3

``--rlib`` selects the randomForestSRC library directory (default: R's own
library path). ``--rng`` passes a protocol to ``rfsrc.RNGversion`` (3.10.0
and later only); leave it out to use the package default. comprisk's
``rfsrc_rng_version`` follows the protocol randomForestSRC uses.
"""

from __future__ import annotations

import argparse
import functools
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
frame <- function(stem) {
  cols <- jsonlite::fromJSON(file.path(dir, paste0(stem, ".json")))
  path <- file.path(dir, paste0(stem, ".bin"))
  m <- matrix(readBin(path, "double", file.size(path) / 8), ncol = length(cols))
  colnames(m) <- cols
  as.data.frame(m)
}
tr <- frame("train"); te <- frame("test")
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
write.csv(na[, c("treeID", "nodeID", "parmID")], file.path(dir, "nodes.csv"),
          row.names = FALSE)
writeBin(as.double(na$contPT), file.path(dir, "cuts.bin"))
pr <- predict(fit, newdata = te)
writeBin(as.double(fit$time.interest), file.path(dir, "grid.bin"))
writeBin(as.double(pr$cif), file.path(dir, "cif.bin"))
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
    for stem, df in (("train", train_df), ("test", test_df)):
        df.to_numpy(np.float64).ravel(order="F").tofile(os.path.join(dirpath, f"{stem}.bin"))
        with open(os.path.join(dirpath, f"{stem}.json"), "w") as fh:
            json.dump(list(df.columns), fh)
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
    nodes["contPT"] = np.fromfile(os.path.join(dirpath, "cuts.bin"))
    grid = np.fromfile(os.path.join(dirpath, "grid.bin"))
    cif = np.fromfile(os.path.join(dirpath, "cif.bin"))
    with open(os.path.join(dirpath, "version.txt")) as fh:
        version = fh.read().strip()
    return nodes, grid, cif.reshape(len(test_df), len(grid), -1, order="F"), version


def rfsrc_version(rlib=None) -> str:
    """Version of the randomForestSRC that ``Rscript`` loads from ``rlib``."""
    lib = f', lib.loc = "{rlib}"' if rlib else ""
    out = subprocess.run(
        ["Rscript", "-e", f'cat(format(packageVersion("randomForestSRC"{lib})))'],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def rng_protocol(version: str, rng=None) -> str:
    """Seed protocol randomForestSRC ``version`` uses, given ``--rng``."""
    if rng:
        return rng
    major, minor = (int(x) for x in version.split(".")[:2])
    return "3.10.0" if (major, minor) >= (3, 10) else "3.2.3"


@functools.lru_cache(maxsize=1)
def installed_protocol() -> str:
    """Seed protocol of the randomForestSRC in R's own library path."""
    return rng_protocol(rfsrc_version())


def _protocol_kw(protocol: str) -> dict:
    # Releases before r10 have no rfsrc_rng_version and always use 3.2.3.
    import inspect

    from comprisk import CompetingRiskForest

    params = inspect.signature(CompetingRiskForest).parameters
    return {"rfsrc_rng_version": protocol} if "rfsrc_rng_version" in params else {}


def compare_cell(
    X, time, event, tr, te, cfg, seed, *, rlib=None, rng=None, cause=None, extra=None, protocol=None
):
    """One dataset split, one seed: node counts and the CIF gap."""
    from validation.alignment.equivalence_gate import build_reference_grid, eval_on_ref_grid

    p = X.shape[1]
    if protocol is None:
        protocol = rng_protocol(rfsrc_version(rlib), rng)
    kw = {**_protocol_kw(protocol), **(extra or {})}
    forest = fit_comprisk(X[tr], time[tr], event[tr], cfg, seed, **kw)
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
        max_cif=float(gap.max()),
        rfsrc=version,
        protocol=protocol,
    )


def run(datasets, seeds, configs, *, rlib=None, rng=None, weights=None):
    from validation.datasets import load as load_dataset
    from validation.splits import _SPLITS_DIR

    protocol = rng_protocol(rfsrc_version(rlib), rng)
    rows = []
    for ds in datasets:
        X, time, event = load_dataset(ds)
        sp = pd.read_parquet(_SPLITS_DIR / f"{ds}.parquet")
        for cfg in configs:
            for seed in seeds:
                r = sp[sp["seed"] == seed % 10]
                tr = np.sort(r.loc[r["fold"] == "train", "sample_id"].to_numpy(np.int64))
                te = np.sort(r.loc[r["fold"] == "test", "sample_id"].to_numpy(np.int64))
                res = compare_cell(
                    X,
                    time,
                    event,
                    tr,
                    te,
                    cfg,
                    seed,
                    rlib=rlib,
                    rng=rng,
                    cause=weights,
                    extra=None if weights is None else {"cause_weights": weights},
                    protocol=protocol,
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
    ap.add_argument(
        "--weights", nargs="*", type=float, default=None, help="one weight per cause, for both"
    )
    ap.add_argument("--out", default=None, help="write per-cell results as JSON lines")
    a = ap.parse_args(argv)
    configs = CONFIGS if not a.configs else tuple(c for c in CONFIGS if c.name in a.configs)
    import comprisk

    print(f"comprisk {comprisk.__version__} from {os.path.dirname(comprisk.__file__)}", flush=True)
    df = run(a.datasets, a.seeds, configs, rlib=a.rlib, rng=a.rng, weights=a.weights)
    if a.out:
        df.to_json(a.out, orient="records", lines=True)
    print(summarize(df).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
