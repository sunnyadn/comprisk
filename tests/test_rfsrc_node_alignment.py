"""equivalence="rfsrc" trees agree node by node with randomForestSRC.

Runs where ``Rscript`` can load randomForestSRC (and jsonlite); elsewhere it
skips and says why. ``COMPRISK_RFSRC_LIB`` selects another R library
directory; ``COMPRISK_RFSRC_RNG`` passes a protocol to ``rfsrc.RNGversion``."""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from validation.alignment import rfsrc_nodes


def _rfsrc_unavailable() -> str | None:
    if shutil.which("Rscript") is None:
        return "Rscript not found"
    lib = os.environ.get("COMPRISK_RFSRC_LIB", "")
    expr = (
        f"library(randomForestSRC, lib.loc = '{lib}')" if lib else "library(randomForestSRC)"
    ) + "; library(jsonlite)"
    r = subprocess.run(["Rscript", "-e", expr], capture_output=True, text=True)
    return None if r.returncode == 0 else "R cannot load randomForestSRC and jsonlite"


_REASON = _rfsrc_unavailable()
pytestmark = pytest.mark.skipif(_REASON is not None, reason=_REASON or "")


@pytest.mark.parametrize("dataset", ["pbc", "follic", "hd", "synthetic"])
@pytest.mark.parametrize("config", [c.name for c in rfsrc_nodes.CONFIGS])
def test_every_node_matches_rfsrc(dataset, config):
    from validation.datasets import load as load_dataset
    from validation.splits import _SPLITS_DIR

    X, time, event = load_dataset(dataset)
    split = pd.read_parquet(_SPLITS_DIR / f"{dataset}.parquet")
    row = split[split["seed"] == 1]
    tr = np.sort(row.loc[row["fold"] == "train", "sample_id"].to_numpy(np.int64))
    te = np.sort(row.loc[row["fold"] == "test", "sample_id"].to_numpy(np.int64))
    cfg = next(c for c in rfsrc_nodes.CONFIGS if c.name == config)
    res = rfsrc_nodes.compare_cell(
        X,
        time,
        event,
        tr,
        te,
        cfg,
        1,
        rlib=os.environ.get("COMPRISK_RFSRC_LIB") or None,
        rng=os.environ.get("COMPRISK_RFSRC_RNG") or None,
    )
    assert res["unmatched"] == 0, res
    assert res["identical_trees"] == res["trees"], res
    # Held-out rows fall into the same leaves too.
    assert res["max_cif"] < 1e-12, res
