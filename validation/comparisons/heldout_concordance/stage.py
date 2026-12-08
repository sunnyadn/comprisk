"""Regenerate the April benchmark's exact split, using only ARC-resident data."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

cohort = sys.argv[1]
bench = Path.home() / "crforest-bench"
if cohort == "chf":
    source = bench / "validation/spikes/kappa/exp1_chf_smoke.py"
    spec = importlib.util.spec_from_file_location("archived_chf_benchmark", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    features, time, event, names = module.load_chf()
    df = pd.DataFrame(features, columns=names)
    df["time"] = time
    df["status"] = event
    perm = np.random.default_rng(42).permutation(len(df))
    train, test = np.split(perm, [int(0.8 * len(df))])
    assert (len(df), len(train), len(test), len(names)) == (94098, 75278, 18820, 58)
else:
    prefix = bench / "seer_breast_full"
    df = pd.read_parquet(str(prefix) + "_clean.parquet")
    train = np.loadtxt(str(prefix) + "_train_idx.txt", dtype=np.int64)
    test = np.loadtxt(str(prefix) + "_test_idx.txt", dtype=np.int64)
    assert (len(df), len(train), len(test), df.shape[1] - 2) == (238057, 190445, 47612, 17)
assert len(df) == len(test) + len(train)
assert np.array_equal(np.sort(np.concatenate([train, test])), np.arange(len(df)))
assert not df.isna().any().any()
data = Path.cwd()
df.to_csv(data / "cohort.csv", index=False)
np.savetxt(data / "train.txt", train, fmt="%d")
np.savetxt(data / "test.txt", test, fmt="%d")
np.savez(
    data / "cohort.npz",
    X=df.drop(columns=["time", "status"]).to_numpy(dtype=np.float64),
    t=df.time.to_numpy(dtype=np.float64),
    e=df.status.to_numpy(dtype=np.int64),
    train=train,
    test=test,
)
print(
    f"{cohort}: n={len(df)}, holdout={len(test)}, holdout events={np.bincount(df.status.to_numpy(dtype=int)[test])}",
    flush=True,
)
