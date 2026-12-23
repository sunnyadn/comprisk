import json
import os
import platform
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import comprisk
from comprisk import (
    CompetingRiskForest,
    concordance_index_cr,
    concordance_index_delta_ci,
    concordance_index_uno_cr,
)

assert (
    Path(comprisk.__file__).resolve().is_relative_to(Path(os.environ["SRC370"]).resolve() / "src")
)
seed = int(sys.argv[1])
cohort = sys.argv[2]
nthread = int(os.environ["SLURM_CPUS_PER_TASK"])
with np.load("cohort.npz", allow_pickle=False) as D:
    train, test, X, t, e = (D[n] for n in ("train", "test", "X", "t", "e"))
Xtr, Xte = X[train], X[test]
ttr, etr = t[train], e[train]
t, e = t[test], e[test]
del X
original = pd.read_csv(f"rf-{seed}.csv", float_precision="round_trip")
assert np.array_equal(test, original["idx"])
rf = original["risk"].to_numpy()
prediction = Path(f"python-{seed}.npy")
if prediction.exists():
    py = np.load(prediction, allow_pickle=False)
else:
    forest = CompetingRiskForest(n_estimators=100, n_jobs=nthread, random_state=seed, device="cpu")
    forest.fit(Xtr, ttr, etr)
    py = forest.predict_risk(Xte, cause=1)
    tmp = Path(f"python-{seed}.tmp.npy")
    np.save(tmp, py, allow_pickle=False)
    tmp.replace(prediction)
    del forest
assert py.shape == rf.shape == (len(test),)
assert np.isfinite(rf).all() and np.isfinite(py).all()
out = {
    "cohort": cohort,
    "seed": seed,
    "train_n": len(train),
    "test_n": len(test),
    "train_counts": np.bincount(etr, minlength=3).tolist(),
    "test_counts": np.bincount(e, minlength=3).tolist(),
    "time_range": [float(t.min()), float(t.max())],
    "target_event_time_range": [float(t[e == 1].min()), float(t[e == 1].max())],
    "tau": None,
    "node": platform.node(),
    "nthread": nthread,
    "scorer_source": Path(os.environ["SRC370"]).name,
    "native_rf_reproduced": float(Path(f"native-{seed}.txt").read_text()),
}
with warnings.catch_warnings(record=True) as logs:
    warnings.simplefilter("always")
    for name, score in [("comprisk", py), ("rfsrc", rf)]:
        out[name] = {
            "weighted": float(concordance_index_uno_cr(e, t, score, cause=1, tau=None)),
            "unweighted": float(concordance_index_cr(e, t, score, cause=1)),
        }
    delta = concordance_index_delta_ci(e, t, py, rf, cause=1, tau=None)
    np.testing.assert_allclose(
        delta.estimate, out["comprisk"]["weighted"] - out["rfsrc"]["weighted"], rtol=0, atol=1e-10
    )
    assert delta.n == len(test)
    out["paired"] = asdict(delta)
    out["warnings"] = sorted({str(w.message) for w in logs})
out["cpu"] = next(
    (
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    ),
    "unknown",
)
dest = Path(f"aggregate-{seed}.json")
tmp = dest.with_suffix(".tmp")
tmp.write_text(json.dumps(out, indent=1, allow_nan=False))
tmp.replace(dest)
print(
    "COMPLETE",
    cohort,
    seed,
    "C weighted",
    out["comprisk"]["weighted"],
    out["rfsrc"]["weighted"],
    flush=True,
)
