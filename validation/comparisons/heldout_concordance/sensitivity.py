import json
import os
import sys
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import comprisk
from comprisk import concordance_index_delta_ci, concordance_index_uno_cr
from comprisk.metrics import _wolbers_cindex

assert (
    Path(comprisk.__file__).resolve().is_relative_to(Path(os.environ["SRC370"]).resolve() / "src")
)
cohort = sys.argv[1]
with np.load("cohort.npz", allow_pickle=False) as data:
    idx = data["test"]
    event = data["e"][idx]
    time = data["t"][idx]
tau = float(np.quantile(time[event > 0], 0.90, method="linear"))
for seed in (42, 43, 44):
    primary = json.loads(Path(f"aggregate-{seed}.json").read_text())
    r = pd.read_csv(f"rf-{seed}.csv", float_precision="round_trip")
    assert np.array_equal(r["idx"], idx)
    rf = r["risk"].to_numpy()
    py = np.load(f"python-{seed}.npy", allow_pickle=False)
    assert rf.shape == py.shape == event.shape and np.isfinite(rf).all() and np.isfinite(py).all()
    out = {
        "cohort": cohort,
        "seed": seed,
        "tau": tau,
        "test_events_for_tau": int(np.sum(event > 0)),
        "target_events_through_tau": int(np.sum((event == 1) & (time <= tau))),
    }
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always")
        for name, score in [("comprisk", py), ("rfsrc", rf)]:
            check = _wolbers_cindex(time, event, score, 1, tau=None, ipcw=False)
            np.testing.assert_allclose(check, primary[name]["unweighted"], atol=1e-10, rtol=0)
            out[name] = {
                "weighted": float(concordance_index_uno_cr(event, time, score, cause=1, tau=tau)),
                "unweighted": float(_wolbers_cindex(time, event, score, 1, tau=tau, ipcw=False)),
            }
        delta = concordance_index_delta_ci(event, time, py, rf, cause=1, tau=tau)
        np.testing.assert_allclose(
            delta.estimate,
            out["comprisk"]["weighted"] - out["rfsrc"]["weighted"],
            rtol=0,
            atol=1e-10,
        )
        out["paired"] = asdict(delta)
        out["warnings"] = sorted({str(w.message) for w in logs})
    dest = Path(f"tau90-aggregate-{seed}.json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False))
    tmp.replace(dest)
