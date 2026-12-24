"""Read only completed aggregate files and historical per-run benchmark summaries on ARC."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path.home() / "comprisk-bench-370"
logs = Path.home() / "crforest-bench/logs"
old = {"chf": "*-rfsrc-only-41963793.parquet", "seer": "seer-path-b-41964815.parquet"}
allout = {}
for cohort, source in old.items():
    archived = pd.read_parquet(next(logs.glob(source)))
    hist = archived[
        (archived.lib == "rfsrc") & (archived.status == "ok") & (archived.rf_cores == 32)
    ]
    assert set(hist.seed) == {42, 43, 44} and len(hist) == 3
    dest = root / cohort
    result = {}
    for seed in (42, 43, 44):
        paths = [dest / f"aggregate-{seed}.json", dest / f"tau90-aggregate-{seed}.json"]
        if not all(path.exists() for path in paths):
            continue
        main, sensitive = [json.loads(path.read_text()) for path in paths]
        native = float(hist.loc[hist.seed == seed, "harrell_c1"].iloc[0])
        main["original_native_rf"] = native
        for item in [main, sensitive]:
            assert item["seed"] == seed and item["cohort"] == cohort
            delta = item["paired"]
            assert delta["ci_low"] <= delta["estimate"] <= delta["ci_high"]
            assert delta["n"] == main["test_n"]
            assert np.isclose(
                item["comprisk"]["weighted"] - item["rfsrc"]["weighted"],
                delta["estimate"],
                atol=1e-10,
            )
        result[seed] = {"full": main, "tau90": sensitive}
    allout[cohort] = result
print(json.dumps(allout, ensure_ascii=False, indent=1, allow_nan=False))
