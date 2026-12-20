"""Write the comprisk 0.12.0 Fine-Gray archives in tests/fixtures.

Run with comprisk 0.12.0 importable, from the repository root:
    PYTHONPATH=<0.12.0 checkout>/src python tests/fixtures/make_fg_v0_12_0.py
"""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def main() -> None:
    import comprisk
    from comprisk import FineGrayRegression
    from comprisk._serialize import FORMAT_VERSION

    # The working tree also says 0.12.0 until the next release; 0.12.0 itself
    # writes format versions up to 3.
    assert comprisk.__version__ == "0.12.0" and FORMAT_VERSION == 3, comprisk.__file__
    print("using", comprisk.__file__)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures")

    x = np.r_[np.ones(15), np.zeros(5), np.ones(5), np.zeros(15)][:, None]
    time, event = np.repeat([1.0, 2.0], 20), np.repeat([1, 2], 20)
    split_x = np.array([2.0**53, 2.0**53, 1, 0, 1, 0, 0, 0, 0, 0])[:, None]
    split_t = [0, 0, 1, 1, 2, 2, 2, 2, 2, 2]
    split_e = [1, 0, 1, 1, 2, 0, 0, 2, 0, 0]
    models = {
        "plain": (FineGrayRegression().fit(x, time, event), x),
        "centred": (FineGrayRegression().fit(x + 1e9, time, event), x + 1e9),
        "split": (
            FineGrayRegression(gtol=1e-8, max_iter=100).fit(split_x, split_t, split_e),
            split_x,
        ),
    }
    predictions = {}
    for name, (model, rows) in models.items():
        path = out / f"fg_v0_12_0_{name}.crm"
        model.save(path)
        with zipfile.ZipFile(path) as zf:
            print(name, json.loads(zf.read("meta.json"))["format_version"], sorted(zf.namelist()))
        predictions[name] = model.predict_cumulative_incidence(rows)
    np.savez(out / "fg_v0_12_0_predictions.npz", **predictions)


if __name__ == "__main__":
    main()
