"""Deprecated paths must be gone by the version their warning names.

This test fails as soon as the package version reaches the removal version
while the deprecated code is still there, so a release cannot ship it by
accident.
"""

from __future__ import annotations

import inspect

import pytest
from packaging.version import Version

import comprisk
from comprisk import _concordance_ci, metrics

REMOVE_IN = Version("0.12.0")


@pytest.mark.parametrize(
    "what, still_there",
    [
        ("compute_uno_weights", lambda: hasattr(metrics, "compute_uno_weights")),
        (
            "concordance_index_uno_cr(weights=)",
            lambda: "weights" in inspect.signature(metrics.concordance_index_uno_cr).parameters,
        ),
        (
            "gmin / weight kwargs of concordance_index_ci and concordance_index_delta_ci",
            lambda: any(
                "gmin" in inspect.signature(f).parameters
                for f in (
                    _concordance_ci.concordance_index_ci,
                    _concordance_ci.concordance_index_delta_ci,
                )
            ),
        ),
    ],
)
def test_deprecated_paths_removed_on_schedule(what, still_there):
    if Version(comprisk.__version__).release >= REMOVE_IN.release:
        assert not still_there(), f"{what} was scheduled for removal in {REMOVE_IN}"
