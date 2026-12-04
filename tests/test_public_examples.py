"""Every public function and estimator has a runnable example.

pytest runs the examples (``--doctest-modules``); this test makes a missing
one fail. Result containers are excluded: the function that returns each one
has the example.
"""

from __future__ import annotations

import inspect

import pytest

import comprisk

RESULT_CONTAINERS = {"ConcordanceCI", "DeltaConcordanceCI", "GrayTestResult", "ScoreResult"}

PUBLIC = [
    name
    for name in comprisk.__all__
    if callable(getattr(comprisk, name)) and name not in RESULT_CONTAINERS
]


@pytest.mark.parametrize("name", PUBLIC)
def test_public_object_has_an_example(name):
    doc = inspect.getdoc(getattr(comprisk, name)) or ""
    assert "Examples\n--------" in doc and ">>> " in doc, f"{name} has no Examples section"
