"""Every public entry point refuses masked array inputs. Entry points are listed
from ``comprisk.__all__``, so a new one fails until it has a valid call here."""

import inspect

import numpy as np
import pytest

import comprisk as cr
from comprisk.cumulative_incidence import CIFCurve

# Methods that take no array input: nothing to mask.
NO_ARRAY_INPUT = {
    "CompetingRiskForest.minimal_depth",
    "CompetingRiskForest.oob_score",
    "CompetingRiskForest.predict_oob_risk",
    "CompetingRiskForest.save",
    "FineGrayRegression.save",
    "PenalizedFineGrayRegression.coef_at",
    "load",
}

# Result containers the library builds; users read them, not construct them.
RESULT_TYPES = {
    "CIFCurve()",
    "ConcordanceCI()",
    "DeltaConcordanceCI()",
    "GrayTestResult()",
    "ScoreResult()",
}


def _public_classes():
    classes = [getattr(cr, name) for name in cr.__all__ if inspect.isclass(getattr(cr, name))]
    # Returned by a public estimator but not exported by name.
    return [*classes, CIFCurve]


def public_entry_points():
    names = set()
    for name in cr.__all__:
        obj = getattr(cr, name)
        if inspect.isfunction(obj):
            names.add(name)
    for cls in _public_classes():
        for klass in cls.__mro__:
            if not klass.__module__.startswith("comprisk"):
                continue
            for attr, value in vars(klass).items():
                if attr.startswith("_"):
                    continue
                if inspect.isfunction(value) or isinstance(value, (classmethod, staticmethod)):
                    names.add(f"{cls.__name__}.{attr}")
        init = vars(cls).get("__init__")
        if inspect.isfunction(init) and len(inspect.signature(init).parameters) > 1:
            names.add(f"{cls.__name__}()")
    return names


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n = 60
    x = rng.normal(size=(n, 2))
    t = rng.exponential(1.0, n) + 0.01
    e = rng.integers(0, 3, n)
    e[:6] = [1, 2, 1, 2, 0, 0]
    return x, t, e


@pytest.fixture(scope="module")
def fitted(data):
    x, t, e = data
    forest = cr.CompetingRiskForest(
        n_estimators=2, mode="reference", random_state=0, n_jobs=1, sampsize=0.6
    ).fit(x, t, e)
    return {
        "forest": forest,
        "fg": cr.FineGrayRegression().fit(x, t, e),
        "pfg": cr.PenalizedFineGrayRegression(n_lambda=3).fit(x, t, e),
        "csc": cr.CauseSpecificCox().fit(x, t, e),
        "aj": cr.CumulativeIncidence().fit(t, e),
    }


def valid_calls(data, fitted):
    """name -> (callable, keyword arguments) that succeeds as given."""
    x, t, e = data
    y = cr.Surv.from_arrays(e, t)
    times = np.array([0.5, 1.0])
    p = np.clip(np.random.default_rng(0).random((len(t), 2)), 0.01, 0.99)
    est = np.random.default_rng(1).random(len(t))
    f = fitted
    calls = {
        "Surv.from_arrays": (cr.Surv.from_arrays, {"event": e, "time": t}),
        "calibration_cr": (
            cr.calibration_cr,
            {"predictions": {"m": p}, "test_time": t, "test_event": e, "eval_times": times},
        ),
        "score_cr": (
            cr.score_cr,
            {
                "predictions": {"m": p},
                "test_time": t,
                "test_event": e,
                "eval_times": times,
                "n_jobs": 1,
                "calibration_at": np.array([1.0]),
            },
        ),
        "concordance_index_ci": (
            cr.concordance_index_ci,
            {"event": e, "time": t, "estimate": est, "cause": 1},
        ),
        "concordance_index_cr": (
            cr.concordance_index_cr,
            {"event": e, "time": t, "estimate": est, "cause": 1},
        ),
        "concordance_index_delta_ci": (
            cr.concordance_index_delta_ci,
            {"event": e, "time": t, "estimate_a": est, "estimate_b": est[::-1].copy(), "cause": 1},
        ),
        "concordance_index_uno_cr": (
            cr.concordance_index_uno_cr,
            {"event": e, "time": t, "estimate": est, "cause": 1},
        ),
        "gray_test": (cr.gray_test, {"time": t, "event": e, "group": (x[:, 0] > 0).astype(int)}),
        "CauseSpecificCox()": (cr.CauseSpecificCox, {}),
        "CauseSpecificCox.fit": (cr.CauseSpecificCox().fit, {"X": x, "y": y}),
        "CauseSpecificCox.predict": (f["csc"].predict, {"X": x}),
        "CauseSpecificCox.score": (f["csc"].score, {"X": x, "time": t, "event": e}),
        "CompetingRiskForest()": (
            lambda **kw: cr.CompetingRiskForest(
                mode="reference", n_estimators=1, n_jobs=1, splitrule="logrank", **kw
            ).fit(x, t, e),
            {"cause_weights": np.array([1.0, 2.0])},
        ),
        "CompetingRiskForest.fit": (
            cr.CompetingRiskForest(mode="reference", n_estimators=1, n_jobs=1).fit,
            {"X": x, "y": y},
        ),
        "CompetingRiskForest.predict": (f["forest"].predict, {"X": x}),
        "CompetingRiskForest.predict_chf": (f["forest"].predict_chf, {"X": x, "times": times}),
        "CompetingRiskForest.predict_cif": (f["forest"].predict_cif, {"X": x, "times": times}),
        "CompetingRiskForest.predict_risk": (f["forest"].predict_risk, {"X": x}),
        "CompetingRiskForest.score": (f["forest"].score, {"X": x, "time": t, "event": e}),
        "CompetingRiskForest.compute_importance": (
            f["forest"].compute_importance,
            {"X_eval": x, "y_eval": y, "n_repeats": 1, "n_jobs": 1},
        ),
        "CompetingRiskForest.shap_values": (
            f["forest"].shap_values,
            {"X": x[:3], "times": times, "n_jobs": 1},
        ),
        "CumulativeIncidence()": (cr.CumulativeIncidence, {"cause_codes": [1, 2]}),
        "CumulativeIncidence.fit": (
            cr.CumulativeIncidence().fit,
            {"time": t, "event": e, "group": (x[:, 0] > 0).astype(int)},
        ),
        "CumulativeIncidence.timepoints": (f["aj"].timepoints, {"t": times}),
        "CIFCurve.evaluate": (f["aj"].curves_[None, 1].evaluate, {"t": times}),
        "FineGrayRegression()": (cr.FineGrayRegression, {}),
        "FineGrayRegression.fit": (
            cr.FineGrayRegression().fit,
            {"X": x, "time": t, "event": e, "cengroup": (x[:, 1] > 0).astype(int)},
        ),
        "FineGrayRegression.predict": (f["fg"].predict, {"X": x}),
        "FineGrayRegression.predict_cumulative_incidence": (
            f["fg"].predict_cumulative_incidence,
            {"X": x, "times": times},
        ),
        "FineGrayRegression.score": (f["fg"].score, {"X": x, "time": t, "event": e}),
        "FineGrayRegression.contrast_var": (
            f["fg"].contrast_var,
            {"contrast": np.array([1.0, -1.0])},
        ),
        "PenalizedFineGrayRegression()": (
            lambda **kw: cr.PenalizedFineGrayRegression(**kw).fit(x, t, e),
            {"lambdas": np.array([0.1, 0.01])},
        ),
        "PenalizedFineGrayRegression.fit": (
            cr.PenalizedFineGrayRegression(n_lambda=3).fit,
            {"X": x, "time": t, "event": e, "cengroup": (x[:, 1] > 0).astype(int)},
        ),
        "PenalizedFineGrayRegression.fit (cv)": (
            cr.PenalizedFineGrayRegression(n_lambda=3, cv=2, n_jobs=1).fit,
            {"X": x, "time": t, "event": e, "cengroup": (x[:, 1] > 0).astype(int)},
        ),
        "PenalizedFineGrayRegression.predict": (f["pfg"].predict, {"X": x}),
        "PenalizedFineGrayRegression.predict_cumulative_incidence": (
            f["pfg"].predict_cumulative_incidence,
            {"X": x, "times": times},
        ),
        "PenalizedFineGrayRegression.score": (f["pfg"].score, {"X": x, "time": t, "event": e}),
    }
    return calls


def masked_copies(value):
    """Masked versions of an array argument: first entry masked."""
    if isinstance(value, dict):
        for key, inner in value.items():
            for masked in masked_copies(inner):
                yield {**value, key: masked}
        return
    if not isinstance(value, np.ndarray):
        return
    if value.dtype.names:
        for field in value.dtype.names:
            m = np.ma.array(value)
            m[field].mask[0] = True
            yield m
        return
    mask = np.zeros(value.shape, dtype=bool)
    mask.flat[0] = True
    yield np.ma.array(value, mask=mask)
    # The same masked array inside a list.
    if value.ndim >= 1:
        yield [
            np.ma.array(row, mask=np.atleast_1d(mrow))
            for row, mrow in zip(value, mask, strict=True)
        ]


def test_every_public_entry_point_has_a_valid_call(data, fitted):
    listed = set(valid_calls(data, fitted)) | NO_ARRAY_INPUT | RESULT_TYPES
    missing = public_entry_points() - listed
    assert not missing, f"add a valid call for {sorted(missing)}"


def test_valid_calls_succeed(data, fitted):
    for name, (fn, kwargs) in valid_calls(data, fitted).items():
        try:
            fn(**kwargs)
        except Exception as exc:  # pragma: no cover - names the failing entry
            pytest.fail(f"{name}: {exc!r}")


def test_every_array_input_rejects_masked_entries(data, fitted):
    failures = []
    for name, (fn, kwargs) in valid_calls(data, fitted).items():
        for key, value in kwargs.items():
            for masked in masked_copies(value):
                try:
                    fn(**{**kwargs, key: masked})
                except ValueError as exc:
                    if "masked" in str(exc):
                        continue
                    failures.append(f"{name}({key}): {exc!r}")
                except Exception as exc:
                    failures.append(f"{name}({key}): {exc!r}")
                else:
                    failures.append(f"{name}({key}): accepted")
    assert not failures, "\n".join(failures)


def dated_copies(value):
    """Versions of a numeric array argument that hold durations, one missing."""
    if isinstance(value, dict):
        for key, inner in value.items():
            for dated in dated_copies(inner):
                yield {**value, key: dated}
        return
    if not isinstance(value, np.ndarray):
        return
    if value.dtype.names:
        dtype = [
            (f, "timedelta64[D]" if f == "time" else value[f].dtype) for f in value.dtype.names
        ]
        dated = np.empty(value.shape, dtype=dtype)
        for field in value.dtype.names:
            dated[field] = value[field].astype(dated[field].dtype)
        dated["time"][0] = "NaT"
        yield dated
        return
    dated = value.astype("timedelta64[D]")
    yield dated  # none missing: the numbers would depend on the storage unit
    dated = dated.copy()
    dated.flat[0] = "NaT"
    yield dated
    mixed = value.astype(object)  # one missing duration among numbers
    mixed.flat[0] = np.timedelta64("NaT")
    yield mixed
    yield mixed.tolist()
    first, *rest = value  # a list whose first entry, or row, is an array of durations
    yield [np.asarray(first).astype("timedelta64[ns]"), *rest]
    yield value.astype("timedelta64[D]").astype([("days", "timedelta64[D]")])  # one field


def test_every_numeric_input_rejects_dates_and_durations(data, fitted):
    failures = []
    for name, (fn, kwargs) in valid_calls(data, fitted).items():
        for key, value in kwargs.items():
            if key in ("group", "cengroup"):  # labels of any type; see the next test
                continue
            for dated in dated_copies(value):
                try:
                    fn(**{**kwargs, key: dated})
                except ValueError:
                    continue
                except Exception as exc:
                    failures.append(f"{name}({key}): {exc!r}")
                else:
                    failures.append(f"{name}({key}): accepted")
    assert not failures, "\n".join(failures)


def test_every_numeric_input_rejects_complex_numbers(data, fitted):
    def complex_copies(value):
        if isinstance(value, dict):
            return [{**value, k: c} for k, v in value.items() for c in complex_copies(v)]
        if not isinstance(value, np.ndarray) or value.dtype.names:
            return []
        z = value + 1j
        return [z, z.astype(object), [*z]]

    checked = 0
    for fn, kwargs in valid_calls(data, fitted).values():
        for key in kwargs.keys() - {"group", "cengroup"}:
            for bad in complex_copies(kwargs[key]):
                with pytest.raises(ValueError, match="must hold real numbers"):
                    fn(**{**kwargs, key: bad})
                checked += 1
    assert checked


@pytest.mark.parametrize("unit", ["ns", "D"])
def test_every_scalar_code_and_tau_rejects_durations(data, fitted, unit):
    x, t, e = data
    one = np.timedelta64(1, unit)
    calls = [
        (fn, kwargs, arg)
        for fn, kwargs in valid_calls(data, fitted).values()
        for arg in ("cause", "tau")
        if not inspect.isclass(fn) and arg in inspect.signature(fn).parameters
    ]
    assert {arg for *_, arg in calls} == {"cause", "tau"}
    kw = dict(mode="reference", n_estimators=1, n_jobs=1)
    calls.append(
        (lambda cause: cr.CompetingRiskForest(cause=cause, **kw).fit(x, t, e), {}, "cause")
    )
    calls.append((lambda cause: cr.CumulativeIncidence([cause]).fit(t, e), {}, "cause"))
    calls.append((fitted["forest"].predict_oob_risk, {}, "cause"))
    calls.append((fitted["forest"].oob_score, {}, "cause"))
    for model in (cr.CauseSpecificCox, cr.FineGrayRegression, cr.PenalizedFineGrayRegression):
        for arg in ("cause", "cencode"):
            calls.append((lambda model=model, **kw: model(**kw).fit(x, t, e), {}, arg))
    for fn, kwargs, arg in calls:
        with pytest.raises(ValueError, match=f"{arg} must hold real numbers"):
            fn(**{**kwargs, arg: one})


def test_numbers_stored_as_text_are_accepted(data):
    _, t, e = data
    expected = cr.CumulativeIncidence().fit(t, e).curves_[(None, 1)].cif
    text = t.astype(str)
    copies = [text, text.astype("S"), text.astype(object), text.tolist()]
    if hasattr(getattr(np, "dtypes", None), "StringDType"):  # NumPy 2
        copies.append(text.astype(np.dtypes.StringDType()))
    for copy in copies:
        got = cr.CumulativeIncidence().fit(copy, e).curves_[(None, 1)].cif
        np.testing.assert_array_equal(got, expected)


def test_dates_are_valid_group_labels(data, fitted):
    checked = 0
    for fn, kwargs in valid_calls(data, fitted).values():
        for key in {"group", "cengroup"} & kwargs.keys():
            fn(**{**kwargs, key: kwargs[key].astype("datetime64[D]")})
            checked += 1
    assert checked == 5


def test_pandas_dates_and_durations_are_rejected(data):
    import pandas as pd

    x, t, e = data
    days = pd.to_timedelta(t, unit="D")
    frame = pd.DataFrame({"a": x[:, 0], "b": days})
    kw = dict(mode="reference", n_estimators=1, n_jobs=1)
    with pytest.raises(ValueError, match="X must hold real numbers"):
        cr.CompetingRiskForest(**kw).fit(frame, t, e)
    with pytest.raises(ValueError, match="time must hold real numbers"):
        cr.CompetingRiskForest(**kw).fit(x, pd.Series(days), e)
    with pytest.raises(ValueError, match="time must hold real numbers"):
        cr.CompetingRiskForest(**kw).fit(x, pd.period_range("2020-01", periods=len(t), freq="M"), e)


@pytest.mark.parametrize("kind", ["float", "object", "list", "0-d", "None", "pd.NA", "NaT"])
def test_every_group_argument_rejects_missing_labels(data, fitted, kind):
    import pandas as pd

    checked = []
    for name, (fn, kwargs) in valid_calls(data, fitted).items():
        for key in {"group", "cengroup"} & kwargs.keys():
            labels = kwargs[key]
            words = np.where(labels == 1, "b", "a").astype(object)
            fn(**{**kwargs, key: words})  # the same labels, none missing
            if kind == "float":
                bad = labels.astype(float)
                bad[0] = np.nan
            elif kind == "NaT":
                bad = labels.astype("datetime64[D]")
                bad[0] = "NaT"
            else:
                bad = words
                bad[0] = {"None": None, "pd.NA": pd.NA}.get(kind, np.nan)
                if kind in ("list", "0-d"):
                    bad = bad.tolist()
                if kind == "0-d":
                    bad[0] = np.array(np.nan)
            with pytest.raises(ValueError, match=f"{key} contains missing labels"):
                fn(**{**kwargs, key: bad})
            checked.append(name)
    assert len(checked) == 5


def test_evaluation_cause_is_a_whole_number(data, fitted):
    checked = 0
    for fn, kwargs in valid_calls(data, fitted).values():
        if not inspect.isfunction(fn) or "cause" not in inspect.signature(fn).parameters:
            continue
        for bad in (float("nan"), 1.5, float("inf"), 0, -1):
            with pytest.raises(ValueError, match="cause must be a"):
                fn(**{**kwargs, "cause": bad})
        checked += 1
    assert checked == 7
    for bad in (float("nan"), 1.5, 0):
        with pytest.raises(ValueError, match="cause must be a"):
            cr.CumulativeIncidence(cause_codes=[bad]).fit(data[1], data[2])


def test_float_cause_does_not_match_the_next_code():
    k = 2**53
    pred = {"m": np.array([[1.0], [0.0], [0.0], [0.0]])}
    args = (pred, [1, 2, 3, 4], [k, k + 1, 1, 1], [2.0])
    for cause in (k, float(k)):
        res = cr.score_cr(*args, cause=cause, n_jobs=1)
        assert res.brier["Brier"].tolist() == [0.0]
    a = cr.concordance_index_cr([k, k + 1, 1, 1], [1, 2, 3, 4], [4, 1, 2, 3], cause=float(k))
    assert a == cr.concordance_index_cr([k, k + 1, 1, 1], [1, 2, 3, 4], [4, 1, 2, 3], cause=k)
    gray = ([1, 2, 3, 4], [k, k + 1, k, 0], [0, 0, 1, 1])
    assert cr.gray_test(*gray, cause=float(k)).stat == cr.gray_test(*gray, cause=k).stat


def test_every_tau_rejects_nan_and_negative_times(data, fitted):
    with_tau = [
        name
        for name in cr.__all__
        if inspect.isfunction(getattr(cr, name))
        and "tau" in inspect.signature(getattr(cr, name)).parameters
    ]
    assert with_tau
    calls = valid_calls(data, fitted)
    for name in with_tau:
        fn, kwargs = calls[name]
        for bad in (float("nan"), -1.0, "1", True):
            with pytest.raises(ValueError, match="tau"):
                fn(**kwargs, tau=bad)


@pytest.mark.parametrize("weights", [[-1.0, 2.0], [0.0, 0.0], [1.0, -0.0 - 1e-300]])
def test_cause_weights_must_be_non_negative_and_not_all_zero(data, weights):
    x, t, e = data
    forest = cr.CompetingRiskForest(
        mode="reference", n_estimators=1, n_jobs=1, splitrule="logrank", cause_weights=weights
    )
    with pytest.raises(ValueError, match="cause_weights"):
        forest.fit(x, t, e)


def _same(a, b):
    """Equal results, whatever container the entry point returns."""
    import pandas as pd

    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif hasattr(a, "__dataclass_fields__"):
        for field in a.__dataclass_fields__:
            _same(getattr(a, field), getattr(b, field))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _same(a[key], b[key])
    elif isinstance(a, (np.ndarray, float, int, np.generic, tuple, list)):
        np.testing.assert_array_equal(a, b)


# Each NumPy integer type, alone and mixed with Python ints in one list.
CAUSE_CODES = [np.int8(1), np.uint8(1), np.int64(1), np.uint64(1)]
CAUSE_LISTS = [[1, np.uint64(2)], [np.int8(1), np.uint64(2)], [np.uint32(2), 1]]


def test_every_cause_argument_takes_any_integer_type(data, fitted):
    calls = valid_calls(data, fitted)
    forest = fitted["forest"]
    # The out-of-bag importance reads the codes on another path than held-out data.
    calls["CompetingRiskForest.compute_importance (OOB)"] = (
        forest.compute_importance,
        {"n_jobs": 1, "random_state": 0},
    )
    checked, failures = [], []
    for name, (fn, kwargs) in calls.items():
        params = inspect.signature(fn).parameters
        if "random_state" in params:  # the same permutations for both calls
            kwargs = {"random_state": 0, **kwargs}
        for arg, variants, plain in (
            ("cause", CAUSE_CODES, 1),
            ("causes", CAUSE_LISTS, None),
        ):
            if arg not in params:
                continue
            checked.append(name)
            for value in variants:
                plain_value = plain if plain is not None else sorted(int(v) for v in value)
                try:
                    _same(fn(**{**kwargs, arg: value}), fn(**{**kwargs, arg: plain_value}))
                except Exception as exc:
                    failures.append(f"{name}({arg}={value!r}): {exc!r}")
    assert "CompetingRiskForest.compute_importance (OOB)" in checked
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("code", CAUSE_CODES)
def test_forest_cause_takes_any_integer_type(data, code):
    x, t, e = data
    kw = dict(mode="default", n_estimators=2, random_state=0, n_jobs=1, splitrule="logrank")
    a = cr.CompetingRiskForest(cause=code, **kw).fit(x, t, e)
    b = cr.CompetingRiskForest(cause=1, **kw).fit(x, t, e)
    np.testing.assert_array_equal(a.predict_risk(x), b.predict_risk(x))
    with pytest.raises(TypeError, match="cause"):
        cr.CompetingRiskForest(cause=1.0, **kw).fit(x, t, e)
