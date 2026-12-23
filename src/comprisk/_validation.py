"""Shared input validation for comprisk estimators."""

from __future__ import annotations

import math
import numbers
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd


def extract_feature_names(X):
    """Column names of a DataFrame-like ``X``, or None.

    Implements the SLEP007 rule without depending on sklearn's
    ``validate_data`` (public only from 1.6, while we declare
    ``scikit-learn>=1.3``) or its private ``_get_feature_names``.

    Names are returned only when *every* column label is a string, matching
    sklearn: a mix of strings and integers is ambiguous, so no names are
    recorded.
    """
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    names = list(columns)
    if not names or not all(isinstance(name, str) for name in names):
        return None
    return np.asarray(names, dtype=object)


def record_feature_names(estimator, X):
    """Set ``estimator.feature_names_in_`` from ``X``; call this in ``fit``.

    An unnamed ``X`` clears any attribute left by a previous fit — sklearn's
    contract is that the attribute is *absent*, not None, when there are no
    names, and ``fit`` must not leave stale state behind.
    """
    names = extract_feature_names(X)
    if names is None:
        estimator.__dict__.pop("feature_names_in_", None)
    else:
        estimator.feature_names_in_ = names


def warn_if_feature_names_differ(estimator, X):
    """Warn when predict-time column names disagree with those seen in ``fit``.

    Warns rather than raises, mirroring sklearn, so a Pipeline whose earlier
    step drops names stays usable.
    """
    fitted = getattr(estimator, "feature_names_in_", None)
    if fitted is None:
        return
    names = extract_feature_names(X)
    if names is None or np.array_equal(fitted, names):
        return
    warnings.warn(
        "X has feature names that differ from those seen during fit. "
        f"Fitted on {list(fitted)}; got {list(names)}.",
        UserWarning,
        stacklevel=2,
    )


def as_array(value, name: str, dtype=None) -> np.ndarray:
    """Convert a user input to an ndarray, refusing NumPy masked entries and
    values that are not real numbers.

    NumPy treats masked entries as missing, but converting to a plain array
    exposes the hidden values. Every public input goes through this function,
    or through :func:`check_groups` for group labels, so that no entry point
    converts first and checks later.
    """
    _reject_masked(value, name)
    _require_real(value, name)
    return np.asarray(value, dtype=dtype)


def _is_real(v) -> bool:
    """One entry: a real number, text that NumPy parses as one, or missing."""
    if isinstance(v, np.timedelta64):  # NumPy registers it as an integer
        return False
    return v is None or v is pd.NA or isinstance(v, (numbers.Real, np.bool_, Decimal, str, bytes))


def _require_real(value, name: str) -> None:
    """Refuse everything that is not a real number. NumPy would drop the
    imaginary part of a complex number, and convert a date or a duration to a
    count of its storage unit, and a missing one (``NaT``) to about -9.2e18."""
    if isinstance(value, (list, tuple)):
        # Converting the whole list can hide the type of an array inside it.
        for item in value:
            if isinstance(item, (list, tuple, np.ndarray)):
                _require_real(item, name)
    raw = np.asarray(value)
    if raw.dtype.names:  # a structured outcome: event and time fields
        for field in raw.dtype.names:
            _require_real(raw[field], name)
        return
    if raw.dtype.kind == "O":
        real = all(_is_real(v) for v in raw.ravel())
    else:
        real = raw.dtype.kind in "biufUST"  # U, S and T are text
    if not real:
        raise ValueError(f"{name} must hold real numbers")


def check_groups(value, name: str) -> np.ndarray:
    """Group labels of any type, none of them missing. ``np.unique`` would make
    a missing label a group of its own."""
    _reject_masked(value, name)
    if isinstance(value, (list, tuple)):
        value = [v[()] if isinstance(v, np.ndarray) and v.ndim == 0 else v for v in value]
    # Look at the labels as given: NumPy turns the NaN of a list of strings into "nan".
    if pd.isna(np.asarray(value, dtype=object)).any():
        raise ValueError(f"{name} contains missing labels")
    return np.asarray(value)


def _reject_masked(value, name: str) -> None:
    """Refuse masked entries, also inside lists."""
    if isinstance(value, (float, int, str, np.generic)):  # the entries of a list
        return
    if isinstance(value, np.ndarray) and not np.ma.isMaskedArray(value):
        return
    if isinstance(value, (list, tuple)):
        # NumPy turns a masked float element of a list into NaN with only a warning.
        for item in value:
            _reject_masked(item, name)
        return
    if value is np.ma.masked:
        raise ValueError(f"{name} contains masked (missing) entries")
    try:
        mask = np.ma.getmask(np.ma.asarray(value))
    except (TypeError, ValueError):  # not array-like; the caller's conversion reports it
        return
    if mask is np.ma.nomask:
        return
    # A structured array has one mask per field.
    fields = mask.dtype.names or ()
    masked = any(mask[f].any() for f in fields) if fields else mask.any()
    if masked:
        raise ValueError(f"{name} contains masked (missing) entries")


def validate_predict_X(estimator, X):
    """Check ``X`` against what ``estimator`` was fitted on and return it as float64.

    The predict-side counterpart of :func:`record_feature_names`: recording
    ``feature_names_in_`` is only useful if something reads it back, so the name
    check and the shape checks live together and every X-consuming method calls
    this one function.
    """
    warn_if_feature_names_differ(estimator, X)
    X = as_array(X, "X", np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got ndim={X.ndim}")
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"X has wrong n_features: expected {estimator.n_features_in_}, got {X.shape[1]}"
        )
    return X


def validate_forest_X(estimator, X):
    """Trees have no fitted branch for missing or infinite features."""
    values = validate_predict_X(estimator, X)
    check_finite_X(values)
    return values


def check_design(X) -> np.ndarray:
    """A regression's covariates as a 2-D float64 array of finite values."""
    X = as_array(X, "X", np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got shape {X.shape}")
    check_finite_X(X)
    return X


def check_prediction_times(times) -> np.ndarray:
    query = as_array(times, "Prediction times", np.float64)
    if np.isnan(query).any():
        raise ValueError("Prediction times must not contain NaN")
    return query


def prediction_indices(grid, times):
    """Last jump at or before each query, or -1 before the first jump."""
    return np.searchsorted(grid, check_prediction_times(times), side="right") - 1


def time_projection(grid, times):
    """A function that takes ``(..., len(grid))`` step values to ``times``
    (right-continuous, 0 before the first grid time)."""
    idx = prediction_indices(grid, times)
    take = np.clip(idx, 0, None)
    before = idx < 0
    before_any = bool(before.any())

    def project(arr):
        out = arr[..., take]
        if before_any:
            out[..., before] = 0.0
        return out

    return project


def _scalar_code(value, name):
    """Convert a scalar code without introducing a common floating dtype."""
    _require_real(value, name)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or value != np.floor(value):
            raise ValueError(f"{name} must be a finite integer")
    elif not isinstance(value, (numbers.Integral, np.bool_)):
        raise ValueError(f"{name} must be a finite integer")
    code = int(value)
    if not -(2**63) <= code < 2**63:
        raise ValueError(f"{name} must fit in a 64-bit signed integer")
    return code


def check_time(time) -> np.ndarray:
    """Return ``time`` as a 1-D float64 array of finite, non-negative values."""
    time = as_array(time, "time", np.float64)
    if time.ndim != 1:
        raise ValueError(f"time must be 1-D; got ndim={time.ndim}")
    if not np.all(np.isfinite(time)):
        raise ValueError("time contains non-finite values (NaN or inf)")
    if np.any(time < 0):
        raise ValueError("time values must be non-negative")
    return time


def check_event_codes(event, cencode: int = 0) -> np.ndarray:
    """Return ``event`` as int64, rejecting non-integer and negative codes.

    Float arrays are accepted only when every value is a whole number (``1.0``
    is cause 1, ``1.5`` is an error), so a time array passed where the events
    go (``fit(X, event, time)``) fails here instead of being truncated to
    integer codes. Boolean arrays read as 0/1. Codes must be non-negative,
    except the censoring code ``cencode`` when an estimator lets the user
    choose a negative one. An object array of numbers (from ``df.to_numpy()``
    on a frame of mixed types) is checked element by element, the same way.
    """
    cencode = _scalar_code(cencode, "cencode")
    event_raw = as_array(event, "event")
    if event_raw.ndim != 1:
        raise ValueError(f"event must be 1-D; got ndim={event_raw.ndim}")
    if event_raw.dtype.kind == "f" and isinstance(event, (list, tuple)):
        # A list of integers and floats takes a common float dtype, which can
        # round 2**53 + 1 to 2**53 and merge two causes: check each value as
        # given, as for an object array.
        held = np.empty(event_raw.shape[0], dtype=object)
        held[:] = list(event)
        event_raw = held
    if event_raw.dtype.kind == "O" and all(
        isinstance(v, (numbers.Integral, np.bool_, float, np.floating)) for v in event_raw
    ):
        # numbers held as objects (``df.to_numpy()`` on a frame of mixed
        # types): each checked and converted on its own, so an integer code is
        # kept exactly (a common dtype could round 2**53 + 1 to a float)
        event_raw = _object_codes(event_raw)
    if np.issubdtype(event_raw.dtype, np.floating):
        if not np.all(np.isfinite(event_raw)):
            raise ValueError("event codes must be finite; got NaN or inf")
        if not np.all(event_raw == np.floor(event_raw)):
            raise ValueError(
                "event values must be integer-valued; "
                "were time and event passed in each other's place?"
            )
    elif event_raw.dtype.kind not in "biu":  # bool, signed or unsigned integer
        raise ValueError(f"event must be integer-typed; got dtype={event_raw.dtype}")
    check_int64_range(event_raw)
    event_int = event_raw.astype(np.int64)
    if np.any((event_int < 0) & (event_int != cencode)):
        raise ValueError(
            "event codes must be non-negative integers "
            f"({cencode} = censored, positive integers = causes)"
        )
    return event_int


def _object_codes(event_raw: np.ndarray) -> np.ndarray:
    """int64 codes from an object array of Python or NumPy integers, bools and
    floats, each checked as :func:`check_event_codes` checks an array:
    integers exactly, floats only when finite and whole. Other numbers
    (``Fraction``, ``Decimal``) are rejected by the caller, since converting
    them to float can round them to a whole number."""
    out = []
    for v in event_raw:
        if isinstance(v, (numbers.Integral, np.bool_)):
            code = int(v)
        else:
            f = float(v)
            if not math.isfinite(f):
                raise ValueError("event codes must be finite; got NaN or inf")
            if f != math.floor(f):
                raise ValueError(
                    "event values must be integer-valued; "
                    "were time and event passed in each other's place?"
                )
            code = int(f)
        if not -(2**63) <= code < 2**63:
            raise ValueError("event codes must fit in a 64-bit signed integer")
        out.append(code)
    return np.array(out, dtype=np.int64)


def integer_list_codes(event):
    """int64 codes of a list or tuple of integers and bools, each read on its own;
    ``None`` for anything else. NumPy would give a list of different integer
    types (``[np.uint64(1), 2]``) a float dtype and round large codes."""
    if not isinstance(event, (list, tuple)) or not event:
        return None
    if not all(isinstance(v, (numbers.Integral, np.bool_)) for v in event):
        return None
    return _object_codes(as_array(event, "event", object))


def check_int64_range(event_raw: np.ndarray) -> None:
    """Raise unless every code of an integer, bool or (finite) float array fits int64.

    Checked before casting, which would otherwise wrap or saturate silently
    (a uint64 code above 2**63 - 1 becomes negative, a float 1e300 an
    arbitrary integer).
    """
    kind = event_raw.dtype.kind
    if kind == "u" and event_raw.size and event_raw.max() > np.iinfo(np.int64).max:
        bad = True
    elif kind == "f":
        bad = bool(np.any((event_raw < -(2.0**63)) | (event_raw >= 2.0**63)))
    else:
        bad = False
    if bad:
        raise ValueError("event codes must fit in a 64-bit signed integer")


def check_time_event(time, event, cencode: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Validate a ``(time, event)`` pair; every public entry point that takes one calls this.

    ``time`` must be 1-D, finite and non-negative (:func:`check_time`),
    ``event`` 1-D with integer-valued, non-negative codes
    (:func:`check_event_codes`; ``cencode`` may be negative), and both the
    same length. Returns ``time`` as float64 and ``event`` as int64.
    """
    time = check_time(time)
    event = check_event_codes(event, cencode)
    if time.shape[0] != event.shape[0]:
        raise ValueError(
            f"time and event must have the same length; got {time.shape[0]} and {event.shape[0]}"
        )
    return time, event


def recode_censoring(event: np.ndarray, cause: int, cencode: int) -> tuple[np.ndarray, int]:
    """Event codes and the cause of interest in the internal coding, where
    censoring is 0.

    ``cencode`` and 0 swap places, so a raw 0 reads as a competing cause, and
    a cause of interest coded 0 becomes ``cencode`` (a negative ``cencode`` is
    replaced there by a positive code no other event uses). Every estimator that
    accepts ``cencode`` recodes the events and the cause together through this
    function.
    """
    cause = _scalar_code(cause, "cause")
    cencode = _scalar_code(cencode, "cencode")
    if cause == cencode:
        raise ValueError(f"cause ({cause}) and cencode ({cencode}) must differ")
    event = np.asarray(event, dtype=np.int64)
    if cencode == 0:
        return event, cause
    # A negative cencode would make the recoded 0 negative, which the internal
    # coding does not allow. Use the smallest positive code not otherwise in
    # use (one of 1..k+2 for k distinct labels), which cannot overflow.
    if cencode > 0:
        zero_to = cencode
    else:
        used = np.union1d(event, [cause, cencode])
        zero_to = int(np.setdiff1d(np.arange(1, used.size + 2), used)[0])
    # Keep int64 labels distinct even if the caller supplied an unsigned
    # scalar or a whole-number float. Always mask against the original codes.
    swapped = event.copy()
    swapped[event == cencode] = 0
    swapped[event == 0] = zero_to
    return swapped, zero_to if cause == 0 else cause


def check_cause(cause) -> int:
    """``cause`` as a Python int; it must be a positive event code, since 0 is
    censoring. For the functions without ``cencode``. A float cause would
    compare with the codes as floats and match 2**53 + 1 for 2**53."""
    code = _scalar_code(cause, "cause")
    if code < 1:
        raise ValueError(f"cause must be a positive event code (0 = censored); got {cause}")
    return code


def cause_code(value, n_causes: int, name: str = "cause") -> int:
    """``value`` as a Python int in ``[1, n_causes]``. Codes of different NumPy
    integer types would otherwise promote to float when combined in one array."""
    _require_real(value, name)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer event code; got {value!r}")
    code = int(value)
    if not 1 <= code <= n_causes:
        raise ValueError(f"{name}={code} out of range [1, {n_causes}]")
    return code


def check_cause_weights(value, n_causes: int) -> np.ndarray:
    """Per-cause split weights: finite, non-negative, and not all zero."""
    weights = as_array(value, "cause_weights", np.float64)
    if weights.ndim != 1 or len(weights) != n_causes:
        raise ValueError(
            f"cause_weights must be a 1-D vector of length n_causes={n_causes}; "
            f"got shape {weights.shape}"
        )
    if not np.isfinite(weights).all():
        raise ValueError("cause_weights must be finite")
    if (weights < 0).any():
        raise ValueError("cause_weights must be non-negative")
    if not (weights > 0).any():
        raise ValueError("cause_weights must have at least one positive weight")
    return weights


def check_tau(tau) -> float | None:
    """A truncation time: None, or a number that is not NaN and not negative."""
    if tau is None:
        return None
    _require_real(tau, "tau")
    if isinstance(tau, (bool, np.bool_)) or not isinstance(tau, numbers.Real):
        raise ValueError(f"tau must be a number or None; got {tau!r}")
    tau = float(tau)
    if math.isnan(tau) or tau < 0:
        raise ValueError(f"tau must be a non-negative time; got {tau}")
    return tau


def check_finite_X(X: np.ndarray) -> None:
    """Require finite features for all training and all forest predictions."""
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values (NaN or inf)")


def check_inputs(X, time, event):
    """Validate and canonicalize (X, time, event) for a CR forest fit.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Feature matrix. Must be 2-D and numeric with no NaN/inf.
    time : array-like, shape (n_samples,)
        Observed times. Must be 1-D, finite, non-negative.
    event : array-like, shape (n_samples,)
        Event codes. Must be 1-D integer in {0, 1, ..., n_causes}
        where 0 = censored. Causes must form the contiguous set
        {1, ..., n_causes}.

    Returns
    -------
    X : ndarray, float64, shape (n_samples, n_features)
    time : ndarray, float64, shape (n_samples,)
    event : ndarray, int64, shape (n_samples,)
    n_causes : int
    """
    X = as_array(X, "X", np.float64)
    time, event = check_time_event(time, event)

    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got ndim={X.ndim}")
    n = X.shape[0]
    if n == 0:
        raise ValueError("X must have at least one row")
    if time.shape[0] != n or event.shape[0] != n:
        raise ValueError(
            f"length mismatch: X has {n} rows, time has {time.shape[0]}, event has {event.shape[0]}"
        )

    check_finite_X(X)

    causes_present = {int(c) for c in event[event > 0]}
    if not causes_present:
        raise ValueError("event must contain at least one event (> 0)")
    n_causes = max(causes_present)
    # The distinct positive integers fill 1..max exactly when their count
    # equals max. A sparse label must not allocate a set of that size.
    if len(causes_present) != n_causes:
        raise ValueError(
            f"event codes must be contiguous from 1 to n_causes. Got {sorted(causes_present)}"
        )

    return X, time, event, n_causes
