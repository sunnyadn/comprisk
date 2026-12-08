"""Shared input validation for comprisk estimators."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning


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


def validate_predict_X(estimator, X):
    """Check ``X`` against what ``estimator`` was fitted on and return it as float64.

    The predict-side counterpart of :func:`record_feature_names`: recording
    ``feature_names_in_`` is only useful if something reads it back, so the name
    check and the shape checks live together and every X-consuming method calls
    this one function.
    """
    warn_if_feature_names_differ(estimator, X)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got ndim={X.ndim}")
    if X.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"X has wrong n_features: expected {estimator.n_features_in_}, got {X.shape[1]}"
        )
    return X


def check_time(time) -> np.ndarray:
    """Return ``time`` as a 1-D float64 array of finite, non-negative values."""
    time = np.asarray(time, dtype=np.float64)
    if time.ndim != 1:
        raise ValueError(f"time must be 1-D; got ndim={time.ndim}")
    if not np.all(np.isfinite(time)):
        raise ValueError("time contains non-finite values (NaN or inf)")
    if np.any(time < 0):
        raise ValueError("time values must be non-negative")
    return time


def check_event_codes(event) -> np.ndarray:
    """Return ``event`` as int64, rejecting non-integer codes.

    Float arrays are accepted only when every value is a whole number, so a
    time array passed where the events go (``fit(X, event, time)``) fails
    here instead of being truncated to integer codes.
    """
    event_raw = np.asarray(event)
    if event_raw.ndim != 1:
        raise ValueError(f"event must be 1-D; got ndim={event_raw.ndim}")
    if np.issubdtype(event_raw.dtype, np.floating):
        if not np.all(event_raw == np.floor(event_raw)):
            raise ValueError(
                "event values must be integer-valued; "
                "were time and event swapped? The order is fit(X, time, event)"
            )
    elif not np.issubdtype(event_raw.dtype, np.integer):
        raise ValueError(f"event must be integer-typed; got dtype={event_raw.dtype}")
    return event_raw.astype(np.int64)


def recode_censoring(event: np.ndarray, cause: int, cencode: int) -> tuple[np.ndarray, int]:
    """Event codes and the cause of interest in the internal coding, where
    censoring is 0.

    ``cencode`` and 0 swap places, so a raw 0 reads as a competing cause, and
    a cause of interest coded 0 becomes ``cencode``. Every estimator that
    accepts ``cencode`` recodes the events and the cause together through this
    function.
    """
    if cause == cencode:
        raise ValueError(f"cause ({cause}) and cencode ({cencode}) must differ")
    event = np.asarray(event)
    if cencode == 0:
        return event, cause
    swapped = np.where(event == cencode, 0, np.where(event == 0, cencode, event))
    return swapped, cencode if cause == 0 else cause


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
    X = np.asarray(X, dtype=np.float64)
    time = check_time(time)
    event = check_event_codes(event)

    if X.ndim != 2:
        raise ValueError(f"X must be 2-D; got ndim={X.ndim}")
    n = X.shape[0]
    if n == 0:
        raise ValueError("X must have at least one row")
    if time.shape[0] != n or event.shape[0] != n:
        raise ValueError(
            f"length mismatch: X has {n} rows, time has {time.shape[0]}, event has {event.shape[0]}"
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values (NaN or inf)")
    if np.any(event < 0):
        raise ValueError("event codes must be non-negative integers (0=censored)")

    causes_present = {int(c) for c in event[event > 0]}
    if not causes_present:
        raise ValueError("event must contain at least one event (> 0)")
    n_causes = max(causes_present)
    expected = set(range(1, n_causes + 1))
    if causes_present != expected:
        raise ValueError(
            "event codes must be contiguous from 1 to n_causes; "
            f"got causes {sorted(causes_present)}, expected {sorted(expected)}"
        )

    return X, time, event, n_causes


def warn_if_not_converged(estimator) -> None:
    """Warn when a fitted estimator's ``converged_`` is False."""
    if not estimator.converged_:
        warnings.warn(
            f"{type(estimator).__name__} did not converge in {estimator.max_iter} "
            "iterations; increase max_iter. converged_ is False.",
            ConvergenceWarning,
            stacklevel=3,
        )
