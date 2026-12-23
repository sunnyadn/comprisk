"""sklearn drop-in compatibility helpers.

scikit-learn's ``fit(X, y)`` and ``score(X, y)`` signatures expect a
single ``y`` array, but competing-risks survival data has two outcomes
per subject (``time`` and ``event``). The ecosystem convention,
established by scikit-survival, is to pack both into a structured numpy
array.

This module exposes :class:`Surv` mirroring scikit-survival's API so
existing sksurv users can pipe their ``y`` straight into comprisk, plus
:func:`resolve_time_event`, which every estimator's ``fit`` (and the forest's
``score``) uses to accept ``(X, time, event)``, ``time=`` / ``event=``
keywords, or the scikit-learn form ``fit(X, y)``.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.utils.validation import check_is_fitted

from comprisk._validation import (
    as_array,
    check_int64_range,
    check_time_event,
    integer_list_codes,
    recode_censoring,
    validate_predict_X,
)
from comprisk.metrics import _check_one_estimate_per_subject, concordance_index_cr


class Surv:
    """Build the structured survival ``y`` array sklearn workflows want.

    Mirrors :class:`sksurv.util.Surv`. The returned array has named
    fields ``event`` and ``time`` and shape ``(n,)`` — sliceable by
    sklearn cross-validation utilities, picklable, copy-equivalent to
    a pair of 1-D arrays.

    Examples
    --------
    >>> import numpy as np
    >>> from comprisk import Surv
    >>> y = Surv.from_arrays(event=[0, 1, 2, 0], time=[1.0, 2.0, 3.0, 0.5])
    >>> y.dtype.names
    ('event', 'time')
    """

    @staticmethod
    def from_arrays(
        event,
        time,
        *,
        name_event: str = "event",
        name_time: str = "time",
    ) -> np.ndarray:
        """Pack ``event`` and ``time`` 1-D arrays into a structured array.

        Parameters
        ----------
        event : array-like, shape (n,)
            Event indicator. ``0`` for censored, ``1..K`` for cause-of-event
            in competing-risks data.
        time : array-like, shape (n,)
            Observed time-to-event or censoring.
        name_event, name_time : str
            Field names in the structured array. Defaults match sksurv.
            Custom names keep ``event`` and ``time`` as NumPy field titles.
            Neither name can be used for the opposite field.

        Returns
        -------
        y : structured ndarray, shape (n,)
            Fields ``(name_event, name_time)``, dtypes ``int64`` and
            ``float64``.
        """
        event_arr = integer_list_codes(event)
        if event_arr is None:
            event_arr = as_array(event, "event")
        time_arr = as_array(time, "time", np.float64)
        if event_arr.ndim != 1 or time_arr.ndim != 1:
            raise ValueError("event and time must be 1-D arrays")
        if len(event_arr) != len(time_arr):
            raise ValueError(
                f"event and time must be the same length; got {len(event_arr)} and {len(time_arr)}"
            )
        if not (
            np.issubdtype(event_arr.dtype, np.integer) or np.issubdtype(event_arr.dtype, np.bool_)
        ):
            raise TypeError(f"event must be integer-typed (or bool); got dtype {event_arr.dtype}")
        check_int64_range(event_arr)
        if not all(isinstance(name, str) and name for name in (name_event, name_time)):
            raise ValueError("Field names must be non-empty strings")
        if name_event == name_time:
            raise ValueError("Event and time need distinct field names")
        if name_event == "time" or name_time == "event":
            raise ValueError("The field names 'event' and 'time' are reserved for their own roles")
        # NumPy field titles are aliases. Keep the requested names and
        # make the semantic roles available even after slicing the array.
        event_key = name_event if name_event == "event" else ("event", name_event)
        time_key = name_time if name_time == "time" else ("time", name_time)
        out = np.zeros(
            len(time_arr),
            dtype=[(event_key, np.int64), (time_key, np.float64)],
        )
        out[name_event] = event_arr  # numpy auto-casts bool/int to int64
        out[name_time] = time_arr
        return out


def is_structured_survival_y(y) -> bool:
    """True if ``y`` is a structured array carrying ``time`` and ``event`` fields."""
    if not hasattr(y, "dtype") or y.dtype.names is None:
        return False
    fields = y.dtype.fields
    return "time" in fields and "event" in fields


def unpack_structured_y(y) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(time, event)`` from a structured survival ``y`` array.

    Field order in the structured dtype is irrelevant; we look up by name.
    """
    if not is_structured_survival_y(y):
        raise TypeError(
            "y must be a structured array with 'time' and 'event' fields. "
            "Build it via comprisk.Surv.from_arrays(event=..., time=...) or "
            "use the legacy three-argument form fit(X, time, event)."
        )
    return as_array(y["time"], "time"), as_array(y["event"], "event")


def resolve_time_event(time, event, y=None, cencode: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return validated ``(time, event)`` from any supported ``fit`` / ``score`` call.

    Every estimator's ``fit`` has the slots ``(X, time=None, event=None, *, y=None)``.
    The second positional argument is the time array or, in the scikit-learn
    form ``fit(X, y)``, a structured array with ``time`` and ``event`` fields.
    ``y=`` is the same structured array passed by keyword. Both are checked by
    :func:`comprisk._validation.check_time_event`; ``cencode`` is the
    estimator's censoring code, the one event code allowed to be negative.
    """
    if y is not None:
        if time is not None or event is not None:
            raise ValueError("pass either a structured y or time and event, not both")
        time = y
    if is_structured_survival_y(time):
        if event is not None:
            raise ValueError("pass either a structured y or time and event, not both")
        time, event = unpack_structured_y(time)
        return check_time_event(time, event, cencode)
    if time is None or event is None:
        raise TypeError(
            "expected (X, time, event), time= and event= keywords, or a structured array y "
            "from comprisk.Surv.from_arrays(event=..., time=...)"
        )
    return check_time_event(time, event, cencode)


class ConcordanceScoreMixin:
    """``score`` for the regression estimators, so scikit-learn's default scorer works.

    Returns the Wolbers cause-specific C-index for the estimator's ``cause``,
    the same index ``CompetingRiskForest.score`` uses, of the rows ranked by
    their exact linear predictors (``predict(X)`` without rounding).
    """

    def score(self, X, time=None, event=None, *, y=None) -> float:
        """Cause-specific concordance index (Wolbers et al., 2014), ranking rows by their exact linear predictors."""
        # getattr: CauseSpecificCox pickled before it took ``cencode`` has none.
        cencode = getattr(self, "cencode", 0)
        time, event = resolve_time_event(time, event, y, cencode)
        event, cause = recode_censoring(event, self.cause, cencode)
        if _no_estimate(getattr(self, "coef_", 0.0)):  # ranks no rows
            _check_one_estimate_per_subject((validate_predict_X(self, X).shape[0],), time.size)
            return float("nan")
        return float(concordance_index_cr(event, time, self._concordance_risk(X), cause=cause))

    def _concordance_risk(self, X) -> np.ndarray:
        """``X @ coef_`` in exact order (see :func:`_exact_linear_ranks`)."""
        check_is_fitted(self, "coef_")
        X = validate_predict_X(self, X)
        coef = np.asarray(self.coef_, dtype=np.float64)
        risk = _exact_linear_ranks(X, coef)
        n_missing = int(np.isnan(risk).sum())
        if n_missing:
            warnings.warn(
                f"{n_missing} of {risk.size} rows have no defined risk (a missing covariate, "
                "or infinite values whose effects cancel) and are left out of the C-index.",
                UserWarning,
                stacklevel=3,
            )
        return risk


def _no_estimate(coef) -> bool:
    """A fit whose coefficients are not all finite in the unit of X has no estimate."""
    return not np.all(np.isfinite(coef))


def _linear_risk_score(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """``X @ coef``, the regression estimators' ``predict``; NaN for a fit with no estimate."""
    return np.full(X.shape[0], np.nan) if _no_estimate(coef) else X @ coef


def _exact_linear_ranks(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Ranks of the exact linear predictors ``X @ coef`` for rows of finite
    values, and ``X @ coef`` itself for the other rows.

    The C-index uses only the order of the risks and their ties. Every finite
    float64 is an integer times a power of two, so after putting each entry of
    ``X`` and each coefficient over a power-of-two denominator shared by all
    rows, the exact dot products are integers in the same order. Equal risks
    stay tied and different ones never round into a tie, whatever the size of
    the values. Rows with an infinite value in a column with a nonzero
    coefficient keep their floating-point risk (``+inf`` above, ``-inf`` below
    every finite row). Rows with a missing value, or an infinite value in a
    zero-coefficient column, are NaN as in ``predict``, so the C-index leaves
    them out.
    """
    if not np.all(np.isfinite(coef)):
        with np.errstate(over="ignore", invalid="ignore"):
            return X @ coef
    keep = coef != 0.0
    Xk, weights = X[:, keep], coef[keep]
    with np.errstate(over="ignore", invalid="ignore"):
        out = Xk @ weights if weights.size else np.zeros(X.shape[0])
    # As in ``predict`` (0 * inf and 0 * NaN are NaN), a row with a missing or
    # infinite value in a zero-coefficient column has no risk.
    out[~np.all(np.isfinite(X[:, ~keep]), axis=1)] = np.nan
    finite = np.all(np.isfinite(X), axis=1)
    if not finite.any():
        return out
    values = Xk[finite]
    if not weights.size or not np.any(values):
        out[finite] = 0.0
        return out
    ratios = [float(b).as_integer_ratio() for b in weights]
    denominator = max(d for _, d in ratios)
    integer_weights = [n * (denominator // d) for n, d in ratios]
    frac, exp = np.frexp(values)
    mantissa = np.ldexp(frac, 53).astype(np.int64)  # exact: 53-bit significands
    least = int(exp[mantissa != 0].min())
    shift = np.where(mantissa != 0, exp - least, 0)
    scores = np.zeros(values.shape[0], dtype=object)
    for j, w in enumerate(integer_weights):
        scores += (mantissa[:, j].astype(object) << shift[:, j].astype(object)) * w
    _, ranks = np.unique(scores, return_inverse=True)
    out[finite] = ranks.reshape(-1)
    return out
