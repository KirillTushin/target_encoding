"""Dense input adapter. Preserve column types across mixed pandas/Polars tables."""

import inspect
from numbers import Integral, Real

import numpy as np
from sklearn.utils.validation import (
    check_array,
    check_consistent_length,
    check_is_fitted,
    column_or_1d,
)

_FINITE = (
    "ensure_all_finite"
    if "ensure_all_finite" in inspect.signature(check_array).parameters
    else "force_all_finite"
)


def validate_bins(alpha, max_bins, binning):
    if not isinstance(alpha, Real) or not np.isfinite(float(alpha)) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative.")
    if not isinstance(max_bins, Integral) or max_bins < 1:
        raise ValueError("max_bins must be a positive integer.")
    if binning not in ("uniform", "quantile"):
        raise ValueError("binning must be 'uniform' or 'quantile'.")


def _preserve_text(values):
    # NumPy otherwise turns a float NaN next to a string into the literal "nan".
    if isinstance(values, (list, tuple)):
        array = np.asarray(values)
        if array.dtype.kind in "US":
            return np.asarray(values, dtype=object)
        return array
    return values


def _missing(values):
    try:
        from pandas import isna
    except ImportError:
        return np.fromiter((v is None or v != v for v in values), bool, len(values))
    return isna(values)


def target(y, n):
    if y is None:
        raise ValueError("This estimator requires y to be passed, but the target y is None.")
    result = column_or_1d(_preserve_text(y), warn=True)
    check_consistent_length(result, range(n))
    if result.dtype.kind == "c":
        raise ValueError("Complex data not supported")
    if result.dtype.kind == "O":
        invalid = _missing(result).any() or any(
            isinstance(v, Real) and not np.isfinite(float(v)) for v in result
        )
    else:
        invalid = result.dtype.kind in "fmM" and not np.isfinite(result).all()
    if invalid:
        raise ValueError("Input y contains missing or infinite values.")
    return result


def continuous(y):
    result = np.asarray(y, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Input y contains NaN or infinity.")
    return result


def _array(x):
    dtype = getattr(x, "dtype", None)
    kind = getattr(dtype, "kind", None)
    # Integer labels in a pandas Categorical still denote unordered groups.
    categorical = getattr(dtype, "name", None) == "category"
    a = np.asarray(x, dtype=object if categorical else None)
    # A null can promote the entire column to float64, merging IDs above 2**53.
    # Keep integer values and their missing mask separate, including in CV slices.
    if dtype is not None and a.dtype.kind in "Of" and hasattr(x, "to_numpy"):
        if kind in ("i", "u"):
            values = x.to_numpy(dtype=dtype.numpy_dtype, na_value=0)
            return np.ma.array(values, mask=x.isna().to_numpy())
        if hasattr(x, "fill_null") and dtype.is_integer():  # Polars
            return np.ma.array(x.fill_null(0).to_numpy(), mask=x.is_null().to_numpy())
        if kind == "f" and a.dtype.kind == "O":
            a = x.to_numpy(dtype=float, na_value=np.nan)
    if a.dtype.kind == "c":
        raise ValueError("Complex data not supported")
    if a.dtype.kind == "f" and np.isinf(a).any():
        raise ValueError("Input X contains infinity.")
    if a.dtype.kind in "mM":
        # NaT is not equal to itself, so it cannot serve as a dictionary key.
        a = np.asarray(list(a), dtype=object)
    if a.dtype.kind == "O":
        missing = _missing(a)
        if missing.any():
            a = a.copy()
            a[missing] = None
        if any(isinstance(v, (dict, list, set, np.ndarray)) for v in a):
            raise TypeError("argument must be a string or a number")
    return a


def table(X, estimator=None):
    if estimator is not None:
        check_is_fitted(estimator, "n_features_in_")
    names = getattr(X, "columns", None)
    if names is not None and all(isinstance(s, str) for s in names):
        names = np.asarray(names, dtype=object)
        if len(set(names)) != len(names):
            raise ValueError("Feature names must be unique.")
    else:
        names = None
    if hasattr(X, "iloc") or hasattr(X, "get_columns"):
        if len(X.shape) != 2:
            raise ValueError("Expected 2D input. Pass a table with one or more columns.")
        if not X.shape[0] or not X.shape[1]:
            raise ValueError("X must contain samples and features.")
        raw = (X.iloc[:, i] for i in range(X.shape[1])) if hasattr(X, "iloc") else X.get_columns()
    else:
        matrix = check_array(_preserve_text(X), dtype=None, **{_FINITE: False})
        raw = matrix.T
    cols = tuple(_array(col) for col in raw)
    if estimator is not None:
        if len(cols) != estimator.n_features_in_:
            raise ValueError(
                f"X has {len(cols)} features, but {type(estimator).__name__} is expecting {estimator.n_features_in_} features as input."
            )
        if (
            names is not None
            and hasattr(estimator, "feature_names_in_")
            and not np.array_equal(names, estimator.feature_names_in_)
        ):
            raise ValueError("Feature names and order must match the fitted data.")
    return cols, names


def remember(estimator, cols, names):
    estimator.n_features_in_ = len(cols)
    if names is None:
        vars(estimator).pop("feature_names_in_", None)
    else:
        estimator.feature_names_in_ = names.copy()


class TableTags:
    """Describe supported inputs on both sides of the sklearn 1.6 tag change."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()  # type: ignore[misc]  # sklearn mixin
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.target_tags.required = True
        return tags

    def _more_tags(self):
        return {"allow_nan": True, "requires_y": True}
