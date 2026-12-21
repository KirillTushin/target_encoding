"""Training and inference interfaces for smoothed target encoding."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from ._splits import cv_splitter
from ._statistics import TargetStatistic


def _column_names(X):
    names = getattr(X, "columns", None)
    if names is not None and all(isinstance(name, str) for name in names):
        return np.asarray(names, dtype=object)
    return None


class BaseTargetEncoder:
    """Learn a target mean for each category or numeric interval in one column."""

    def __init__(self, alpha=0.0, max_bins=30, binning="uniform"):
        self.statistic = TargetStatistic(alpha, max_bins, binning)

    def fit(self, x_array, target_array):
        self.statistic.fit(x_array, target_array)
        return self

    def transform(self, x_array):
        stat = self.statistic
        if not stat.is_fitted:
            raise ValueError("Fit the encoder before transforming data.")
        if stat.bins is not None:
            x_array = stat.discretize(x_array)
        return np.fromiter(
            (stat.map_cat.get(value, stat.global_mean) for value in x_array),
            dtype=float,
            count=len(x_array),
        )


class TargetEncoder(TransformerMixin, BaseEstimator):
    """Encode features using category means smoothed toward the overall mean.

    alpha controls the weight of the overall mean. Numeric columns can use
    uniform or quantile bins. Strings are treated as individual categories.
    Use split=(5,) for five-fold cross-fitting. The historical default (3, 3)
    subdivides each outer block into three folds, so the statistics for a row
    use only the other inner folds of its own block. An empty split disables
    cross-fitting and permits target leakage on the training data.
    """

    def __init__(self, alpha=10, max_bins=30, split=(3, 3), binning="uniform"):
        self.alpha = alpha
        self.max_bins = max_bins
        self.split = split
        self.binning = binning

    def _validate_training(self, dataset, target_array):
        if not isinstance(self.alpha, Real) or not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative.")
        if not isinstance(self.max_bins, Integral) or self.max_bins < 1:
            raise ValueError("max_bins must be a positive integer.")
        if self.binning not in ("uniform", "quantile"):
            raise ValueError("binning must be 'uniform' or 'quantile'.")
        return check_X_y(dataset, target_array, dtype=None, y_numeric=True)

    def _encode_one_feature(self, x_array, target_array):
        encoder = BaseTargetEncoder(self.alpha, self.max_bins, self.binning)
        return encoder.fit(x_array, target_array)

    def fit(self, dataset, target_array):
        """Learn full training statistics for inference."""
        names = _column_names(dataset)
        dataset, target_array = self._validate_training(dataset, target_array)
        self._encodings = [self._encode_one_feature(col, target_array) for col in dataset.T]
        self.n_features_in_ = dataset.shape[1]
        if names is None:
            vars(self).pop("feature_names_in_", None)
        else:
            self.feature_names_in_ = names.copy()
        return self

    def get_feature_names_out(self, input_features=None):
        """Keep the original column names, or generate x0, x1, ... for arrays."""
        check_is_fitted(self, "n_features_in_")
        names = getattr(self, "feature_names_in_", None)
        if input_features is not None:
            supplied = np.asarray(input_features, dtype=object)
            if supplied.shape != (self.n_features_in_,):
                raise ValueError(f"Expected {self.n_features_in_} feature names.")
            if names is not None and not np.array_equal(names, supplied):
                raise ValueError("Feature names and order must match the fitted data.")
            return supplied.copy()
        if names is not None:
            return names.copy()
        return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

    def fit_transform(self, X, y):
        """Produce training encodings using the configured folds."""
        return self.transform_train(X, y)

    def transform(self, X):
        """Encode unseen rows with the full training statistics."""
        return self.transform_test(X)

    def transform_train(self, dataset, target_array):
        """Cross-fit training rows and retain full statistics for future calls."""
        original = dataset
        dataset, target_array = self._validate_training(dataset, target_array)
        result = np.empty(dataset.shape, dtype=float)
        indices = np.arange(len(dataset))
        for train, valid in cv_splitter(indices, target_array, self.split):
            for i, col in enumerate(dataset.T):
                enc = self._encode_one_feature(col[train], target_array[train])
                result[valid, i] = enc.transform(col[valid])
        self.fit(original, target_array)
        return result

    def transform_test(self, dataset):
        """Encode rows in training column order, falling back to the prior."""
        check_is_fitted(self, "n_features_in_")
        names = _column_names(dataset)
        if names is not None:
            self.get_feature_names_out(names)
        dataset = check_array(dataset, dtype=None)
        if dataset.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {dataset.shape[1]}.")
        result = np.empty(dataset.shape, dtype=float)
        for i, enc in enumerate(self._encodings):
            result[:, i] = enc.transform(dataset[:, i])
        return result
