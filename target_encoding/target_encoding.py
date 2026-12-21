"""Smoothed target encoding, binary classification and regression."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from target_encoding.utils import TargetStatistic, cv_splitter

__version__ = "1.2.0"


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
            dtype=float, count=len(x_array),
        )


class TargetEncoder(BaseEstimator):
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
        dataset, target_array = self._validate_training(dataset, target_array)
        self._encodings = [
            self._encode_one_feature(col, target_array) for col in dataset.T
        ]
        self.n_features_in_ = dataset.shape[1]
        return self

    def fit_transform(self, X, y):
        """Produce training encodings using the configured folds."""
        return self.transform_train(X, y)

    def transform(self, X):
        """Encode unseen rows with the full training statistics."""
        return self.transform_test(X)

    def transform_train(self, dataset, target_array):
        """Cross-fit training rows and retain full statistics for future calls."""
        dataset, target_array = self._validate_training(dataset, target_array)
        result = np.empty(dataset.shape, dtype=float)
        indices = np.arange(len(dataset))
        for train, valid in cv_splitter(indices, target_array, self.split):
            for i, col in enumerate(dataset.T):
                enc = self._encode_one_feature(col[train], target_array[train])
                result[valid, i] = enc.transform(col[valid])
        self.fit(dataset, target_array)
        return result

    def transform_test(self, dataset):
        """Encode rows in training column order, falling back to the prior."""
        check_is_fitted(self, "n_features_in_")
        dataset = check_array(dataset, dtype=None)
        if dataset.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {dataset.shape[1]}.")
        result = np.empty(dataset.shape, dtype=float)
        for i, enc in enumerate(self._encodings):
            result[:, i] = enc.transform(dataset[:, i])
        return result


class _TargetPredictor(TargetEncoder):
    """Average encoded columns selected once from the training set."""

    def __init__(self, alpha=10, max_bins=30, used_features=10, binning="uniform"):
        super().__init__(alpha, max_bins, binning=binning)
        self.used_features = used_features

    def fit(self, dataset, target_array):
        """Keep up to used_features columns with the largest training spread."""
        if not isinstance(self.used_features, Integral) or self.used_features < 1:
            raise ValueError("used_features must be a positive integer.")
        super().fit(dataset, target_array)
        spread = self.transform_test(dataset).std(axis=0)
        self.selected_features_ = np.argsort(-spread, kind="stable")[:self.used_features]
        return self

    def predict(self, dataset):
        """Average the fitted column estimates for each row."""
        encoded = self.transform_test(dataset)
        return np.mean(encoded[:, self.selected_features_], axis=1)


class TargetEncoderRegressor(RegressorMixin, _TargetPredictor):
    """Predict numerical targets using a fixed set of encoded columns."""


class TargetEncoderClassifier(ClassifierMixin, _TargetPredictor):
    """Estimate probabilities for binary labels coded as zero and one."""

    def fit(self, dataset, target_array):
        """Learn the smoothed event rates and feature ranking."""
        if not np.isin(target_array, [0, 1]).all():
            raise ValueError("Binary targets must be encoded as 0 and 1.")
        super().fit(dataset, target_array)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, dataset):
        """Return probabilities in class order [0, 1]."""
        pred = super().predict(dataset)
        return np.column_stack((1 - pred, pred))

    def predict(self, dataset):
        """Predict the more probable class, resolving ties as class zero."""
        return np.argmax(self.predict_proba(dataset), axis=1)
