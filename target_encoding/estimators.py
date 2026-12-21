"""Standalone estimators using a fixed set of encoded columns."""

from numbers import Integral

import numpy as np
from sklearn.base import ClassifierMixin, RegressorMixin

from .encoding import TargetEncoder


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
        self.selected_features_ = np.argsort(-spread, kind="stable")[: self.used_features]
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
