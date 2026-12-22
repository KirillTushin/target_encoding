"""Standalone estimators using a fixed set of encoded columns."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets

from ._boost import infer, softmax, train
from ._table import TableTags, continuous, remember, table, target
from .encoding import TargetEncoder


class _TargetPredictor(TargetEncoder):
    """Average encoded columns selected once from the training set."""

    def __init__(self, alpha=10, max_bins=30, used_features=10, binning="uniform", *, n_jobs=None):
        super().__init__(alpha, max_bins, binning=binning, n_jobs=n_jobs)
        self.used_features = used_features

    def fit(self, dataset, target_array):
        """Keep up to used_features columns with the largest training spread."""
        if not isinstance(self.used_features, Integral) or self.used_features < 1:
            raise ValueError("used_features must be a positive integer.")
        super().fit(dataset, target_array)
        spread = np.asarray(self.transform_test(dataset)).std(axis=0)
        self.selected_features_ = np.argsort(-spread, kind="stable")[: self.used_features]
        return self

    def predict(self, dataset):
        """Average the fitted column estimates for each row."""
        encoded = np.asarray(self.transform_test(dataset))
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


class _AdditiveEstimator(TableTags, BaseEstimator):
    def __init__(
        self,
        alpha=10,
        max_bins=30,
        used_features=10,
        binning="uniform",
        *,
        n_iter=1,
        learning_rate=1.0,
        selection="spread",
        interactions=None,
        max_interactions=1,
        interaction_alpha=None,
        n_jobs=None,
    ):
        self.alpha = alpha
        self.max_bins = max_bins
        self.used_features = used_features
        self.binning = binning
        self.n_iter = n_iter
        self.learning_rate = learning_rate
        self.selection = selection
        self.interactions = interactions
        self.max_interactions = max_interactions
        self.interaction_alpha = interaction_alpha
        self.n_jobs = n_jobs

    def _learn(self, cols, names, start, objective, values, *, probability_mean=False):
        steps = train(
            self,
            cols,
            start,
            objective,
            selection=self.selection,
            names=names,
            selection_target=values,
            probability_mean=probability_mean,
        )
        self.steps_ = steps
        self.intercept_ = start
        self.selected_features_ = np.array([j for j, _, _ in steps[0].columns])
        remember(self, cols, names)

    def _raw(self, X):
        cols, _ = table(X, self)
        return infer(cols, self.intercept_, self.steps_, getattr(self, "n_jobs", None))


class TargetEncodingRegressor(RegressorMixin, _AdditiveEstimator):
    """Estimate a numeric response with smoothed means of residuals.

    Every step scales the average residual correction by learning_rate.
    Set n_iter=1 and learning_rate=1 to average the selected group means.
    A tuple of max_bins cycles over resolutions.
    selection='validation' screens features by three-fold prediction error.

    interactions=None keeps individual columns. Use "pairwise" for all
    pairs or a sequence of groups of names or zero-based column indices
    to add joint categories or bins. "auto" screens up to 24 inputs and keeps
    up to max_interactions pairs (default 1). interaction_alpha overrides
    smoothing of joint tables. It defaults to max(alpha, 20) in auto mode
    and alpha otherwise. interactions_ stores resolved indices and
    interaction_scores_ contains estimated gains for automatic pairs.

    n_jobs limits worker threads. None follows the joblib context (one
    by default), -1 allows all available CPUs. Small tasks run serially.
    """

    def __init__(
        self,
        alpha=10,
        max_bins=(8, 16, 32),
        used_features=3,
        binning="quantile",
        *,
        n_iter=24,
        learning_rate=0.5,
        selection="spread",
        interactions=None,
        max_interactions=1,
        interaction_alpha=None,
        n_jobs=None,
    ):
        super().__init__(
            alpha,
            max_bins,
            used_features,
            binning,
            n_iter=n_iter,
            learning_rate=learning_rate,
            selection=selection,
            interactions=interactions,
            max_interactions=max_interactions,
            interaction_alpha=interaction_alpha,
            n_jobs=n_jobs,
        )

    def fit(self, X, y):
        """Learn additive steps on training data."""
        cols, names = table(X)
        values = continuous(target(y, len(cols[0])))[:, None]
        self._learn(
            cols, names, values.mean(axis=0), lambda raw: (values - raw, lambda m: m), values
        )
        return self

    def predict(self, X):
        """Predict one real value per row."""
        return self._raw(X)[:, 0]


class TargetEncodingClassifier(ClassifierMixin, _AdditiveEstimator):
    """Classify with smoothed target means or additive logit corrections.

    One step averages class probabilities. Multiple steps use diagonal
    Newton corrections with bounded updates and softmax normalization.
    Binary and multiclass outputs follow classes_ order. learning_rate
    scales logit corrections and has no effect on a single probability mean.

    interactions=None keeps individual columns. Use "pairwise" for all
    pairs or a sequence of groups of names or zero-based column indices
    to add joint categories or bins. "auto" screens up to 24 inputs and keeps
    up to max_interactions pairs (default 1). interaction_alpha overrides
    smoothing of joint tables. It defaults to max(alpha, 20) in auto mode
    and alpha otherwise. interactions_ stores resolved indices and
    interaction_scores_ contains estimated gains for automatic pairs.

    n_jobs limits worker threads. None follows the joblib context (one
    by default), -1 allows all available CPUs. Small tasks run serially.
    """

    def __init__(
        self,
        alpha=10,
        max_bins=(4, 8, 16),
        used_features=10,
        binning="quantile",
        *,
        n_iter=12,
        learning_rate=0.8,
        selection="spread",
        interactions=None,
        max_interactions=1,
        interaction_alpha=None,
        n_jobs=None,
    ):
        super().__init__(
            alpha,
            max_bins,
            used_features,
            binning,
            n_iter=n_iter,
            learning_rate=learning_rate,
            selection=selection,
            interactions=interactions,
            max_interactions=max_interactions,
            interaction_alpha=interaction_alpha,
            n_jobs=n_jobs,
        )

    def fit(self, X, y):
        """Fit one shared partition per column across all classes."""
        cols, names = table(X)
        labels = target(y, len(cols[0]))
        check_classification_targets(labels)
        classes, ids = np.unique(labels, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Only one class found. At least 2 classes are required.")
        k = len(classes)
        values = np.eye(k)[ids.ravel()]
        prior = values.mean(axis=0)
        if self.n_iter == 1:
            start = np.zeros(k)

            def objective(raw):
                return values, lambda m: m
        else:
            start = np.log(prior)

            def objective(raw):
                p = softmax(raw)

                def correction(means):
                    step = means[:, :k] / np.maximum(means[:, k:], 1e-6)
                    return np.clip(step * (k - 1) / k, -2, 2)

                return np.column_stack((values - p, p * (1 - p))), correction

        self._learn(cols, names, start, objective, values, probability_mean=self.n_iter == 1)
        self.classes_ = classes
        self.logit_ = self.n_iter > 1
        return self

    def predict_proba(self, X):
        """Return probabilities in classes_ order."""
        raw = self._raw(X)
        return softmax(raw) if self.logit_ else raw / raw.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Predict the most probable class, resolving ties by classes_ order."""
        pred = self.predict_proba(X)
        return self.classes_[np.argmax(pred, axis=1)]
