"""Cross-fitted target means and class probabilities."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from ._columns import BaseTargetEncoder
from ._interactions import Partitions, column, resolve
from ._splits import cv_splitter
from ._table import TableTags, continuous, remember, table, target, validate_bins


class TargetEncoder(TransformerMixin, TableTags, BaseEstimator):
    """Smoothed group means for downstream models.

    Use fit_transform on training rows and transform on new data. With
    target_type="auto", numeric labels retain their numeric meaning, and
    strings are class labels. Set target_type="multiclass" for integer
    class codes. Output order is feature first, then sorted class label.

    With alpha=None and max_bins=None, multiclass uses 5 and 16 respectively.
    Other targets use 10 and 30. Regression and multiclass use quantile
    bins and five folds. Binary labels retain uniform bins and nested folds.
    Set target_type explicitly when the meaning of numeric outcomes is ambiguous.
    split also accepts a fold count, a splitter, or the legacy tuple of nested
    partitions. The empty tuple opts into in-sample encodings and can leak
    labels. Unseen categories use the training prior. Missing values form
    a separate category.

    interactions=None keeps individual columns. Use "pairwise" for all
    pairs or a sequence of groups of names or zero-based column indices
    to add joint categories or bins. interactions_ stores resolved indices.
    """

    classes_: np.ndarray

    def __init__(
        self,
        alpha=None,
        max_bins=None,
        split="auto",
        binning="auto",
        *,
        target_type="auto",
        interactions=None,
    ):
        self.alpha = alpha
        self.max_bins = max_bins
        self.split = split
        self.binning = binning
        self.target_type = target_type
        self.interactions = interactions

    def _outputs(self, y):
        kind = self.target_type
        if kind == "auto":
            kind = "class" if y.dtype.kind in "USO" and isinstance(y[0], str) else "continuous"
        elif kind not in ("continuous", "binary", "multiclass"):
            raise ValueError("target_type must be auto, continuous, binary or multiclass.")
        if kind == "continuous":
            return continuous(y)[:, None], None
        check_classification_targets(y)
        classes, labels = np.unique(y, return_inverse=True)
        if kind == "class":
            kind = "binary" if len(classes) == 2 else "multiclass"
        if kind == "binary":
            if len(classes) != 2:
                raise ValueError("Binary targets require two classes.")
            return labels.reshape(-1, 1).astype(float), classes
        return np.eye(len(classes))[labels.ravel()], classes

    def _fit(self, X, y, training):
        cols, names = table(X)
        raw = target(y, len(cols[0]))
        values, classes = self._outputs(raw)
        width = values.shape[1]
        binary = self.target_type == "binary" or (
            self.target_type == "auto" and width == 1 and np.isin(values, [0, 1]).all()
        )
        alpha = (5 if width > 1 else 10) if self.alpha is None else self.alpha
        bins = (16 if width > 1 else 30) if self.max_bins is None else self.max_bins
        binning = self.binning
        if binning == "auto":
            binning = "uniform" if binary else "quantile"
        validate_bins(alpha, bins, binning)
        split = self.split
        if isinstance(split, str) and split == "auto":
            split = (3, 3) if binary and len(raw) >= 9 else min(5, len(raw))

        groups = resolve(self.interactions, len(cols), names)
        size = len(cols) + len(groups)

        def learn(inputs, v):
            parts = Partitions(inputs, groups, binning)
            for i in range(size):
                yield BaseTargetEncoder(alpha, bins, binning)._fit_partition(parts.get(i, bins), v)

        result = None
        if training:
            if isinstance(split, Integral) or hasattr(split, "split"):
                split = (split,)
            if not isinstance(split, (tuple, list)):
                raise ValueError("split must be a fold count, splitter, or tuple.")
            result = np.empty((len(raw), size * width))
            for train, valid in cv_splitter(np.arange(len(raw)), raw, tuple(split)):
                inputs = tuple(x[train] for x in cols)
                test = tuple(x[valid] for x in cols)
                for i, model in enumerate(learn(inputs, values[train])):
                    result[valid, i * width : (i + 1) * width] = model.transform(
                        column(test, i, model.spec)
                    )
        self._encodings = list(learn(cols, values))
        self.interactions_ = groups
        remember(self, cols, names)
        self.alpha_ = alpha
        self.max_bins_ = bins
        self.binning_ = binning
        self.split_ = split
        self.n_outputs_ = width
        if classes is None:
            if hasattr(self, "classes_"):
                del self.classes_
        else:
            self.classes_ = classes
        return result

    def fit(self, X, y):
        """Learn full training statistics for inference."""
        self._fit(X, y, False)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Encode held-out rows and fit full statistics for inference."""
        if fit_params:
            raise TypeError(f"Unknown fit parameters: {sorted(fit_params)}")
        return self._fit(X, y, True)

    def transform(self, X):
        """Apply frozen statistics without reading targets."""
        cols, _ = table(X, self)
        return np.column_stack(
            [enc.transform(column(cols, i, enc.spec)) for i, enc in enumerate(self._encodings)]
        )

    def transform_train(self, dataset, target_array):
        return self.fit_transform(dataset, target_array)

    def transform_test(self, dataset):
        return self.transform(dataset)

    def get_feature_names_out(self, input_features=None):
        """Return one name per output in transform order."""
        check_is_fitted(self, "n_features_in_")
        names = getattr(self, "feature_names_in_", None)
        if input_features is not None:
            supplied = np.asarray(input_features, dtype=object)
            if supplied.shape != (self.n_features_in_,):
                raise ValueError(f"Expected {self.n_features_in_} feature names.")
            if names is not None and not np.array_equal(names, supplied):
                raise ValueError("Feature names and order must match the fitted data.")
            names = supplied
        if names is None:
            names = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        if getattr(self, "interactions_", ()):
            extra = [" & ".join(str(names[i]) for i in group) for group in self.interactions_]
            names = np.asarray([*names, *extra], dtype=object)
        if self.n_outputs_ > 1:
            return np.array([f"{s}_{k}" for s in names for k in self.classes_], dtype=object)
        return names.copy()
