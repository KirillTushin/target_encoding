"""Cross-fitted target means and class probabilities."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from ._columns import BaseTargetEncoder
from ._interactions import Partitions, column, resolve
from ._parallel import Workers
from ._selection import select, settings
from ._splits import cv_splitter, resolve_split
from ._table import TableTags, continuous, remember, table, target, validate_bins


def _unique_names(names):
    """Protect input names when a generated interaction or class label collides."""
    reserved = set(names)
    if len(reserved) == len(names):
        return names.copy()
    result = []
    counts: dict[str, int] = {}
    for name in names:
        number = counts.get(name, 0) + 1
        if number > 1:
            while f"{name}__{number}" in reserved:
                number += 1
        counts[name] = number
        result.append(name if number == 1 else f"{name}__{number}")
    return np.asarray(result, dtype=object)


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
    a separate category. target_mean_ holds the full-training fallback,
    a scalar for a single output or a vector in classes_ order for multiclass.

    interactions=None keeps individual columns. Use "pairwise" for all
    pairs or a sequence of groups of names or zero-based column indices
    to add joint categories or bins. "auto" screens up to 24 inputs and keeps
    up to max_interactions pairs (default 1). interaction_alpha overrides
    smoothing of joint tables. It defaults to max(alpha, 20) in auto mode
    and alpha otherwise. interactions_ stores resolved indices and
    interaction_scores_ contains estimated gains for automatic pairs.
    In auto mode fit_transform selects independently within each fold.
    Output slots are ordered by gain. Unused slots contain the fold prior.

    n_jobs limits worker threads. None follows the joblib context (one
    by default), -1 allows all available CPUs. Small tasks run serially.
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
        max_interactions=1,
        interaction_alpha=None,
        n_jobs=None,
    ):
        self.alpha = alpha
        self.max_bins = max_bins
        self.split = split
        self.binning = binning
        self.target_type = target_type
        self.interactions = interactions
        self.max_interactions = max_interactions
        self.interaction_alpha = interaction_alpha
        self.n_jobs = n_jobs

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
        with Workers(self.n_jobs) as workers:
            return self._learn(X, y, training, workers)

    def _learn(self, X, y, training, workers):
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
        split = resolve_split(self.split, binary, len(raw))

        auto, smoothing = settings(self, alpha)
        fixed = () if auto else resolve(self.interactions, len(cols), names)
        slots = min(self.max_interactions, len(cols) * (len(cols) - 1) // 2) if auto else len(fixed)
        size = len(cols) + slots

        def learn(inputs, v, jobs):
            parts = Partitions(inputs, fixed, binning)
            if auto:
                groups, gains = select(parts, v, bins, alpha, smoothing, slots, jobs)
                parts.groups = groups
            else:
                groups, gains = fixed, np.empty(0)

            def encode(i):
                strength = alpha if i < len(inputs) else smoothing
                return BaseTargetEncoder(strength, bins, binning)._fit_partition(
                    parts.get(i, bins), v
                )

            indices = range(len(inputs) + len(groups))
            work = len(v) * len(indices) if len(v) >= 8192 else 0
            return jobs.map(encode, indices, work=work), groups, gains

        result = None
        if training:
            if split and len(raw) < 2:
                raise ValueError("Cross-fitting requires at least two rows.")
            result = np.empty((len(raw), size * width))
            folds = cv_splitter(np.arange(len(raw)), raw, split)

            # For large tables avoid copying several full training folds concurrently.
            work = sum(len(a) for a, _ in folds) * len(cols) if len(raw) >= 4096 else 0
            copies = workers.count(len(folds), work)
            if copies * (sum(x.nbytes for x in cols) + values.nbytes) > 256 * 1024**2:
                work = 0
            inner = workers if workers.count(len(folds), work) <= 1 else Workers(1)

            def encode_fold(pair):
                train, valid = pair
                inputs = tuple(x[train] for x in cols)
                test = tuple(x[valid] for x in cols)
                # Folds have disjoint output rows. No nested worker pools.
                encoders, _, _ = learn(inputs, values[train], inner)
                if len(encoders) < size:
                    result[valid, len(encoders) * width :] = np.tile(
                        values[train].mean(axis=0), size - len(encoders)
                    )
                for i, model in enumerate(encoders):
                    result[valid, i * width : (i + 1) * width] = model.transform(
                        column(test, i, model.spec)
                    )

            workers.map(encode_fold, folds, work=work)
        self._encodings, self.interactions_, self.interaction_scores_ = learn(cols, values, workers)
        self._rank_slots = slots if auto else 0
        prior = values.mean(axis=0)
        self.target_mean_ = float(prior[0]) if width == 1 else prior
        self._padding = np.tile(prior, size - len(self._encodings))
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

        def apply(i):
            enc = self._encodings[i]
            return enc.transform(column(cols, i, enc.spec))

        with Workers(getattr(self, "n_jobs", None)) as workers:
            n = len(cols[0])
            indices = range(len(self._encodings))
            blocks = workers.map(apply, indices, work=n * len(indices) if n >= 8192 else 0)
        if len(getattr(self, "_padding", ())):
            blocks.append(np.broadcast_to(self._padding, (len(cols[0]), len(self._padding))))
        return np.column_stack(blocks)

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
        if getattr(self, "_rank_slots", 0):
            names = np.asarray(
                [*names, *(f"interaction_{i + 1}" for i in range(self._rank_slots))], dtype=object
            )
        elif getattr(self, "interactions_", ()):
            extra = [" & ".join(str(names[i]) for i in group) for group in self.interactions_]
            names = np.asarray([*names, *extra], dtype=object)
        if self.n_outputs_ > 1:
            names = np.array([f"{s}_{k}" for s in names for k in self.classes_], dtype=object)
        return _unique_names(names)
