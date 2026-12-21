"""Single-column statistics and cross-fitting partitions."""

from typing import List, Tuple, Union

import numpy as np
from sklearn.model_selection import BaseCrossValidator, check_cv


class TargetStatistic:
    """Smoothed target means for a single feature."""

    def __init__(self, alpha=0.0, max_bins=30, binning="uniform"):
        self.alpha = alpha
        self.max_bins = max_bins
        self.binning = binning
        self.is_fitted = False

    def discretize(self, x_array):
        if self.binning == "quantile":
            return np.searchsorted(self.bins, x_array)
        return np.digitize(x_array, self.bins)

    def fit(self, x_array, target_array):
        self.bins = None
        if x_array.dtype.kind in "iuf":
            n = len(np.unique(x_array))
            if self.binning == "quantile" and n > self.max_bins:
                levels = np.arange(1, self.max_bins) / self.max_bins
                self.bins = np.unique(np.quantile(x_array, levels))
            elif self.binning == "uniform" and n >= self.max_bins:
                # Preserve the 1.1 edge convention, including the upper endpoint.
                self.bins = np.histogram_bin_edges(x_array, self.max_bins)
        if self.bins is not None:
            x_array = self.discretize(x_array)

        keys, inverse, counts = np.unique(x_array, return_inverse=True, return_counts=True)
        sums = np.bincount(inverse.ravel(), weights=target_array)
        self.global_mean = np.mean(target_array)
        estimates = (sums + self.alpha * self.global_mean) / (counts + self.alpha)
        self.map_cat = dict(zip(keys, estimates))
        self.is_fitted = True


def cv_splitter(
        indexes: np.ndarray,
        target_array: np.ndarray,
        split: Tuple[Union[int, BaseCrossValidator], ...] = (3, 3),
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return original row indices, optionally subdividing each held-out block."""
    if not split:
        return [(indexes, indexes)]

    result = []
    cv = check_cv(split[0])
    for train, valid in cv.split(indexes, target_array):
        if np.intersect1d(indexes[train], indexes[valid]).size:
            raise ValueError("Training and validation rows must not overlap.")
        if len(split) == 1:
            result.append((indexes[train], indexes[valid]))
        else:
            result.extend(cv_splitter(indexes[valid], target_array[valid], split[1:]))
    held_out = np.concatenate([valid for _, valid in result]) if result else np.array([])
    if not np.array_equal(np.sort(held_out), np.sort(indexes)):
        raise ValueError("Cross-validation must hold out each row exactly once.")
    return result
