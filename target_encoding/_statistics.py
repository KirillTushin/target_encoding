"""Statistics for a single categorical or continuous column."""

import numpy as np


class TargetStatistic:
    """Smoothed target means for a single feature."""

    def __init__(self, alpha=0.0, max_bins=30, binning="uniform"):
        self.alpha = alpha
        self.max_bins = max_bins
        self.binning = binning
        self.is_fitted = False

    def discretize(self, x_array):
        if self.bins is None:
            raise ValueError("No numeric intervals have been fitted.")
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
