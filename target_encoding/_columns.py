"""Per-column partitions. Reserve one bucket for missing and one for unseen values."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Partition:
    kind: str
    keys: np.ndarray
    mapping: Optional[dict] = None

    def indices(self, x):
        if isinstance(x, np.ma.MaskedArray):
            ids = self.indices(x.data)
            # Missing buckets differ for categories, exact numeric keys and bins.
            ids[x.mask] = self.indices(np.array([np.nan]))[0]
            return ids
        if self.kind == "category":
            lookup = self.mapping
            assert lookup is not None
            if x.dtype.kind == "f" and np.isnan(x).any():
                x = x.astype(object)
                x[np.isnan(x.astype(float))] = None
            return np.fromiter((lookup.get(v, len(lookup)) for v in x), np.intp, len(x))
        if x.dtype.kind not in "biuf":
            x = np.asarray(x, dtype=float)
        if self.kind == "numeric":
            ids = np.searchsorted(self.keys, x)
            test = np.minimum(ids, len(self.keys) - 1)
            ids[self.keys[test] != x] = len(self.keys) + 1
            ids[np.isnan(x)] = len(self.keys)
            return ids
        ids = np.searchsorted(self.keys, x, side="left" if self.kind == "quantile" else "right")
        ids[np.isnan(x)] = len(self.keys) + 1
        return ids


def partition(x, max_bins, binning):
    """Return a reusable partition, row codes and group sizes on training rows only."""
    if x.dtype.kind not in "biuf":
        lookup: dict = {}
        codes = np.fromiter((lookup.setdefault(k, len(lookup)) for k in x), np.intp, len(x))
        return (
            Partition("category", np.empty(0), lookup),
            codes,
            np.bincount(codes, minlength=len(lookup) + 1),
        )
    if isinstance(x, np.ma.MaskedArray):
        clean = x.compressed()
    else:
        clean = x[~np.isnan(x)] if x.dtype.kind == "f" else x
    # Short-circuit the full sort on continuous columns.
    unique = np.unique(clean[: max_bins * 3 + 1])
    if len(unique) <= max_bins and len(clean) > max_bins * 3 + 1:
        unique = np.unique(clean)
    if binning == "quantile" and len(unique) > max_bins:
        spec = Partition(binning, np.unique(np.quantile(clean, np.arange(1, max_bins) / max_bins)))
    elif binning == "uniform" and len(unique) >= max_bins:
        spec = Partition(binning, np.histogram_bin_edges(clean, max_bins))
    else:
        spec = Partition("numeric", unique if len(unique) else np.array([0.0]))
    ids = spec.indices(x)
    return spec, ids, np.bincount(ids, minlength=len(spec.keys) + 2)


def statistics(codes, counts, y, alpha, prior=None):
    """Group means of a matrix of targets. Empty bins always use the local prior."""
    if prior is None:
        prior = y.mean(axis=0)
    sums = np.stack(
        [np.bincount(codes, weights=v, minlength=len(counts)) for v in y.T], axis=1
    ).astype(float, copy=False)
    sums += alpha * prior
    sums /= np.where(counts > 0, counts + alpha, 1)[:, None]
    sums[counts == 0] = prior
    return sums


class BaseTargetEncoder:
    """Single-column adapter retained for users of the 1.x import path."""

    def __init__(self, alpha=0.0, max_bins=30, binning="uniform"):
        self.alpha = alpha
        self.max_bins = max_bins
        self.binning = binning

    def fit(self, x_array, target_array):
        return self._fit_partition(partition(x_array, self.max_bins, self.binning), target_array)

    def _fit_partition(self, group, target_array):
        self.spec, ids, counts = group
        y = np.asarray(target_array)
        self.scalar = y.ndim == 1
        self.values = statistics(ids, counts, y.reshape(len(y), -1), self.alpha)
        return self

    def transform(self, x_array):
        if not hasattr(self, "values"):
            raise ValueError("Fit the encoder before transforming data.")
        out = self.values[self.spec.indices(x_array)]
        return out[:, 0] if self.scalar else out
