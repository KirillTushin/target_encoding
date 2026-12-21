"""Cross training-fold category or bin codes without constructing a Cartesian table."""

from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
from threading import Lock
from typing import Optional, Union

import numpy as np

from ._columns import Partition, partition


def resolve(interactions, width, names):
    """Resolve names once. Keep the requested output order, rejecting duplicate groups."""
    if interactions is None:
        return ()
    if isinstance(interactions, str) and interactions == "pairwise":
        return tuple(combinations(range(width), 2))
    if not isinstance(interactions, (tuple, list)):
        raise ValueError("interactions must be None, 'auto', 'pairwise', or a sequence of groups.")
    lookup = {} if names is None else {name: i for i, name in enumerate(names)}
    groups = []
    seen = set()
    for group in interactions:
        if not isinstance(group, (tuple, list)) or len(group) < 2:
            raise ValueError("Each group in interactions needs at least two columns.")
        indices = []
        for column in group:
            if isinstance(column, str) and column in lookup:
                indices.append(lookup[column])
            elif (
                isinstance(column, Integral)
                and not isinstance(column, bool)
                and 0 <= int(column) < width
            ):
                indices.append(int(column))
            else:
                raise ValueError(f"Unknown column in interactions: {column!r}.")
        key = frozenset(indices)
        if len(key) != len(indices) or key in seen:
            raise ValueError("Repeated column or duplicate group in interactions.")
        groups.append(tuple(indices))
        seen.add(key)
    return tuple(groups)


@dataclass
class Joint:
    """Combine two code spaces. Large products store just the observed keys."""

    left: Union["Joint", Partition]
    right: Partition
    stride: int
    keys: Optional[np.ndarray]
    inputs: tuple = ()

    def indices(self, columns):
        left = self.left.indices(columns[:-1] if len(columns) > 2 else columns[0])
        code = left * self.stride + self.right.indices(columns[-1])
        if self.keys is None:
            return code
        idx = np.searchsorted(self.keys, code)
        unknown = self.keys[np.minimum(idx, len(self.keys) - 1)] != code
        idx[unknown] = len(self.keys)
        return idx


def _cross(left, right):
    spec, ids, counts = left
    other, rhs, sizes = right
    # Widen cached byte codes before multiplying. Compact at each step of a
    # higher-order interaction so the stride never grows exponentially.
    code = ids.astype(np.intp, copy=False) * len(sizes) + rhs
    product = len(counts) * len(sizes)
    if product <= min(4096, max(256, len(code) * 2)):
        return Joint(spec, other, len(sizes), None), code, np.bincount(code, minlength=product)
    keys, inverse, observed = np.unique(code, return_inverse=True, return_counts=True)
    return Joint(spec, other, len(sizes), keys), inverse.ravel(), np.r_[observed, 0]


def column(cols, index, spec):
    """Supply raw inputs for a fitted univariate or joint partition."""
    if index < len(cols):
        return cols[index]
    return tuple(cols[j] for j in spec.inputs)


class Partitions:
    """Fit on one set of rows. Reuse component bins across groups and boosting steps."""

    def __init__(self, cols, groups, binning, *, reuse=False):
        self.cols = cols
        self.groups = groups
        self.binning = binning
        self.cache: dict = {}
        self.reuse = reuse
        self.budget = 128 * 1024**2
        self.lock = Lock()

    def get(self, index, bins):
        key = (index, bins)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if index < len(self.cols):
            group = partition(self.cols[index], bins, self.binning)
        else:
            inputs = self.groups[index - len(self.cols)]
            group = self.get(inputs[0], bins)
            for j in inputs[1:]:
                group = _cross(group, self.get(j, bins))
            group[0].inputs = inputs
        spec, ids, counts = group
        if self.reuse or (self.groups and index < len(self.cols)):
            if len(counts) <= 256:
                ids = ids.astype(np.uint8)
                group = (spec, ids, counts)
            size = ids.nbytes + counts.nbytes
            if spec.keys is not None:
                size += spec.keys.nbytes
            if self.groups or spec.mapping is None:
                # A pair and a parent can request the same column concurrently.
                with self.lock:
                    if size <= self.budget and key not in self.cache:
                        self.cache[key] = group
                        self.budget -= size
        return group
