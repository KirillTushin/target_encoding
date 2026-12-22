"""Partitions used to generate out-of-fold training features."""

from numbers import Integral
from typing import List, Tuple, Union

import numpy as np
from sklearn.model_selection import BaseCrossValidator, check_cv


def resolve_split(split, binary, n):
    """Normalize once so fit and fit_transform describe the same fold policy."""
    if isinstance(split, str):
        if split != "auto":
            raise ValueError("The only supported string for split is 'auto'.")
        return (3, 3) if binary and n >= 9 else (min(5, n),)
    if isinstance(split, Integral) or hasattr(split, "split"):
        return (split,)
    if isinstance(split, list) and not split:
        raise ValueError("Empty split list. Use split=() only for in-sample encodings.")
    if not isinstance(split, (tuple, list)):
        raise ValueError("split must be a fold count, splitter, or tuple.")
    return tuple(split)


def _checked_indices(values, size):
    indices = np.asarray(values)
    if indices.dtype.kind == "b" and indices.shape == (size,):
        indices = np.flatnonzero(indices)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or np.any(indices < 0)
        or np.any(indices >= size)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Fold indices must be unique, nonempty and within the current block.")
    return indices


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
        train = _checked_indices(train, len(indexes))
        valid = _checked_indices(valid, len(indexes))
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
