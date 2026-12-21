"""Screen pairs by their incremental leave-one-out gain on the current training rows."""

from itertools import combinations
from numbers import Integral, Real

import numpy as np

from ._columns import partition

_MAX_COLUMNS = 24
_MAX_ROWS = 4096
_MAX_LEVELS = 64


def settings(model, alpha):
    limit = model.max_interactions
    if isinstance(limit, bool) or not isinstance(limit, Integral) or int(limit) < 1:
        raise ValueError("max_interactions must be a positive integer.")
    auto = isinstance(model.interactions, str) and model.interactions == "auto"
    smoothing = model.interaction_alpha
    if smoothing is None:
        smoothing = max(alpha, 20) if auto else alpha
    elif not isinstance(smoothing, Real) or not np.isfinite(float(smoothing)) or smoothing < 0:
        raise ValueError("interaction_alpha must be finite and nonnegative.")
    return auto, smoothing


def _gain(codes, levels, target, alpha):
    """Reduction in squared error vs the leave-one-out prior, one score per code row.

    For a centered target y, the prediction excluding i in a cell with sum S
    and size m is (S - c*y_i)/(m-1+alpha). Sum the errors by cell to avoid
    building a dense rows x pairs x classes prediction tensor.
    """
    n = len(target)
    offsets = np.cumsum(levels) - levels
    flat = (codes + offsets[:, None]).ravel()
    length = int(levels.sum())
    counts = np.bincount(flat, minlength=length)
    sums2 = np.zeros(length)
    for col in target.T:
        sums2 += np.bincount(flat, weights=np.tile(col, len(levels)), minlength=length) ** 2
    norm2 = np.einsum("ij,ij->i", target, target)
    squares = np.bincount(flat, weights=np.tile(norm2, len(levels)), minlength=length)
    c = 1 + alpha / (n - 1)
    denom = counts - 1 + alpha
    denom[counts < 2] = 1
    gain = (
        2 * (sums2 - c * squares) / denom - ((counts - 2 * c) * sums2 + c * c * squares) / denom**2
    )
    gain += (2 / (n - 1) + 1 / (n - 1) ** 2) * squares
    gain[counts < 2] = 0
    return np.add.reduceat(gain, offsets) / n


def select(parts, values, bins, alpha, smoothing, limit, workers):
    """Keep only combinations beating both parents and the global prior."""
    cols = parts.cols
    n = len(values)
    empty = (), np.empty(0)
    if n < 3 or len(cols) < 2:
        return empty
    rows = (
        slice(None)
        if n <= _MAX_ROWS
        else np.random.default_rng(17).choice(n, _MAX_ROWS, replace=False)
    )
    target = values[rows].astype(float, copy=False)
    target = target - target.mean(axis=0)
    energy = np.sum(target**2) / len(target)
    if energy == 0:
        return empty
    # Reuse full-sample partitions in the fit only when screening did not sample rows.
    resolution = min(8, bins)
    if n <= _MAX_ROWS:
        parts.reuse = True

    def screen(start):
        block = []
        for j in range(start, min(start + 64, len(cols))):
            if n <= _MAX_ROWS:
                _, ids, counts = parts.get(j, resolution)
            else:
                _, ids, counts = partition(cols[j][rows], resolution, parts.binning)
            if 2 <= np.count_nonzero(counts) <= _MAX_LEVELS:
                block.append((j, ids, len(counts)))
        if not block:
            return []
        scores = _gain(
            np.stack([v[1] for v in block]), np.array([v[2] for v in block]), target, alpha
        )
        return [(score, *item) for score, item in zip(scores, block)]

    # Merge in input order and bound temporary memory even for very wide inputs.
    leaders: list = []
    width = 64 * min(workers.limit, 8) if n >= 8192 else 64
    for start in range(0, len(cols), width):
        starts = range(start, min(start + width, len(cols)), 64)
        blocks = workers.map(screen, starts, work=len(starts) * 64 * len(target))
        for block in blocks:
            leaders.extend(block)
        leaders.sort(key=lambda t: -t[0])
        del leaders[_MAX_COLUMNS:]
    if len(leaders) < 2:
        return empty
    leaders.sort(key=lambda t: t[1])
    strengths, names, columns, sizes = zip(*leaders)
    parent = np.asarray(strengths)
    codes = np.stack(columns)
    levels = np.asarray(sizes)
    pairs = np.asarray(list(combinations(range(len(leaders)), 2)))

    def gain(start):
        a, b = pairs[start : start + 32].T
        joint = codes[a] * levels[b, None] + codes[b]
        merit = _gain(joint, levels[a] * levels[b], target, smoothing)
        return merit - np.maximum(0, np.maximum(parent[a], parent[b]))

    scores = np.concatenate(
        workers.map(
            gain, range(0, len(pairs), 32), work=len(pairs) * len(target) if n >= 8192 else 0
        )
    )
    best = np.argsort(-scores, kind="stable")[:limit]
    best = best[scores[best] > 1e-12 * energy]
    return tuple((names[a], names[b]) for a, b in pairs[best]), scores[best]
