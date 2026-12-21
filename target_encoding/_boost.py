"""Fit additive steps over smoothed group statistics without external predictors."""

from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import KFold

from ._columns import statistics
from ._interactions import Partitions, column, resolve
from ._parallel import Workers
from ._selection import select, settings
from ._table import validate_bins


class Step(NamedTuple):
    columns: tuple
    scale: float

    def apply(self, cols):
        result = np.zeros((len(cols[0]), self.columns[0][2].shape[1]))
        for j, spec, values in self.columns:
            result += values[spec.indices(column(cols, j, spec))]
        return result * self.scale


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def validate(model):
    for name in ("n_iter", "used_features"):
        v = getattr(model, name)
        if not isinstance(v, Integral) or v < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if (
        not isinstance(model.learning_rate, Real)
        or not np.isfinite(float(model.learning_rate))
        or model.learning_rate <= 0
    ):
        raise ValueError("learning_rate must be finite and positive.")
    schedule = model.max_bins if isinstance(model.max_bins, tuple) else (model.max_bins,)
    if not schedule:
        raise ValueError("Empty max_bins schedule.")
    for size in schedule:
        validate_bins(model.alpha, size, model.binning)
    return schedule


def _held_out_merit(cols, values, model, bins, groups, smoothing, workers):
    """Estimate utility for selection inside the training set only."""

    def evaluate(split):
        tr, va = split
        labels = values[tr]
        prior = labels.mean(axis=0)
        error = values[va] - prior
        parts = Partitions(tuple(x[tr] for x in cols), groups, model.binning)
        test = tuple(x[va] for x in cols)
        skills = np.empty(len(cols) + len(groups))
        for j in range(len(skills)):
            spec, ids, counts = parts.get(j, bins)
            alpha = model.alpha if j < len(cols) else smoothing
            means = statistics(ids, counts, labels, alpha, prior)
            delta = means[spec.indices(column(test, j, spec))] - prior
            skills[j] = np.sum(delta * (2 * error - delta))
        return skills

    folds = list(KFold(3, shuffle=True, random_state=17).split(values))
    return np.sum(workers.map(evaluate, folds, work=len(values) * len(cols) * 3), axis=0)


def _updates(parts, indices, bins, targets, prior, alpha, update):
    """Use one histogram for several small tables, with disjoint ranges of codes."""
    groups = [parts.get(j, bins) for j in indices]
    if len(groups) == 1:
        spec, ids, counts = groups[0]
        values = update(statistics(ids, counts, targets, alpha, prior))
        return [(indices[0], spec, values, ids, counts)]
    offsets = np.cumsum([0] + [len(group[2]) for group in groups])
    codes = np.empty((len(groups), len(targets)), dtype=np.intp)
    for i, (_, ids, _) in enumerate(groups):
        np.add(ids, offsets[i], out=codes[i], dtype=np.intp)
    counts = np.concatenate([g[2] for g in groups])
    means = statistics(codes.ravel(), counts, np.tile(targets, (len(groups), 1)), alpha, prior)
    values = update(means)
    # Copy each small slice so a retained table never pins its entire block.
    return [
        (indices[i], spec, values[offsets[i] : offsets[i + 1]].copy(), ids, sizes)
        for i, (spec, ids, sizes) in enumerate(groups)
    ]


def _batches(indices, width, rows, outputs):
    # Avoid tiling large targets. Keep the two smoothing strengths separate.
    size = min(64, max(1, 65536 // (rows * max(1, outputs))))
    boundaries = np.flatnonzero(np.diff(indices < width)) + 1
    for part in np.split(indices, boundaries):
        for i in range(0, len(part), size):
            yield part[i : i + size]


def train(model, cols, start, objective, **kwargs):
    with Workers(model.n_jobs) as workers:
        return _train(model, cols, start, objective, workers=workers, **kwargs)


def _train(
    model,
    cols,
    start,
    objective,
    *,
    workers,
    names=None,
    selection="spread",
    selection_target=None,
    probability_mean=False,
    aggregate=None,
):
    """An objective provides working targets and a map from means to updates."""
    schedule = validate(model)
    if selection not in ("spread", "validation"):
        raise ValueError("selection must be spread or validation.")
    n = len(cols[0])
    raw = np.tile(start, (n, 1))
    steps = []
    auto, smoothing = settings(model, model.alpha)
    parts = Partitions(cols, (), model.binning, reuse=model.n_iter > len(schedule))
    if auto:
        groups, gains = select(
            parts,
            selection_target,
            max(schedule),
            model.alpha,
            smoothing,
            model.max_interactions,
            workers,
        )
    else:
        groups = resolve(model.interactions, len(cols), names)
        gains = np.empty(0)
    parts.groups = groups
    shortlist = np.arange(len(cols) + len(groups))
    if selection == "validation":
        merit = _held_out_merit(
            cols, selection_target, model, schedule[0], groups, smoothing, workers
        )
        shortlist = np.argsort(-merit, kind="stable")[: model.used_features]
    for i in range(model.n_iter):
        bins = schedule[i % len(schedule)]
        targets, update = objective(raw)
        candidates = []
        scores = []
        prior = targets.mean(axis=0)

        def evaluate(indices, bins=bins, targets=targets, prior=prior, update=update):
            alpha = model.alpha if indices[0] < len(cols) else smoothing
            return _updates(parts, indices, bins, targets, prior, alpha, update)

        blocks = list(_batches(shortlist, len(cols), n, targets.shape[1]))
        updates = workers.map(evaluate, blocks, work=n * len(shortlist) if n >= 8192 else 0)
        for block in updates:
            for j, spec, values, ids, counts in block:
                candidates.append((j, spec, values, ids))
                if aggregate is None:
                    weights = counts[:, None] / n
                    variance = (weights * (values - (weights * values).sum(axis=0)) ** 2).sum()
                    scores.append(variance)
        if aggregate is not None:
            step, increment = aggregate(candidates, workers)
            steps.append(step)
            raw += increment
            continue
        order = np.argsort(-np.asarray(scores), kind="stable")[: model.used_features]
        scale = (1.0 if probability_mean else model.learning_rate) / len(order)
        keep = tuple(candidates[k][:3] for k in order)
        steps.append(Step(keep, scale))
        if i + 1 < model.n_iter:
            for k in order:
                _, _, values, ids = candidates[k]
                raw += scale * values[ids]
    model.interactions_ = groups
    model.interaction_scores_ = gains
    return steps


def infer(cols, start, steps, n_jobs):
    """Predict independent row blocks, preserving the sum order within each row."""

    def predict(block):
        raw = np.tile(start, (len(block[0]), 1))
        for step in steps:
            raw += step.apply(block)
        return raw

    n = len(cols[0])
    with Workers(n_jobs) as workers:
        work = n * sum(len(step.columns) for step in steps)
        count = workers.count(max(1, n // 8192), work)
        if count <= 1:
            return predict(cols)
        chunks = [
            tuple(x[n * i // count : n * (i + 1) // count] for x in cols) for i in range(count)
        ]
        return np.concatenate(workers.map(predict, chunks, work=work))
