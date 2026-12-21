"""Fit additive steps over smoothed group statistics without external predictors."""

from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import KFold

from ._columns import partition, statistics
from ._table import validate_bins


class Step(NamedTuple):
    columns: tuple
    scale: float

    def apply(self, cols):
        result = np.zeros((len(cols[0]), self.columns[0][2].shape[1]))
        for j, spec, values in self.columns:
            result += values[spec.indices(cols[j])]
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


def _held_out_merit(cols, values, model, bins):
    """Estimate utility for selection inside the training set only."""
    skills = np.zeros(len(cols))
    for tr, va in KFold(3, shuffle=True, random_state=17).split(values):
        prior = values[tr].mean(axis=0)
        for j, x in enumerate(cols):
            spec, ids, counts = partition(x[tr], bins, model.binning)
            means = statistics(ids, counts, values[tr], model.alpha)
            delta = means[spec.indices(x[va])] - prior
            skills[j] += np.sum(delta * (2 * (values[va] - prior) - delta))
    return skills


def train(
    model,
    cols,
    start,
    objective,
    *,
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
    cache: dict = {}
    # Reuse small partitions between steps without keeping training rows in the model.
    budget = 128 * 1024**2
    shortlist = np.arange(len(cols))
    if selection == "validation":
        merit = _held_out_merit(cols, selection_target, model, schedule[0])
        shortlist = np.argsort(-merit, kind="stable")[: model.used_features]
    for i in range(model.n_iter):
        bins = schedule[i % len(schedule)]
        targets, update = objective(raw)
        candidates = []
        scores = []
        for j in shortlist:
            key = (j, bins)
            group = cache.get(key)
            if group is None:
                group = partition(cols[j], bins, model.binning)
                if model.n_iter > len(schedule):
                    spec, ids, counts = group
                    if spec.mapping is None and len(counts) <= 256:
                        ids = ids.astype(np.uint8)
                    group = (spec, ids, counts)
                    size = ids.nbytes + counts.nbytes + spec.keys.nbytes
                    if spec.mapping is None and size <= budget:
                        cache[key] = group
                        budget -= size
            spec, ids, counts = group
            means = statistics(ids, counts, targets, model.alpha)
            values = update(means)
            candidates.append((j, spec, values, ids))
            if aggregate is None:
                weights = counts[:, None] / n
                variance = (weights * (values - (weights * values).sum(axis=0)) ** 2).sum()
                scores.append(variance)
        if aggregate is not None:
            step, increment = aggregate(candidates)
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
    return steps


def infer(cols, start, steps):
    raw = np.tile(start, (len(cols[0]), 1))
    for step in steps:
        raw += step.apply(cols)
    return raw
