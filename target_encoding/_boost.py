"""Fit additive steps over smoothed group statistics without external predictors."""

from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import KFold

from ._columns import statistics
from ._interactions import Partitions, column, resolve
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


def _held_out_merit(cols, values, model, bins, groups, smoothing):
    """Estimate utility for selection inside the training set only."""
    skills = np.zeros(len(cols) + len(groups))
    for tr, va in KFold(3, shuffle=True, random_state=17).split(values):
        prior = values[tr].mean(axis=0)
        parts = Partitions(tuple(x[tr] for x in cols), groups, model.binning)
        test = tuple(x[va] for x in cols)
        for j in range(len(skills)):
            spec, ids, counts = parts.get(j, bins)
            alpha = model.alpha if j < len(cols) else smoothing
            means = statistics(ids, counts, values[tr], alpha, prior)
            delta = means[spec.indices(column(test, j, spec))] - prior
            skills[j] += np.sum(delta * (2 * (values[va] - prior) - delta))
    return skills


def train(
    model,
    cols,
    start,
    objective,
    *,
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
    if auto:
        groups, gains = select(
            cols,
            selection_target,
            max(schedule),
            model.binning,
            model.alpha,
            smoothing,
            model.max_interactions,
        )
    else:
        groups = resolve(model.interactions, len(cols), names)
        gains = np.empty(0)
    parts = Partitions(cols, groups, model.binning, reuse=model.n_iter > len(schedule))
    shortlist = np.arange(len(cols) + len(groups))
    if selection == "validation":
        merit = _held_out_merit(cols, selection_target, model, schedule[0], groups, smoothing)
        shortlist = np.argsort(-merit, kind="stable")[: model.used_features]
    for i in range(model.n_iter):
        bins = schedule[i % len(schedule)]
        targets, update = objective(raw)
        candidates = []
        scores = []
        prior = targets.mean(axis=0)
        for j in shortlist:
            spec, ids, counts = parts.get(j, bins)
            alpha = model.alpha if j < len(cols) else smoothing
            means = statistics(ids, counts, targets, alpha, prior)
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
    model.interactions_ = groups
    model.interaction_scores_ = gains
    return steps


def infer(cols, start, steps):
    raw = np.tile(start, (len(cols[0]), 1))
    for step in steps:
        raw += step.apply(cols)
    return raw
