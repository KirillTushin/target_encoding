"""Ranking of right-censored observations with target encoding."""

from numbers import Integral, Real
from typing import NamedTuple, Optional

import numpy as np
from sklearn.base import BaseEstimator

from ._boost import infer, train
from ._interactions import column
from ._table import TableTags, remember, table


def _outcomes(y, n):
    if getattr(getattr(y, "dtype", None), "names", None):
        event, time = y.dtype.names
        y = np.column_stack((y[event], y[time]))
    y = np.asarray(y, dtype=float)
    if y.shape != (n, 2) or not np.isfinite(y).all():
        raise ValueError("Expected finite (event, time) pairs, one per sample.")
    events, times = y.T
    if not np.isin(events, [0, 1]).all() or np.any(times < 0):
        raise ValueError("Expected binary events and nonnegative times.")
    return events, times


def concordance_index(y, risk):
    """Harrell's C for high-is-early risk. A tied event precedes censoring."""
    risk = np.asarray(risk, dtype=float)
    if risk.ndim != 1 or not np.isfinite(risk).all():
        raise ValueError("Expected one finite risk per row.")
    events, times = _outcomes(y, len(risk))
    codes = np.unique(risk, return_inverse=True)[1].ravel() + 1
    tree = np.zeros(len(risk) + 1, dtype=np.int64)

    def prefix(i):
        count = 0
        while i:
            count += tree[i]
            i -= i & -i
        return count

    comparable = 0
    doubled = 0
    # Sweep backwards in time. Insert censors before evaluating tied events.
    order = np.lexsort((events, -times))
    edges = np.r_[
        0,
        np.flatnonzero((np.diff(times[order]) != 0) | (np.diff(events[order]) != 0)) + 1,
        len(times),
    ]
    for left, right in zip(edges[:-1], edges[1:]):
        block = order[left:right]
        if len(block) and events[block[0]]:
            comparable += len(block) * int(left)
            for i in codes[block]:
                doubled += prefix(i - 1) + prefix(i)
        for i in codes[block]:
            while i < len(tree):
                tree[i] += 1
                i += i & -i
    if not comparable:
        raise ValueError("No comparable pairs.")
    return float(doubled / (2 * comparable))


class _RiskStep(NamedTuple):
    """Freeze both the aggregation weights and training offset for inference."""

    columns: tuple
    weights: Optional[np.ndarray]
    scale: float
    offset: float

    def apply(self, cols):
        values = np.stack(
            [v[spec.indices(column(cols, j, spec)), 0] for j, spec, v in self.columns]
        )
        score = np.average(values, axis=0, weights=self.weights)
        return (self.scale * (score - self.offset))[:, None]


def _risk_aggregation(model):
    if model.selection not in ("spread", "stable"):
        raise ValueError("selection must be spread or stable.")
    if model.weighting not in ("uniform", "spread"):
        raise ValueError("weighting must be uniform or spread.")
    if not isinstance(model.center, (bool, np.bool_)):
        raise ValueError("center must be a boolean.")
    if model.random_state is not None and (
        not isinstance(model.random_state, Integral) or model.random_state < 0
    ):
        raise ValueError("random_state must be a nonnegative integer or None.")
    if model.selection == "spread" and model.weighting == "uniform" and not model.center:
        return None
    rng = np.random.default_rng(None if model.random_state is None else int(model.random_state))

    def aggregate(candidates, workers):
        # Each step uses the same rows for all columns. Never sample at prediction time.
        n = len(candidates[0][-1])
        samples: list = [slice(None)]
        if model.selection == "stable":
            samples = [rng.choice(n, max(1, n // 2), replace=False) for _ in range(3)]
        # Work in blocks to avoid materializing a dense n_rows x n_features table.
        width = max(1, (8 * 1024**2) // (n * 8))

        def measure(start):
            block = candidates[start : start + width]
            values = np.column_stack([v[ids, 0] for _, _, v, ids in block])
            return np.minimum.reduce([values[rows].std(axis=0) for rows in samples])

        starts = range(0, len(candidates), width)
        if len(starts) == 1:
            spread = measure(0)
        else:
            spread = np.concatenate(workers.map(measure, starts, work=n * len(candidates)))
        order = np.argsort(-spread, kind="stable")[: model.used_features]
        weights = spread[order] + 1e-12 if model.weighting == "spread" else None
        keep = tuple(candidates[k][:3] for k in order)
        selected = np.stack([candidates[k][2][candidates[k][3], 0] for k in order])
        score = np.average(selected, axis=0, weights=weights)
        offset = float(score.mean()) if model.center else 0.0
        step = _RiskStep(keep, weights, model.learning_rate, offset)
        return step, (step.scale * (score - offset))[:, None]

    return aggregate


class SurvivalRanker(TableTags, BaseEstimator):
    """Estimate a relative risk score for right-censored observations.

    y contains (event, time) pairs or a two-field structured array in that
    order. Event is 1 for an observed failure and 0 for censoring. Higher
    predict values indicate earlier events. No survival times or calibrated
    probabilities are returned. The default fits martingale residuals.
    With objective='hazard', max_delta limits the absolute log ratio of
    observed to expected events. None disables that limit. The residual
    objective ignores max_delta. selection='stable' ranks columns by the
    minimum update standard deviation across three random half-samples
    per step. Set random_state to an integer for repeatable sampling.
    weighting='spread' weights selected updates by their ranking scores.
    center=True subtracts the mean training update at each step.

    interactions=None keeps individual columns. Use "pairwise" for all
    pairs or a sequence of groups of names or zero-based column indices
    to add joint categories or bins. "auto" screens up to 24 inputs and keeps
    up to max_interactions pairs (default 1). interaction_alpha overrides
    smoothing of joint tables. It defaults to max(alpha, 20) in auto mode
    and alpha otherwise. interactions_ stores resolved indices and
    interaction_scores_ contains estimated gains for automatic pairs.

    n_jobs limits worker threads. None follows the joblib context (one
    by default), -1 allows all available CPUs. Small tasks run serially.
    """

    def __init__(
        self,
        alpha=10,
        max_bins=4,
        used_features=25,
        binning="quantile",
        *,
        n_iter=1,
        learning_rate=1.0,
        objective="residual",
        selection="spread",
        weighting="uniform",
        max_delta=0.5,
        center=False,
        random_state=None,
        interactions=None,
        max_interactions=1,
        interaction_alpha=None,
        n_jobs=None,
    ):
        self.alpha = alpha
        self.max_bins = max_bins
        self.used_features = used_features
        self.binning = binning
        self.n_iter = n_iter
        self.learning_rate = learning_rate
        self.objective = objective
        self.selection = selection
        self.weighting = weighting
        self.max_delta = max_delta
        self.center = center
        self.random_state = random_state
        self.interactions = interactions
        self.max_interactions = max_interactions
        self.interaction_alpha = interaction_alpha
        self.n_jobs = n_jobs

    def fit(self, X, y):
        """Compute expected events with Breslow handling of tied times."""
        cols, names = table(X)
        events, times = _outcomes(y, len(cols[0]))
        if self.objective not in ("residual", "hazard"):
            raise ValueError("objective must be residual or hazard.")
        if self.max_delta is not None and (
            not isinstance(self.max_delta, Real)
            or not np.isfinite(float(self.max_delta))
            or self.max_delta <= 0
        ):
            raise ValueError("max_delta must be positive and finite or None.")
        if not events.any():
            raise ValueError("Training requires at least one event.")
        day = np.unique(times, return_inverse=True)[1].ravel()
        deaths = np.bincount(day, weights=events)

        def objective(raw):
            risk = np.exp(np.clip(raw[:, 0], -20, 20))
            at_risk = np.bincount(day, weights=risk)[::-1].cumsum()[::-1]
            expected = risk * np.cumsum(deaths / at_risk)[day]
            if self.objective == "residual":
                return (events - expected)[:, None], lambda means: means

            def correction(means):
                log = np.log(np.maximum(means, 1e-12))
                delta = log[:, :1] - log[:, 1:]
                if self.max_delta is None:
                    return delta
                return np.clip(delta, -self.max_delta, self.max_delta)

            return np.column_stack((events, expected)), correction

        initial = None
        if isinstance(self.interactions, str) and self.interactions == "auto":
            counts = np.bincount(day)[::-1].cumsum()[::-1]
            initial = (events - np.cumsum(deaths / counts)[day])[:, None]
        self.steps_ = train(
            self,
            cols,
            [0.0],
            objective,
            names=names,
            selection_target=initial,
            aggregate=_risk_aggregation(self),
        )
        remember(self, cols, names)
        return self

    def predict(self, X):
        """Return relative risk in input row order."""
        cols, _ = table(X, self)
        return infer(cols, [0.0], self.steps_, getattr(self, "n_jobs", None))[:, 0]

    def score(self, X, y):
        """Evaluate Harrell's concordance index."""
        return concordance_index(y, self.predict(X))
