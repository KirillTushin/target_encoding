"""Ranking of right-censored observations with target encoding."""

import numpy as np
from sklearn.base import BaseEstimator

from ._boost import infer, train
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


class SurvivalRanker(TableTags, BaseEstimator):
    """Estimate a relative risk score for right-censored observations.

    y contains (event, time) pairs or a two-field structured array in that
    order. Event is 1 for an observed failure and 0 for censoring. Higher
    predict values indicate earlier events. No survival times or calibrated
    probabilities are returned. The default fits martingale residuals.
    Use objective='hazard' for bounded log observed/expected corrections.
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
    ):
        self.alpha = alpha
        self.max_bins = max_bins
        self.used_features = used_features
        self.binning = binning
        self.n_iter = n_iter
        self.learning_rate = learning_rate
        self.objective = objective

    def fit(self, X, y):
        """Compute expected events with Breslow handling of tied times."""
        cols, names = table(X)
        events, times = _outcomes(y, len(cols[0]))
        if self.objective not in ("residual", "hazard"):
            raise ValueError("objective must be residual or hazard.")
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
                return np.clip(log[:, :1] - log[:, 1:], -0.5, 0.5)

            return np.column_stack((events, expected)), correction

        self.steps_ = train(self, cols, [0.0], objective)
        remember(self, cols, names)
        return self

    def predict(self, X):
        """Return relative risk in input row order."""
        cols, _ = table(X, self)
        return infer(cols, [0.0], self.steps_)[:, 0]

    def score(self, X, y):
        """Evaluate Harrell's concordance index."""
        return concordance_index(y, self.predict(X))
