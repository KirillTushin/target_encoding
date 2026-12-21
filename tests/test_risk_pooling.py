"""Independent checks for risk aggregation and train-only centering."""

import pickle

import numpy as np
import pytest
from sklearn.base import clone

from target_encoding.survival import SurvivalRanker


def sample():
    rng = np.random.default_rng(108)
    x = rng.integers(0, 3, size=(100, 8))
    time = rng.integers(1, 26, size=len(x))
    return x, np.c_[time % 3 != 0, time]


def direct_updates(x, y, alpha):
    event, time = y.T
    exposure = np.array(
        [sum(1 / np.sum(time >= day) for day in time[event == 1] if day <= end) for end in time]
    )
    values = np.empty_like(x, dtype=float)
    for j, column in enumerate(x.T):
        for key in np.unique(column):
            rows = column == key
            actual = event[rows].sum() + alpha * event.mean()
            expected = exposure[rows].sum() + alpha * exposure.mean()
            values[rows, j] = np.log(actual / expected)
    return values


@pytest.mark.parametrize("selection", ["spread", "stable"])
@pytest.mark.parametrize("weighting", ["uniform", "spread"])
@pytest.mark.parametrize("limit", [None, 0.1])
def test_one_step_risk(selection, weighting, limit):
    x, y = sample()
    ranker = SurvivalRanker(
        objective="hazard",
        selection=selection,
        weighting=weighting,
        alpha=3,
        used_features=3,
        center=True,
        learning_rate=1.5,
        max_delta=limit,
        random_state=71,
    ).fit(x, y)
    values = direct_updates(x, y, 3)
    assert np.abs(values).max() > 0.1
    if limit is not None:
        values = values.clip(-limit, limit)
    if selection == "stable":
        rng = np.random.default_rng(71)
        draws = [rng.choice(100, 50, replace=False) for _ in range(3)]
        spread = np.min([values[rows].std(axis=0) for rows in draws], axis=0)
    else:
        spread = values.std(axis=0)
    ids = np.argsort(-spread, kind="stable")[:3]
    weights = spread[ids] + 1e-12 if weighting == "spread" else np.ones(3)
    expected = values[:, ids] @ weights / weights.sum()
    np.testing.assert_allclose(ranker.predict(x), 1.5 * (expected - expected.mean()), atol=1e-12)


def test_stable_risk_is_reproducible_across_batches():
    x, y = sample()
    params = dict(
        n_iter=6,
        max_bins=(4, 2, 8),
        objective="hazard",
        random_state=401,
        max_delta=None,
        selection="stable",
        used_features=3,
        center=True,
    )
    model = SurvivalRanker(**params).fit(x[:75], y[:75])
    new = x[75:]
    risk = model.predict(new)
    np.testing.assert_array_equal(clone(model).fit(x[:75], y[:75]).predict(new), risk)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(new), risk)
    np.testing.assert_allclose([model.predict(row[None])[0] for row in new], risk, atol=1e-14)
    np.testing.assert_array_equal(model.predict(new[::-1])[::-1], risk)
    assert abs(model.predict(x[:75]).mean()) < 1e-12


def test_constant_updates_are_safe():
    x, y = sample()
    model = SurvivalRanker(weighting="spread", n_iter=2, center=True).fit(x * 0, y)
    np.testing.assert_allclose(model.predict(x * 0), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "name,bad",
    [
        ("selection", "invalid"),
        ("weighting", "invalid"),
        ("max_delta", 0),
        ("max_delta", np.inf),
        ("max_delta", "bad"),
        ("random_state", -1),
        ("random_state", 3.3),
        ("center", 1),
    ],
)
def test_bad_risk_settings(name, bad):
    with pytest.raises(ValueError, match=name):
        SurvivalRanker(**{name: bad}).fit(*sample())
