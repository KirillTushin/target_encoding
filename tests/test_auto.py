"""Model selection uses just the current training rows, including inside fit_transform."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold

from target_encoding import TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor
from target_encoding.survival import SurvivalRanker

X = pd.DataFrame({"a": [0, 0, 1, 1] * 50, "b": ["x", "y", "x", "y"] * 50, "c": [2] * 200})
Y = np.tile([0, 1, 1, 0], 50)


@pytest.mark.parametrize("cls", [TargetEncodingClassifier, TargetEncodingRegressor, SurvivalRanker])
def test_auto_finds_joint_signal_with_no_marginal_signal(cls):
    target = np.c_[np.ones(len(Y)), 2 - Y] if cls is SurvivalRanker else Y
    m = clone(cls(interactions="auto", max_interactions=1, used_features=1, n_iter=2)).fit(
        X, target
    )
    assert m.interactions_ == ((0, 1),)
    assert m.interaction_scores_.shape == (1,) and m.interaction_scores_[0] > 0
    assert min(m.predict(X)[Y == 1]) > max(m.predict(X)[Y == 0])
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(m)).predict(X.iloc[:5]), m.predict(X)[:5]
    )
    m.set_params(interactions=None).fit(X, target)
    assert not m.interactions_ and not len(m.interaction_scores_)


def test_encoder_rank_slots_fixed_across_folds():
    x = X.copy()
    x["c"] = np.arange(len(Y)) // 4 % 2
    cv = KFold(2)
    y = Y.copy()
    y[:100] = (x.a[:100] ^ x.c[:100]).to_numpy()
    enc = TargetEncoder(
        interactions="auto", max_interactions=2, split=cv, alpha=0, interaction_alpha=0
    )
    out = enc.fit_transform(x, y)
    assert list(enc.get_feature_names_out()) == ["a", "b", "c", "interaction_1", "interaction_2"]
    for tr, va in cv.split(x):
        m = clone(enc).fit(x.iloc[tr], y[tr])
        np.testing.assert_array_equal(m.transform(x.iloc[va]), out[va])
        assert m.interactions_ == (((0, 1),) if tr[0] else ((0, 2),))
        changed = y.copy()
        changed[va] = 1 - changed[va]
        np.testing.assert_array_equal(clone(enc).fit_transform(x, changed)[va], out[va])
    np.testing.assert_array_equal(out[:, -1], 0.5)


def test_auto_never_forces_a_pair_or_learns_ids():
    x = X.assign(id=np.arange(len(Y)).astype(str))
    e = TargetEncoder(interactions="auto", max_interactions=2).fit(x, np.ones(len(x)))
    assert e.interactions_ == ()
    assert e.transform(x).shape == (len(x), 6)
    np.testing.assert_array_equal(e.transform(x), 1)
    assert e.fit(x[["id", "c"]], Y).interactions_ == ()
    assert e.fit(x[["a"]], Y).transform(x[["a"]]).shape == (len(Y), 1)


@pytest.mark.parametrize(
    "kw",
    [
        dict(max_interactions=0),
        dict(max_interactions=True),
        dict(max_interactions=1.5),
        dict(interaction_alpha=-1),
        dict(interaction_alpha=np.nan),
    ],
)
def test_bad_options(kw):
    for model in [TargetEncoder, TargetEncodingClassifier]:
        with pytest.raises(ValueError, match="interaction"):
            model(interactions="auto", **kw).fit(X, Y)


@pytest.mark.parametrize("alpha", [0, 0.5, 20])
def test_gain_matches_literal_leave_one_out(alpha):
    from target_encoding._selection import _gain

    ids = np.array([[0, 1, 1, 1, 3, 3], [2, 1, 1, 1, 0, 1]])
    y = np.arange(12.0).reshape(6, 2) ** 2
    expected = []
    for group in ids:
        diff = []
        for i in range(len(y)):
            train = np.arange(len(y)) != i
            prior = y[train].mean(axis=0)
            local = y[train & (group == group[i])]
            pred = (
                (local.sum(axis=0) + alpha * prior) / (len(local) + alpha) if len(local) else prior
            )
            diff.append(np.sum((y[i] - prior) ** 2 - (y[i] - pred) ** 2))
        expected.append(np.mean(diff))
    np.testing.assert_allclose(_gain(ids, np.array([4, 3]), y - y.mean(axis=0), alpha), expected)


def test_multiclass_rank_slots_and_validation_selection():
    x = np.arange(300).reshape(-1, 1)
    x = np.c_[x % 3, x // 3 % 3, x // 9 % 2]
    y = (x[:, 0] + x[:, 1]) % 3
    enc = TargetEncoder(interactions="auto", max_interactions=2, target_type="multiclass", split=3)
    result = enc.fit_transform(x, y)
    assert result.shape == (300, 15)
    np.testing.assert_allclose(result.reshape(-1, 3).sum(axis=1), 1)
    assert enc.get_feature_names_out()[-1] == "interaction_2_2"
    model = TargetEncodingClassifier(
        interactions="auto", selection="validation", n_iter=1, used_features=1
    )
    assert model.fit(x, y).score(x, y) == 1
    assert model.interactions_ == ((0, 1),)


def test_large_input_and_separate_smoothing():
    rng = np.random.default_rng(42)
    x = rng.integers(0, 2, size=(4250, 70))
    y = (x[:, 0] + x[:, 1] + (x[:, 0] ^ x[:, 1])).astype(float)
    reg = TargetEncodingRegressor(interactions="auto", n_iter=2, max_interactions=4)
    m = clone(reg).fit(x, y)
    assert 0 < len(m.interactions_) <= 4
    np.testing.assert_array_equal(m.predict(x[:20]), clone(reg).fit(x, y).predict(x[:20]))
    a = TargetEncoder(alpha=0, interactions=[(0, 1)], interaction_alpha=50).fit(X, Y).transform(X)
    b = TargetEncoder(alpha=0, interactions=[(0, 1)]).fit(X, Y).transform(X)
    np.testing.assert_allclose(a[:, :2], b[:, :2])
    np.testing.assert_allclose(a[:, -1], (Y + 0.5) / 2)
    assert a[:, -1].std() < b[:, -1].std()
