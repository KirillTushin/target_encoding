"""Crossed bins are separate features, with all fitting confined to training rows."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold

from target_encoding import TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor
from target_encoding.survival import SurvivalRanker

X = pd.DataFrame({"city": ["a", "a", "b", "b"] * 8, "age": [10, 70, 10, 70] * 8})
Y = np.tile([0, 1, 1, 0], 8)


def test_xor_is_one_extra_column_and_unseen_pairs_use_prior():
    enc = TargetEncoder(interactions=[("city", "age")], alpha=0, split=4)
    out = clone(enc).fit_transform(X, Y)
    np.testing.assert_array_equal(out[:, 2], Y)
    enc.fit(X, Y)
    np.testing.assert_allclose(enc.transform(X)[:, :2], 0.5)
    assert list(enc.get_feature_names_out()) == ["city", "age", "city & age"]
    assert enc.n_features_in_ == 2 and enc.interactions_ == ((0, 1),)
    enc.fit(X.iloc[:3], Y[:3])
    query = pd.DataFrame({"city": ["b", "z", "a"], "age": [70, 10, 80]})
    np.testing.assert_allclose(enc.transform(query)[:, 2], 2 / 3)


def test_fold_local_bins_and_missing_levels():
    x = pd.DataFrame({"v": np.arange(12.0), "k": ["a", "b", None] * 4, "w": list("AB" * 6)})
    cv = KFold(3)
    enc = TargetEncoder(max_bins=2, split=cv, alpha=0, interactions=[(0, 1, 2)])
    y = np.arange(12.0) ** 2
    out = enc.fit_transform(x, y)
    for a, b in cv.split(x):
        expected = clone(enc).fit(x.iloc[a], y[a]).transform(x.iloc[b])
        np.testing.assert_allclose(out[b], expected)
        mutated = y.copy()
        mutated[b] += 1000
        np.testing.assert_allclose(clone(enc).fit_transform(x, mutated)[b], out[b])
    assert enc.transform(x.iloc[[2]])[0, -1] == y[2]
    assert enc.transform(x.assign(v=1.5).iloc[[2]])[0, -1] == y[2]


def test_many_categories_store_only_observed_pairs():
    x = np.array([[str(i), str(i + 1)] for i in range(5000)], dtype=object)
    enc = TargetEncoder(interactions="pairwise", alpha=0).fit(x, np.arange(len(x)))
    np.testing.assert_allclose(enc.transform(x)[:, -1], np.arange(len(x)))
    assert enc.transform([["1", "3"]])[0, -1] == 2499.5
    assert len(enc._encodings[-1].values) == 5001


@pytest.mark.parametrize("selection", ["spread", "validation"])
@pytest.mark.parametrize("estimator", [TargetEncodingClassifier, TargetEncodingRegressor])
def test_predictors_can_select_interaction_alone(estimator, selection):
    model = estimator(
        n_iter=1,
        learning_rate=1.0,
        used_features=1,
        alpha=0,
        selection=selection,
        interactions="pairwise",
    )
    clone(model).fit(X, Y)
    model.fit(X, Y)
    np.testing.assert_array_equal(model.selected_features_, [2])
    np.testing.assert_array_equal(model.predict(X), Y)
    assert model.interactions_ == ((0, 1),)


@pytest.mark.parametrize("selection", ["spread", "stable"])
def test_ranker_uses_pairs_at_each_resolution(selection):
    target = np.c_[np.ones(len(Y)), 2 - Y]
    model = SurvivalRanker(
        n_iter=4,
        max_bins=(2, 4),
        objective="hazard",
        selection=selection,
        used_features=1,
        interactions=[(0, 1)],
        random_state=10,
    )
    fitted = clone(model).fit(X, target)
    assert fitted.score(X, target) == 1
    assert fitted.interactions_ == ((0, 1),)
    saved = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_allclose(saved.predict(X.iloc[:3]), fitted.predict(X)[:3])
    assert fitted.set_params(interactions=None).fit(X, target).score(X, target) == 0.5
    assert fitted.interactions_ == ()


def test_multiclass_all_pairs_and_column_order():
    x = X.assign(z=np.arange(len(Y)) % 3)
    enc = TargetEncoder(interactions="pairwise", target_type="multiclass", split=4)
    out = enc.fit_transform(x, x.z)
    assert out.shape == (32, 18)
    assert enc.get_feature_names_out()[9] == "city & age_0"
    np.testing.assert_allclose(out.reshape(32, 6, 3).sum(axis=2), 1)
    with pytest.raises(ValueError, match="order"):
        enc.transform(x.iloc[:, ::-1])


@pytest.mark.parametrize(
    "bad",
    [
        True,
        2,
        "all",
        ["city"],
        [(0,)],
        [(0, 0)],
        [(1, 0), (0, 1)],
        [(-1, 0)],
        [(0, 2)],
        [(True, 1)],
        [("city", "other")],
    ],
)
def test_invalid_specs(bad):
    with pytest.raises(ValueError, match="interactions"):
        TargetEncoder(interactions=bad).fit(X, Y)


def test_integer_category_labels_are_never_cut_into_intervals():
    x = pd.DataFrame({"region": pd.Categorical([1, 2, 3, 4]), "segment": ["a"] * 4})
    y = np.arange(4.0)
    enc = TargetEncoder(interactions="pairwise", alpha=0, max_bins=2).fit(x, y)
    np.testing.assert_array_equal(enc.transform(x)[:, [0, 2]], np.c_[y, y])


def test_pair_ids_do_not_overflow_byte_cache():
    x = np.indices((30, 30)).reshape(2, -1).T
    y = np.arange(len(x), dtype=float)
    enc = TargetEncoder(interactions="pairwise", max_bins=35, alpha=0).fit(x, y)
    np.testing.assert_array_equal(enc.transform(x)[:, -1], y)
