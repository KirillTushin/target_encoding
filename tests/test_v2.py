"""Public behavior of the redesign, including independent reference calculations."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context, get_config
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from target_encoding import (
    TargetEncoder,
    TargetEncoderClassifier,
    TargetEncoderRegressor,
    TargetEncodingClassifier,
    TargetEncodingRegressor,
)
from target_encoding.survival import SurvivalRanker, concordance_index


@pytest.mark.skipif("transform_output" not in get_config(), reason="Requires scikit-learn 1.2+")
@pytest.mark.parametrize("cls", [TargetEncoderClassifier, TargetEncoderRegressor])
def test_legacy_predictors_with_pandas_output(cls):
    x = pd.DataFrame({"constant": [0] * 4, "signal": [0, 0, 1, 1]})
    with config_context(transform_output="pandas"):
        model = cls(used_features=1, alpha=0).fit(x, x["signal"])
        np.testing.assert_array_equal(model.predict(x), x["signal"])
        np.testing.assert_array_equal(model.selected_features_, [1])


def test_one_step_regression_uses_the_learning_rate():
    x = [[0], [0], [1], [1]]
    y = [0, 0, 10, 10]
    model = TargetEncodingRegressor(n_iter=1, alpha=0)
    np.testing.assert_allclose(model.fit(x, y).predict([[0], [1]]), [2.5, 7.5])
    model.set_params(learning_rate=1.0)
    np.testing.assert_allclose(model.fit(x, y).predict([[0], [1]]), [0, 10])


def test_missing_unknown_and_integer_boundaries():
    X = pd.DataFrame(
        {
            "a": ["a", None, "a", "b", None],
            "b": [2.0, np.nan, 2.0, 4.0, np.nan],
            "c": pd.array([2, None, 2, 4, None], dtype="Int64"),
        }
    )
    enc = TargetEncoder(alpha=0).fit(X, [1, 3, 5, 7, 9])
    z = pd.DataFrame(
        {"a": [pd.NA, "a", "other"], "b": [np.nan, 2.0, 20.0], "c": [np.nan, 2.0, 20.0]}
    )
    np.testing.assert_array_equal(enc.transform(z), [[6] * 3, [3] * 3, [5] * 3])
    enc.fit([[np.nan], [np.nan]], [2, 4])
    np.testing.assert_array_equal(enc.transform([[np.nan], [1.0], [0.0]]), [[3.0]] * 3)


@pytest.mark.parametrize("kind", ["uniform", "quantile"])
def test_unoccupied_intervals_and_missing_have_prior(kind):
    enc = TargetEncoder(alpha=0, binning=kind, max_bins=3).fit(
        [[0.0], [1.0], [2.0], [100.0]], [1, 1, 1, 5]
    )
    assert enc.transform([[np.nan]])[0, 0] == 2
    if kind == "uniform":
        assert enc.transform([[50.0]])[0, 0] == 2


def test_cross_fit_masked_labels_and_rare_class():
    x = np.arange(36).reshape(12, 3)
    y = np.array(["cat", "rare", "cat", "dog"] + ["cat", "dog"] * 4)
    est = TargetEncoder(split=3, max_bins=2, binning="quantile")
    a = est.fit_transform(x, y)
    assert a.shape == (12, 9)
    assert list(est.classes_) == ["cat", "dog", "rare"]
    np.testing.assert_allclose(a.reshape(12, 3, 3).sum(2), 1)
    np.testing.assert_allclose(a[:4, 2::3], 0)
    assert list(est.get_feature_names_out())[:3] == ["x0_cat", "x0_dog", "x0_rare"]
    for _tr, va in KFold(3).split(x):
        changed = y.copy()
        changed[va] = np.roll(changed[va], 1)
        np.testing.assert_array_equal(est.fit_transform(x, changed)[va], a[va])
    assert est.fit_transform(x, np.arange(12)).shape == (12, 3)
    assert not hasattr(est, "classes_")


@pytest.mark.parametrize("cls", [TargetEncodingClassifier, TargetEncodingRegressor])
@pytest.mark.parametrize("selection", ["spread", "validation"])
def test_iterative_public_contract(cls, selection):
    x = np.tile([[0, 1], [1, 2], [2, 4]], (20, 1))
    y = np.array(["x", "z", "y"] * 20) if cls is TargetEncodingClassifier else x[:, 0] - 1.0
    est = cls(alpha=0, max_bins=(4, 8), n_iter=6, learning_rate=0.65, selection=selection)
    with pytest.raises(NotFittedError):
        est.predict(x)
    fitted = clone(est).fit(x, y)
    p = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(p.predict(x[:1]), p.predict(x)[:1])
    assert p.score(x, y) > 0.99
    if cls is TargetEncodingClassifier:
        np.testing.assert_allclose(p.predict_proba(x).sum(axis=1), 1)
        np.testing.assert_array_equal(p.classes_, ["x", "y", "z"])
    fitted.fit(x[:, :1], y)
    with pytest.raises(ValueError, match="expecting"):
        fitted.predict(x)


def test_classifier_and_encoder_pipeline():
    x = pd.DataFrame({"city": ["a", "b", "c"] * 30, "value": np.arange(90)})
    y = np.array(["A", "B", "C"] * 30)
    e = TargetEncoder(split=3)
    pipeline = make_pipeline(ColumnTransformer([("e", e, ["city"])]), LogisticRegression())
    search = GridSearchCV(
        pipeline, {"columntransformer__e__alpha": [1, 3]}, cv=3, error_score="raise"
    )
    assert search.fit(x, y).best_score_ == 1
    assert (
        GridSearchCV(TargetEncodingClassifier(), {"n_iter": [1, 4]}, cv=3, error_score="raise")
        .fit(x, y)
        .best_score_
        == 1
    )
    if hasattr(e, "set_output"):
        frame = e.set_output(transform="pandas").fit_transform(x.set_index("value"), y)
        assert list(frame.columns) == ["city_A", "city_B", "city_C"]
        assert frame.index.equals(pd.Index(x.value))


def test_event_time_and_ties_match_direct_pairs():
    rng = np.random.default_rng(42)
    for _ in range(10):
        y = np.column_stack([rng.integers(2, size=50), rng.integers(5, size=50)])
        risk = rng.integers(4, size=50)
        pairs = [
            (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
            for i, (ev, t) in enumerate(y)
            for j, (other, u) in enumerate(y)
            if ev and (t < u or (t == u and not other))
        ]
        assert concordance_index(y, risk) == np.mean(pairs)
    with pytest.raises(ValueError, match="comparable"):
        concordance_index([[1, 1], [1, 1]], [0, 0])
    with pytest.raises(ValueError, match="risk"):
        concordance_index([[1, 1]], [np.nan])


@pytest.mark.parametrize("objective", ["residual", "hazard"])
def test_censored_model_and_structured_target(objective):
    x = np.arange(100).reshape(-1, 1)
    y = np.column_stack((x[:, 0] % 4 != 0, x[:, 0] + 1))
    model = SurvivalRanker(n_iter=6, max_bins=(4, 2, 8), learning_rate=1.5, objective=objective)
    assert model.fit(x, y).score(x, y) > 0.9
    structured = np.rec.fromarrays([y[:, 0].astype(bool), y[:, 1]], names="event,time")
    other = clone(model).fit(x, structured)
    np.testing.assert_array_equal(other.predict(x[:4]), model.predict(x)[:4])


@pytest.mark.parametrize(
    "y", [[[0, 5], [0, 6]], [[1, 4], [2, 3]], [[1, -1], [0, 4]], [[0, np.nan], [1, 2]], [3, 4]]
)
def test_bad_event_outcomes(y):
    with pytest.raises(ValueError):
        SurvivalRanker().fit([[0], [1]], y)


@pytest.mark.parametrize(
    "params",
    [
        {"max_bins": ()},
        {"learning_rate": 0},
        {"selection": "random"},
        {"n_iter": 0},
        {"used_features": 0},
    ],
)
def test_bad_predictor_settings(params):
    with pytest.raises(ValueError):
        TargetEncodingRegressor(**params).fit([[1], [2]], [0, 1])


def test_errors_and_refit():
    for Y in ([1, 1], [0.3, 0.5]):
        with pytest.raises(ValueError):
            TargetEncodingClassifier().fit([[0], [1]], Y)
    with pytest.raises(ValueError):
        TargetEncoder(target_type="binary").fit([[0], [1], [2]], [0, 1, 2])
    with pytest.raises(ValueError):
        TargetEncoder(target_type="bad").fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        TargetEncoder(split=None).fit_transform([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        TargetEncoder().fit([[0], [1]], [np.nan, 1])
    with pytest.raises(ValueError):
        TargetEncoder().fit([[0], [np.inf]], [0, 1])
    with pytest.raises(ValueError):
        TargetEncoder().fit(pd.DataFrame([[2, 1]], columns=["a", "a"]), [0])
    with pytest.raises(ValueError):
        TargetEncoder().fit_transform([[1], [2]])
    with pytest.raises(ValueError):
        TargetEncoder().fit([[1 + 2j], [2]], [0, 1])
    with pytest.raises(ValueError):
        TargetEncoder().fit([[1], [2]], [0, 1j])
    with pytest.raises(TypeError):
        TargetEncoder().fit_transform([[1], [2]], [1, 2], extra=0)
    with pytest.raises(ValueError):
        SurvivalRanker(objective="wrong").fit([[0], [1]], [[1, 2], [0, 3]])
    e = TargetEncoder(target_type="binary").fit([[0], [0]], ["yes", "no"])
    np.testing.assert_array_equal(e.transform([[0]]), [[0.5]])


@pytest.mark.parametrize("kind", ["quantile", "uniform"])
def test_legacy_single_column_statistics_match_inference(kind):
    from target_encoding.utils import TargetStatistic

    x = np.arange(100, dtype=float)
    y = x % 7
    stat = TargetStatistic(alpha=3, max_bins=4, binning=kind)
    stat.fit(x, y)
    enc = TargetEncoder(alpha=3, max_bins=4, binning=kind).fit(x[:, None], y)
    expected = [stat.map_cat[i] for i in stat.discretize(x)]
    np.testing.assert_allclose(enc.transform(x[:, None]).ravel(), expected)
    stat.fit(x[:2], y[:2])
    with pytest.raises(ValueError, match="intervals"):
        stat.discretize(x)


@pytest.mark.parametrize(
    "kind,y,expected",
    [
        ("binary", [0, 1] * 6, (10, 30, "uniform", (3, 3))),
        ("continuous", list(range(12)), (10, 30, "quantile", (5,))),
        ("multiclass", [0, 1, 2] * 4, (5, 16, "quantile", (5,))),
        ("auto", ["blue", "red", "green"] * 4, (5, 16, "quantile", (5,))),
    ],
)
def test_per_task_encoder_defaults(kind, y, expected):
    x = np.arange(12)[:, None]
    enc = TargetEncoder(target_type=kind)
    a = enc.fit_transform(x, y)
    assert (enc.alpha_, enc.max_bins_, enc.binning_, enc.split_) == expected
    explicit = TargetEncoder(
        alpha=expected[0],
        max_bins=expected[1],
        binning=expected[2],
        split=expected[3],
        target_type=kind,
    )
    np.testing.assert_array_equal(a, explicit.fit_transform(x, y))
    np.testing.assert_array_equal(enc.transform(x), explicit.transform(x))


def test_default_steps_are_the_verified_settings():
    x = np.arange(42)[:, None]
    y = np.arange(42) % 3
    for cls, params in [
        (
            TargetEncodingClassifier,
            dict(max_bins=(4, 8, 16), n_iter=12, used_features=10, learning_rate=0.8),
        ),
        (
            TargetEncodingRegressor,
            dict(max_bins=(8, 16, 32), n_iter=24, used_features=3, learning_rate=0.5),
        ),
    ]:
        a = cls().fit(x, y)
        b = cls(**params, alpha=10, binning="quantile").fit(x, y)
        method = "predict_proba" if cls is TargetEncodingClassifier else "predict"
        np.testing.assert_array_equal(getattr(a, method)(x), getattr(b, method)(x))
    assert SurvivalRanker().objective == "residual" and SurvivalRanker().n_iter == 1


def test_categorical_lookup_keeps_missing_values_across_dtypes():
    enc = TargetEncoder(alpha=0).fit(np.array([[None], [1], [2]], dtype=object), [1, 2, 3])
    np.testing.assert_array_equal(enc.transform([[np.nan], [3.0]]), [[1.0], [2.0]])
    enc.fit([[1], [2]], [3, 4])
    np.testing.assert_array_equal(enc.transform(np.array([[1], [2]], dtype=object)), [[3.0], [4.0]])


def test_held_out_predictions_exclude_outer_labels_at_all_steps():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 5))
    y = np.arange(90) % 3
    splits = list(KFold(3).split(x))
    va = splits[0][1]
    modified = y.copy()
    modified[va] = (modified[va] + 1) % 3
    for count in (1, 2, 6):
        model = TargetEncodingClassifier(n_iter=count, selection="validation")
        first = cross_val_predict(model, x, y, cv=splits, method="predict_proba")
        second = cross_val_predict(model, x, modified, cv=splits, method="predict_proba")
        np.testing.assert_array_equal(first[va], second[va])
        # Ensure the perturbation actually changes fits that use these labels.
        assert not np.array_equal(first[splits[1][1]], second[splits[1][1]])
