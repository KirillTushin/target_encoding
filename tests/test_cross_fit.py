"""Regression cases for training encodings and pointwise prediction."""

import numpy as np
import pytest

from target_encoding import TargetEncoder


@pytest.mark.parametrize(
    "split, expected",
    [
        ((3,), [7.5, 7.5, 6, 6, 4.5, 4.5]),
        ((3, 2), [4, 2, 8, 4, 12, 6]),
    ],
)
def test_each_row_uses_only_its_training_fold(split, expected):
    # Each category is unseen in all other rows, so the prior reveals
    # exactly which training subset supplied this row's encoding.
    X = np.arange(6).reshape(-1, 1)
    y = np.array([2, 4, 4, 8, 6, 12])
    encoder = TargetEncoder(split=split)
    np.testing.assert_allclose(encoder.transform_train(X, y).ravel(), expected)
    np.testing.assert_allclose(encoder.transform_test(np.array([[100]])), [[6]])


def test_prediction_depends_only_on_the_input_row():
    from target_encoding import TargetEncoderClassifier, TargetEncoderRegressor

    X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    y = X[:, 0]
    for cls in (TargetEncoderRegressor, TargetEncoderClassifier):
        model = cls(used_features=1, alpha=0)
        model.fit(X, y)
        predict = getattr(model, "predict_proba", model.predict)
        for i in range(len(X)):
            np.testing.assert_array_equal(predict(X[i : i + 1]), predict(X)[i : i + 1])
        np.testing.assert_array_equal(model.predict(X), y)


def test_incomplete_cv_cannot_silently_leave_zeros():
    from sklearn.model_selection import TimeSeriesSplit

    encoder = TargetEncoder(split=(TimeSeriesSplit(2),))
    with pytest.raises(ValueError, match="exactly once"):
        encoder.transform_train(np.ones((9, 1)), np.arange(9))


def test_cloned_encoder_uses_held_out_values_in_pipeline():
    from sklearn.base import clone
    from sklearn.pipeline import make_pipeline

    X = np.arange(6).reshape(-1, 1)
    y = np.array([2, 4, 4, 8, 6, 12])
    pipeline = clone(make_pipeline(TargetEncoder(split=(3,), alpha=0)))
    np.testing.assert_allclose(pipeline.fit_transform(X, y).ravel(), [7.5, 7.5, 6, 6, 4.5, 4.5])
    np.testing.assert_allclose(pipeline.transform(X).ravel(), y)


def test_classifier_can_be_scored_and_reloaded_without_reselecting_columns():
    import pickle

    from sklearn.model_selection import GridSearchCV

    from target_encoding import TargetEncoderClassifier

    X = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (4, 1))
    y = X[:, 0]
    search = GridSearchCV(
        TargetEncoderClassifier(used_features=1),
        {"alpha": [0, 1]},
        cv=2,
        scoring="roc_auc",
        error_score="raise",
    )
    search.fit(X, y)
    assert search.best_score_ == 1
    restored = pickle.loads(pickle.dumps(search.best_estimator_))
    np.testing.assert_array_equal(restored.predict(X), y)


def test_quantile_bins_are_learned_once_and_handle_outliers():
    X = np.array([0, 1, 2, 1000]).reshape(-1, 1)
    y = np.array([0, 0, 1, 1])
    encoder = TargetEncoder(alpha=0, max_bins=2, binning="quantile").fit(X, y)
    np.testing.assert_array_equal(
        encoder.transform_test(np.array([[-10], [2], [2000]])), [[0], [1], [1]]
    )


def test_string_categories_are_not_numeric_intervals():
    X = np.array([["red"], ["green"], ["blue"], ["red"]])
    enc = TargetEncoder(alpha=0, max_bins=2).fit(X, np.array([1, 0, 0, 1]))
    np.testing.assert_array_equal(enc.transform([["red"], ["new"]]), [[1], [0.5]])


@pytest.mark.parametrize(
    "bad", [{"alpha": -1}, {"max_bins": 0}, {"used_features": 0}, {"binning": "other"}]
)
def test_invalid_parameters_cannot_generate_undefined_predictions(bad):
    from target_encoding import TargetEncoderRegressor

    with pytest.raises(ValueError):
        TargetEncoderRegressor(**bad).fit(np.ones((4, 1)), np.arange(4))


def test_explicit_split_cannot_use_its_validation_labels():
    folds = [(np.array([0, 1]), np.array([0])), (np.array([0]), np.array([1]))]
    encoder = TargetEncoder(split=(folds,))
    with pytest.raises(ValueError, match="overlap"):
        encoder.transform_train(np.array([[0], [1]]), np.array([1, 0]))
