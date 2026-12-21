"""Regression cases for training encodings and pointwise prediction."""
import numpy as np
import pytest

from target_encoding import TargetEncoder


@pytest.mark.parametrize("split, expected", [
    ((3,), [7.5, 7.5, 6, 6, 4.5, 4.5]),
    ((3, 2), [4, 2, 8, 4, 12, 6]),
])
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
        predict = getattr(model, 'predict_proba', model.predict)
        for i in range(len(X)):
            np.testing.assert_array_equal(predict(X[i:i+1]), predict(X)[i:i+1])
        np.testing.assert_array_equal(model.predict(X), y)
