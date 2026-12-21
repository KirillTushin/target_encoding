"""Public contracts across estimator, cross-fitting and packaging boundaries."""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from target_encoding import TargetEncoder, TargetEncoderRegressor, make_target_pipeline
from target_encoding.plugins import available_estimators


def test_released_import_paths_stay_valid():
    old = import_module("target_encoding.target_encoding")
    assert old.TargetEncoder is TargetEncoder
    assert old.TargetEncoderRegressor is TargetEncoderRegressor
    assert old.BaseTargetEncoder is type(TargetEncoder().fit([[1]], [1])._encodings[0])
    assert old.TargetStatistic is import_module("target_encoding.utils").TargetStatistic


def test_names_and_order_survive_cross_fitting_and_refits():
    x = pd.DataFrame({"first": [0, 0, 1, 1], "second": [2, 2, 1, 2]})
    y = [0, 0, 1, 1]
    encoder = TargetEncoder(split=(2,))
    encoder.fit_transform(x, y)
    np.testing.assert_array_equal(encoder.get_feature_names_out(), x.columns)
    with pytest.raises(ValueError, match="order"):
        encoder.transform(x[["second", "first"]])
    with pytest.raises(ValueError, match="order"):
        encoder.get_feature_names_out(["other", "second"])
    encoder.fit(x.to_numpy(), y)
    np.testing.assert_array_equal(encoder.get_feature_names_out(), ["x0", "x1"])
    with pytest.raises(ValueError, match="2"):
        encoder.get_feature_names_out(["only"])
    with pytest.raises(ValueError, match="2"):
        encoder.transform([[0]])


@pytest.mark.parametrize("bad", [[], [-1], [2], [1, 1], [1.5]])
def test_bad_training_indices_fail_before_learning_any_statistics(bad):
    folds = [(np.array(bad), np.array([0])), (np.array([0]), np.array([1]))]
    with pytest.raises(ValueError, match="indices"):
        TargetEncoder(split=(folds,)).fit_transform([[1], [2]], [0, 1])


def test_builtin_pipeline_uses_oof_and_rejects_leaky_configuration():
    X = np.arange(6).reshape(-1, 1)
    y = np.array([2, 4, 4, 8, 6, 12])
    model = make_target_pipeline("ridge", encoder=TargetEncoder(split=(3,), alpha=0))
    assert isinstance(model, Pipeline)
    model.fit(X, y)
    expected = Ridge(alpha=10).fit(np.array([7.5, 7.5, 6, 6, 4.5, 4.5])[:, None], y)
    np.testing.assert_allclose(model.predict(X), expected.predict(y[:, None]))
    with pytest.raises(ValueError, match="split"):
        make_target_pipeline("ridge", encoder=TargetEncoder(split=()))


def test_pipeline_clones_inputs_and_tunes_both_steps():
    x = np.tile([[0], [1]], (12, 1))
    y = x.ravel()
    encoder = TargetEncoder(split=(3,))
    estimator = Ridge()
    model = make_target_pipeline(estimator, encoder=encoder)
    params = {"encoder__alpha": [0, 2], "estimator__alpha": [1, 10]}
    search = GridSearchCV(clone(model), params, cv=2, error_score="raise").fit(x, y)
    assert search.best_score_ > 0.9
    assert not hasattr(encoder, "n_features_in_") and not hasattr(estimator, "coef_")
    clf = make_target_pipeline("logistic").fit(x, y)
    np.testing.assert_array_equal(clf.predict(x), y)


def test_discovery_is_lazy_and_duplicate_names_are_rejected(monkeypatch, tmp_path):
    def install(name, plugin, target):
        dist = tmp_path / f"{name}-1.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: {name}\nVersion: 1\n")
        (dist / "entry_points.txt").write_text(
            f"[target_encoding.estimators]\n{plugin} = {target}\n"
        )

    install("extension", "linear-test", "sklearn.linear_model:LinearRegression")
    install("missing", "broken-test", "this_module_must_never_be_imported:factory")
    install("other", "invalid-test", "builtins:dict")
    install("shadow", "ridge", "builtins:dict")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert {"linear-test", "broken-test", "ridge", "logistic"} <= set(available_estimators())
    assert isinstance(make_target_pipeline("ridge")["estimator"], Ridge)
    model = make_target_pipeline("linear-test")
    assert model["estimator"].__class__.__name__ == "LinearRegression"
    with pytest.raises(TypeError, match="estimator"):
        make_target_pipeline("invalid-test")
    with pytest.raises(ValueError, match="Unknown"):
        make_target_pipeline("nonexistent-123")
    install("duplicate", "linear-test", "builtins:dict")
    with pytest.raises(ValueError, match="Multiple"):
        make_target_pipeline("linear-test")


def test_numeric_and_encoded_feature_blocks_use_training_rows_only():
    from sklearn.preprocessing import StandardScaler

    x = np.arange(6).reshape(-1, 1)
    y = np.array([2, 4, 4, 8, 6, 12])
    model = make_target_pipeline(encoder=TargetEncoder(split=(3,), alpha=0), include_input=True)
    # Independent reference, including the scaler trained on out-of-fold values.
    oof = np.array([7.5, 7.5, 6, 6, 4.5, 4.5])[:, None]
    scaler = StandardScaler().fit(np.column_stack([x, oof]))
    expected = Ridge(alpha=10).fit(scaler.transform(np.column_stack([x, oof])), y)
    z = np.array([[2], [7]])
    future = scaler.transform(np.column_stack([z, [4, 6]]))
    np.testing.assert_allclose(model.fit(x, y).predict(z), expected.predict(future))


def test_boolean_masks_preserve_training_membership():
    left, right = np.array([True, False]), np.array([False, True])
    encoder = TargetEncoder(split=([(left, right), (right, left)],))
    np.testing.assert_array_equal(encoder.fit_transform([[1], [2]], [3, 4]), [[4], [3]])


def test_invalid_class_and_unfitted_column_errors():
    from target_encoding import TargetEncoderClassifier
    from target_encoding.target_encoding import BaseTargetEncoder

    with pytest.raises(ValueError, match="Binary"):
        TargetEncoderClassifier().fit([[0], [1]], [1, 2])
    with pytest.raises(ValueError, match="Fit"):
        BaseTargetEncoder().transform(np.array([1]))
    encoder = TargetEncoder().fit([[1]], [1])
    np.testing.assert_array_equal(encoder.get_feature_names_out(["example"]), ["example"])
