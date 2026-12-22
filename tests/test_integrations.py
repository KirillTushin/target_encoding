"""Install optional integrations separately and exercise public imports."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

from target_encoding import TargetEncoder, TargetEncodingClassifier

X = np.tile([[0, 1], [1, 2], [2, 4]], (30, 1))
Y = X[:, 0]


@pytest.mark.parametrize("library", ["random_forest", "catboost", "lightgbm", "xgboost"])
def test_external_estimator(library):
    if library == "catboost":
        estimator = pytest.importorskip("catboost").CatBoostClassifier(
            iterations=12, verbose=False, allow_writing_files=False, thread_count=1
        )
    elif library == "lightgbm":
        estimator = pytest.importorskip("lightgbm").LGBMClassifier(
            n_estimators=12, verbosity=-1, n_jobs=1
        )
    elif library == "xgboost":
        estimator = pytest.importorskip("xgboost").XGBClassifier(n_estimators=12, n_jobs=1)
    else:
        estimator = RandomForestClassifier(n_estimators=12, random_state=17)
    m = make_pipeline(TargetEncoder(target_type="multiclass", split=3), estimator)
    m.fit(X, Y)
    assert np.mean(np.asarray(m.predict(X)).ravel() == Y) > 0.95


@pytest.mark.parametrize("library", ["torch", "tensorflow"])
def test_tensor_conversion_and_training_step(library):
    framework = pytest.importorskip(library)
    enc = TargetEncoder(split=3, target_type="multiclass")
    train = enc.fit_transform(X, Y).astype(np.float32)
    tensor = framework.as_tensor if library == "torch" else framework.convert_to_tensor
    np.testing.assert_array_equal(tensor(train).numpy(), train)
    p = tensor(enc.transform(X[:5]).astype(np.float32))
    np.testing.assert_array_equal(
        p.numpy(), tensor(enc.transform(X).astype(np.float32))[:5].numpy()
    )
    assert tuple(p.shape) == (5, 6)
    if library == "torch":
        model = framework.nn.Linear(train.shape[1], 3)
        framework.nn.init.zeros_(model.weight)
        framework.nn.init.zeros_(model.bias)
        optimizer = framework.optim.SGD(model.parameters(), lr=0.1)
        loss = framework.nn.functional.cross_entropy(
            model(tensor(train)), tensor(Y.astype("int64"))
        )
        loss.backward()
        optimizer.step()
        logits = model(p).detach().numpy()
    else:
        keras = framework.keras
        model = keras.Sequential(
            [
                keras.Input(shape=(train.shape[1],)),
                keras.layers.Dense(3, kernel_initializer="zeros"),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.SGD(learning_rate=0.1),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        model.train_on_batch(tensor(train), Y.astype("int64"))
        logits = model(p).numpy()
    np.testing.assert_array_equal(logits.argmax(axis=1), Y[:5])


def test_polars_mixed_columns():
    pl = pytest.importorskip("polars")
    x = pl.DataFrame({"a": [1.0, None, 2.0, None], "b": ["a", "b", "a", None]})
    y = [1, 0, 1, 0]
    enc = TargetEncoder(alpha=0, split=2).fit(x, y)
    np.testing.assert_array_equal(enc.transform(x), [[1, 1], [0, 0], [1, 1], [0, 0]])
    model = TargetEncodingClassifier().fit(x, y)
    assert model.predict(x).shape == (4,)
    from sklearn import __version__

    if tuple(map(int, __version__.split(".")[:2])) >= (1, 4):
        out = enc.set_output(transform="polars").fit_transform(x, y)
        assert isinstance(out, pl.DataFrame) and out.columns == x.columns


def test_polars_nullable_integer_ids():
    pl = pytest.importorskip("polars")
    x = pl.DataFrame({"id": [2**56, 2**56 + 1, 2**56 + 2, None]})
    encoder = TargetEncoder(alpha=0).fit(x[:3], [1, 2, 3])
    np.testing.assert_array_equal(encoder.transform(x).ravel(), [1, 2, 3, 2])
    encoder.fit(x, [1, 2, 3, 7])
    np.testing.assert_array_equal(encoder.transform(x).ravel(), [1, 2, 3, 7])


def test_boosting_eval_set():
    booster = pytest.importorskip("xgboost").XGBClassifier(
        n_estimators=5, n_jobs=1, early_stopping_rounds=2
    )
    encoder = TargetEncoder(split=3, target_type="multiclass")
    train = encoder.fit_transform(X[:60], Y[:60])
    valid = encoder.transform(X[60:])
    booster.fit(train, Y[:60], eval_set=[(valid, Y[60:])], verbose=False)
    assert booster.score(valid, Y[60:]) > 0.95
