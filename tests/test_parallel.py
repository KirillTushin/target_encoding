"""The number of workers only changes the execution schedule."""

import pickle
from threading import Barrier, get_ident

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_backend
from sklearn.base import clone

from target_encoding import (
    TargetEncoder,
    TargetEncoderClassifier,
    TargetEncoderRegressor,
    TargetEncodingClassifier,
    TargetEncodingRegressor,
    make_target_pipeline,
)
from target_encoding.survival import SurvivalRanker


@pytest.mark.parametrize("bad", [True, 0, 1.5, "2", False])
def test_bad_jobs(bad):
    for model in [TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor, SurvivalRanker]:
        y = [[1, 1], [0, 2]] if model is SurvivalRanker else [0, 1]
        with pytest.raises(ValueError, match="n_jobs"):
            model(n_jobs=bad).fit([[1], [2]], y)


def test_joblib_context_and_real_threads():
    from target_encoding._parallel import Workers

    barrier = Barrier(2, timeout=10)

    def identify(_):
        barrier.wait()
        return get_ident()

    with parallel_backend("threading", n_jobs=2), Workers(None) as workers:
        assert workers.limit == 2
        assert len(set(workers.map(identify, range(2), work=1_000_000))) == 2
    with Workers(-1) as workers:
        assert workers.limit >= 1


@pytest.mark.parametrize("kind", ["binary", "multi", "regression", "risk", "stable"])
def test_jobs_do_not_change_model(kind):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(32771, 36 if kind == "stable" else 12))
    x[::101, 1] = np.nan
    y = x[:, 0] + x[:, 2]
    opts = dict(max_bins=(4, 8), n_iter=3, interactions="auto", max_interactions=3)
    if kind == "regression":
        model = TargetEncodingRegressor(**opts, selection="validation")
    elif kind in ("binary", "multi"):
        y = np.digitize(y, [0] if kind == "binary" else [-0.5, 0.5])
        model = TargetEncodingClassifier(**opts)
    else:
        y = np.c_[y > 0, rng.integers(1, 14, len(x))]
        model = SurvivalRanker(
            **opts,
            objective="hazard",
            random_state=33,
            center=True,
            selection="stable" if kind == "stable" else "spread",
        )
    ref = clone(model).set_params(n_jobs=1).fit(x, y)
    threaded = clone(model).set_params(n_jobs=2).fit(x, y)
    assert ref.interactions_ == threaded.interactions_
    np.testing.assert_array_equal(ref.interaction_scores_, threaded.interaction_scores_)
    for left, right in zip(ref.steps_, threaded.steps_):
        assert [c[0] for c in left.columns] == [c[0] for c in right.columns]
    predict = "predict_proba" if hasattr(model, "predict_proba") else "predict"
    expected = getattr(ref, predict)(x)
    np.testing.assert_array_equal(getattr(threaded, predict)(x), expected)
    restored = pickle.loads(pickle.dumps(threaded))
    np.testing.assert_array_equal(
        getattr(restored.set_params(n_jobs=-1), predict)(x[:73]), expected[:73]
    )


def test_nested_cross_fit_and_legacy_estimators():
    rng = np.random.default_rng(19)
    x = pd.DataFrame(rng.integers(0, 7, (12003, 12)), columns=list("abcdefghijkl"))
    x["a"] = x.a.astype(str)
    y = (x.b + x.c) % 3
    opts = dict(split=(2, 2), target_type="multiclass", interactions=[("a", "c"), (1, 2, 4)])
    left = TargetEncoder(**opts, n_jobs=1)
    right = TargetEncoder(**opts, n_jobs=2)
    np.testing.assert_array_equal(left.fit_transform(x, y), right.fit_transform(x, y))
    np.testing.assert_array_equal(left.transform(x), right.transform(x))
    np.testing.assert_array_equal(left.get_feature_names_out(), right.get_feature_names_out())
    for cls in [TargetEncoderClassifier, TargetEncoderRegressor]:
        assert clone(cls(n_jobs=-2)).fit(x[:100], y[:100] % 2).predict(x[:50]).shape == (50,)


def test_parallel_auto_encoder_and_pipeline():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(16001, 20))
    y = x[:, 0] * x[:, 1] + x[:, 5]
    model = TargetEncoder(split=3, interactions="auto", max_interactions=3)
    threaded = clone(model).set_params(n_jobs=2)
    np.testing.assert_array_equal(model.fit_transform(x, y), threaded.fit_transform(x, y))
    np.testing.assert_array_equal(model.transform(x), threaded.transform(x))
    m = make_target_pipeline(encoder=threaded, n_jobs=4)
    assert m["encoder"].n_jobs == 4 and threaded.n_jobs == 2


def test_small_tables_match_individual_histograms_without_starting_threads(monkeypatch):
    from target_encoding import _boost, _parallel

    def unexpected_pool(*args, **kwargs):
        pytest.fail("Small tables should not start a pool.")

    monkeypatch.setattr(_parallel, "ThreadPoolExecutor", unexpected_pool)
    rng = np.random.default_rng(16)
    x = rng.normal(size=(351, 14))
    x[::5, 2] = np.nan
    y = np.digitize(x[:, 0] + x[:, 1], [-0.5, 0.5])
    model = TargetEncodingClassifier(
        n_jobs=4,
        interactions=[(0, 1), (2, 4), (5, 9)],
        interaction_alpha=50,
        used_features=17,
        n_iter=4,
    )
    batched = clone(model).fit(x, y).predict_proba(x)

    def separate(indices, width, rows, outputs):
        return ([i] for i in indices)

    monkeypatch.setattr(_boost, "_batches", separate)
    np.testing.assert_array_equal(batched, model.fit(x, y).predict_proba(x))


def test_threads_are_released_after_a_failure():
    from target_encoding._parallel import Workers

    with pytest.raises(ZeroDivisionError), Workers(2) as workers:
        workers.map(lambda i: 10 / i, range(4), work=1_000_000)
    assert workers.pool is None
