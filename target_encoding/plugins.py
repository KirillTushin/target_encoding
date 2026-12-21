"""Compose cross-fitted encodings with a scikit-learn estimator."""

from functools import partial
from importlib import metadata

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .encoding import TargetEncoder

_GROUP = "target_encoding.estimators"
_BUILTINS = {"ridge": partial(Ridge, alpha=10), "logistic": LogisticRegression}


def _entry_points():
    entries = metadata.entry_points()
    if hasattr(entries, "select"):
        return entries.select(group=_GROUP)
    return entries.get(_GROUP, ())  # type: ignore[attr-defined]  # Python 3.9


def available_estimators():
    """List names from installed metadata without importing plugin code."""
    return sorted(set(_BUILTINS).union(entry.name for entry in _entry_points()))


def _resolve(name):
    if name in _BUILTINS:
        return _BUILTINS[name]()
    matches = [entry for entry in _entry_points() if entry.name == name]
    if not matches:
        raise ValueError(f"Unknown estimator {name!r}. See available_estimators().")
    if len(matches) > 1:
        raise ValueError(f"Multiple plugins registered as {name!r}. Pass an estimator directly.")
    return matches[0].load()()


def make_target_pipeline(estimator="ridge", *, encoder=None, include_input=False, n_jobs=None):
    """Make a Pipeline with cloned encoder and estimator steps.

    Pass a scikit-learn predictor or the name of a trusted installed factory.
    The default uses five folds and the quantile encoding from the benchmark.
    Set include_input=True to concatenate standardized numeric inputs and
    standardized encodings. Each scaler is fitted inside the training fold.
    Cross-fit inside each outer training fold by fitting this entire pipeline.
    n_jobs overrides the cloned encoder's thread count when supplied.
    The final estimator keeps its own settings.
    """
    if encoder is None:
        encoder = TargetEncoder(
            alpha=30,
            max_bins=6,
            binning="quantile",
            split=(KFold(5, shuffle=True, random_state=17),),
        )
    if not isinstance(encoder, TargetEncoder) or not encoder.split:
        raise ValueError("Provide a TargetEncoder with a nonempty split for cross-fitting.")
    if isinstance(estimator, str):
        estimator = _resolve(estimator)
    if not all(
        callable(getattr(estimator, name, None)) for name in ("fit", "predict", "get_params")
    ):
        raise TypeError("Expected a scikit-learn estimator with fit, predict and get_params.")
    encoder = clone(encoder)
    if n_jobs is not None:
        encoder.set_params(n_jobs=n_jobs)
    if include_input:
        scaled = Pipeline([("encoder", encoder), ("scale", StandardScaler())])
        features = FeatureUnion([("input", StandardScaler()), ("encoded", scaled)])
        return Pipeline([("features", features), ("estimator", clone(estimator))])
    return Pipeline([("encoder", encoder), ("estimator", clone(estimator))])
