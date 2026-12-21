"""Run public sklearn checks where their semantics apply."""

import inspect

import pytest
from sklearn.utils.estimator_checks import check_estimator

from target_encoding import TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor


@pytest.mark.parametrize(
    "estimator",
    [
        TargetEncodingClassifier(),
        TargetEncodingRegressor(
            binning="quantile", max_bins=(8, 16, 32), used_features=3, n_iter=24, learning_rate=0.5
        ),
        TargetEncoder(split=()),
        TargetEncoder(),
    ],
)
def test_sklearn_contract(estimator):
    if "on_fail" not in inspect.signature(check_estimator).parameters:
        pytest.skip("Per-check reporting requires scikit-learn 1.6+")
    results = check_estimator(estimator, on_fail=None)
    failed = {r["check_name"]: str(r["exception"]) for r in results if r["status"] == "failed"}
    if isinstance(estimator, TargetEncoder) and estimator.split:
        # These checks require OOF train features to match in-sample encodings.
        for key in ("check_transformer_data_not_an_array", "check_transformer_general"):
            if (
                key in failed
                and "fit_transform and transform outcomes not consistent" in failed[key]
            ):
                del failed[key]
    assert not failed
