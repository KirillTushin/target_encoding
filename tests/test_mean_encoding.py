"""Public contracts for target means, missing values and cross-fitting."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from target_encoding import TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor


def test_smoothing_matches_the_city_table_and_exposes_the_fallback():
    cities = [
        ["Moscow"],
        ["New York"],
        ["Moscow"],
        ["Rome"],
        ["Rome"],
        ["Moscow"],
        ["New York"],
        ["Rome"],
        ["Moscow"],
    ]
    purchases = [1, 1, 0, 1, 0, 1, 1, 0, 1]
    encoder = TargetEncoder(alpha=3, split=3)
    train = encoder.fit_transform(cities, purchases)
    assert encoder.target_mean_ == 2 / 3
    assert encoder.split_ == clone(encoder).fit(cities, purchases).split_ == (3,)
    np.testing.assert_allclose(
        encoder.transform([["Moscow"], ["New York"], ["Rome"], ["Seattle"]]).ravel(),
        [5 / 7, 4 / 5, 1 / 2, 2 / 3],
    )
    # The first fold contains two purchases. Its training side has four out of six.
    assert train[2, 0] == pytest.approx((2 + 3 * (4 / 6)) / 5)


def test_multiclass_prior_and_unseen_category_survive_refitting():
    x = [["a"], ["b"], ["a"], ["c"]]
    enc = TargetEncoder(target_type="multiclass", split=2)
    enc.fit_transform(x, ["blue", "red", "red", "green"])
    np.testing.assert_array_equal(enc.classes_, ["blue", "green", "red"])
    np.testing.assert_array_equal(enc.target_mean_, [0.25, 0.25, 0.5])
    np.testing.assert_array_equal(enc.transform([["other"]])[0], enc.target_mean_)
    enc.set_params(target_type="binary").fit(x, ["yes", "yes", "yes", "no"])
    assert enc.target_mean_ == 0.75
    assert enc.transform([["other"]])[0, 0] == 0.75


@pytest.mark.parametrize("dtype, start", [("Int64", 2**56), ("UInt64", 2**63)])
def test_nullable_integer_ids_keep_their_precision(dtype, start):
    ids = np.array([start + i for i in range(4)], dtype=dtype.lower())
    x = pd.DataFrame({"id": pd.array(ids, dtype=dtype)})
    x.iloc[-1, 0] = pd.NA
    encoder = TargetEncoder(alpha=0, split=2).fit(x.iloc[:3], [1, 2, 3])
    np.testing.assert_array_equal(encoder.transform(x).ravel(), [1, 2, 3, 2])
    # Each validation row has exactly one matching training row, including NA.
    repeated = pd.concat([x, x], ignore_index=True)
    target = [1, 2, 3, 7] * 2
    np.testing.assert_array_equal(encoder.fit_transform(repeated, target).ravel(), target)
    np.testing.assert_array_equal(encoder.transform(x.iloc[:3]).ravel(), [1, 2, 3])


@pytest.mark.parametrize("binning", ["quantile", "uniform"])
def test_nullable_integer_bins_agree_with_float_bins(binning):
    x = pd.DataFrame({"n": pd.array([None, 0, 1, 2, 3, None, 6, 8], dtype="Int64")})
    y = np.arange(len(x))
    enc = TargetEncoder(alpha=0, binning=binning, max_bins=2)
    reference = clone(enc).fit(x.astype(float), y)
    enc.fit(x, y)
    np.testing.assert_array_equal(enc.transform(x), reference.transform(x.astype(float)))


def test_text_and_missing_do_not_collapse_to_one_category():
    enc = TargetEncoder(alpha=0)
    enc.fit([["nan"], ["known"], [np.nan]], [10, 20, 30])
    np.testing.assert_array_equal(
        enc.transform([["nan"], [np.nan], ["new"], [None]]).ravel(), [10, 30, 20, 30]
    )
    assert enc.transform([[np.nan]])[0, 0] == 30
    enc.fit([["nan"], ["known"]], [10, 20])
    np.testing.assert_array_equal(enc.transform([["nan"], [np.nan]]).ravel(), [10, 15])


@pytest.mark.parametrize(
    "model", [TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor]
)
@pytest.mark.parametrize(
    "y",
    [
        ["a", "b", np.nan],
        [None, "b", "a"],
        ["a", "b", None],
        pd.Series(["a", "b", pd.NA], dtype="string"),
        [0, 1, np.inf],
    ],
)
def test_invalid_targets_are_never_encoded_as_classes(model, y):
    with pytest.raises(ValueError, match="Input y"):
        model().fit([[0], [1], [2]], y)


def test_a_literal_nan_label_is_valid():
    e = TargetEncoder().fit([[0], [1], [2]], ["a", "b", "nan"])
    np.testing.assert_array_equal(e.classes_, ["a", "b", "nan"])


def test_only_empty_tuple_opts_into_in_sample_training():
    with pytest.raises(ValueError, match="split"):
        TargetEncoder(split=[]).fit_transform([["unique"], ["other"]], [1, 2])
    enc = TargetEncoder(split=(), alpha=0)
    np.testing.assert_array_equal(enc.fit_transform([[1], [2]], [1, 2]), [[1], [2]])
    with pytest.raises(ValueError, match="at least two"):
        TargetEncoder().fit_transform([[1]], [1])


def test_dataframe_series_reports_the_input_contract():
    with pytest.raises(ValueError, match="2D"):
        TargetEncoder().fit(pd.Series(["a", "b"]), [1, 2])


def test_generated_names_do_not_clobber_input_columns():
    df = pd.DataFrame({"a": [1, 2], "b": [1, 2], "a & b": [0, 1], "interaction_1": [2, 1]})
    for groups in ("auto", [("a", "b")]):
        e = TargetEncoder(interactions=groups, split=2)
        out = e.fit_transform(df, [1, 2])
        names = e.get_feature_names_out()
        assert len(set(names)) == out.shape[1] == 5
        assert list(names[:4]) == list(df.columns)
        np.testing.assert_array_equal(names, e.get_feature_names_out())


def test_ambiguous_feature_class_names_stay_distinct():
    df = pd.DataFrame({"a_b": [1, 2, 3], "a": [2, 1, 2]})
    e = TargetEncoder(target_type="multiclass").fit(df, ["c", "b_c", "a"])
    assert len(set(e.get_feature_names_out())) == 6


def test_date_missing_bucket_is_distinct_from_an_unseen_date():
    x = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", None, None])})
    z = pd.DataFrame({"date": pd.to_datetime([None, "2025-01-02", "2025-01-01"])})
    enc = TargetEncoder(alpha=0).fit(x, [0, 1, 1])
    np.testing.assert_allclose(enc.transform(z).ravel(), [1, 2 / 3, 0])


def test_reserved_suffix_is_preserved_and_fit_rejects_misspelled_split():
    x = pd.DataFrame([[0, 1, 2, 3]], columns=["a", "b", "a & b", "a & b__2"])
    enc = TargetEncoder(interactions=[("a", "b")]).fit(x, [0])
    assert list(enc.get_feature_names_out()) == [*x.columns, "a & b__3"]
    with pytest.raises(ValueError, match="split"):
        TargetEncoder(split="typo").fit(x, [0])
