# Target encoding

Turn each column of a table into a smoothed estimate of the target. Use these estimates as features for another model, or average selected columns with the standalone binary classifier and regressor.

**Version 1.2.0** fixes incomplete cross-fitting and predictions that depended on other rows in the batch. Refit models trained with earlier versions. See the [release notes](https://github.com/KirillTushin/target_encoding/releases/tag/1.2.0).

## Install

Install the wheel from the GitHub release with Python 3.9 or newer.

```sh
python -m pip install https://github.com/KirillTushin/target_encoding/releases/download/1.2.0/target_encoding-1.2.0-py3-none-any.whl
```

## Try the classifier

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from target_encoding import TargetEncoderClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = TargetEncoderClassifier(alpha=10, used_features=10)
model.fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

For a numeric target, use `TargetEncoderRegressor` and call `predict`. Both predictors choose up to `used_features` columns by the standard deviation of their encoded **training** values. That ranking stays fixed at prediction time. The binary classifier accepts labels 0 and 1. Its scores may require separate calibration.

## Learn feature weights with Ridge

A linear model can learn how much to trust each column. The pipeline below creates out-of-fold features inside each training set, then encodes new rows with statistics learned on that entire training set.

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from target_encoding import TargetEncoder

encoder = TargetEncoder(
    alpha=30, max_bins=6, binning="quantile",
    split=(KFold(5, shuffle=True, random_state=17),),
)
model = make_pipeline(encoder, Ridge(alpha=10))
model.fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict(X_test)))
```

Ridge produces ranking scores that can fall outside the probability range. Fit the entire pipeline inside each outer validation fold. Precomputing target statistics once before cross-validation can leak information.

## How it works

The encoder adds `alpha` observations at the training mean to each group. With a global event rate of 10%, one event in a group of one and `alpha=10`, the estimate is (1 + 10 × 0.1) / (1 + 10) = 18.18%. Unseen groups receive the training mean.

| Setting | Behavior |
| --- | --- |
| `alpha=10` | Weight of the global mean. Zero uses the raw group mean. |
| `max_bins=30`, `binning="uniform"` | Numeric columns with at least this many unique values use histogram edges and NumPy digitization, preserving the legacy upper endpoint convention. |
| `binning="quantile"` | Numeric columns with more than `max_bins` values use quantile boundaries learned from training rows. Duplicate boundaries are merged. |
| `split=(5,)` | Each row is encoded using the other four folds. A scikit-learn splitter can replace the integer. |
| `split=(3, 3)` | Historical default. Each of three outer blocks is encoded independently using three inner folds within that block. Each row uses about 2/9 of the data. |
| `split=()` | Encode the same rows used to compute the means. This can leak labels during training. |

Use a two-dimensional array in the same column order at fit and prediction time. Impute missing values first. String and object arrays use exact category matches. Keep continuous columns numeric and process mixed types separately when needed. Each validation row must occur exactly once. Splitters such as `TimeSeriesSplit` leave some rows uncovered and require a separate time-aware workflow.

`transform_train(X, y)` and `fit_transform(X, y)` are equivalent. `transform_test(X)` and `transform(X)` both use the full training statistics. Calling `fit(X, y).transform(X)` bypasses cross-fitting.

## Evidence and development

The [five-dataset benchmark](https://github.com/KirillTushin/target_encoding/blob/1.2.0/experiments/README.md) compares the original averaging rule, quantile bins, Ridge, Random Forest, CatBoost and LightGBM on shared folds. The [example notebook](https://github.com/KirillTushin/target_encoding/blob/1.2.0/experiments/Example%20of%20usage.ipynb) shows both workflows.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

MIT license. Created by Kirill Tushin.
