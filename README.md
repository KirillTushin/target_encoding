# Target encoding

Turn each column of a table into a smoothed estimate of the target. Use these estimates as features for another model, or average selected columns with the standalone binary classifier and regressor.

**Version 1.2.0** fixes incomplete cross-fitting and predictions that depended on other rows in the batch. Refit models trained with earlier versions. See the [release notes](https://github.com/KirillTushin/target_encoding/releases/tag/1.2.0).

[Worked example](#how-the-numbers-are-calculated) · [Cross-fitting](#keep-a-rows-answer-out-of-its-features) · [Parameters](#parameter-reference) · [Benchmarks](experiments/README.md)

## Install

Install the [PyPI release](https://pypi.org/project/target-encoding/1.2.0/) with Python 3.9 or newer. Runtime dependencies are NumPy and scikit-learn.

```sh
python -m pip install target-encoding==1.2.0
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

## How the numbers are calculated

Suppose a row is a visit, the feature is a city and the binary target records a purchase. Here are the nine visits from the original example. The last column uses the full table to explain the arithmetic. We will build leakage-safe training values separately.

| Visit | City | Purchase | Integer code | One-hot vector | City mean |
| ---: | --- | ---: | ---: | --- | ---: |
| 1 | Moscow | 1 | 0 | `1 0 0` | 0.750 |
| 2 | New York | 1 | 1 | `0 1 0` | 1.000 |
| 3 | Moscow | 0 | 0 | `1 0 0` | 0.750 |
| 4 | Rome | 1 | 2 | `0 0 1` | 0.333 |
| 5 | Rome | 0 | 2 | `0 0 1` | 0.333 |
| 6 | Moscow | 1 | 0 | `1 0 0` | 0.750 |
| 7 | New York | 1 | 1 | `0 1 0` | 1.000 |
| 8 | Rome | 0 | 2 | `0 0 1` | 0.333 |
| 9 | Moscow | 1 | 0 | `1 0 0` | 0.750 |

The integer codes put Moscow first and Rome last by convention. One-hot encoding gives each city its own column. Target encoding keeps one column and orders cities by the purchase rates in the fitting data.

| City | Purchases | Visits | Calculation |
| --- | ---: | ---: | --- |
| Rome | 1 | 3 | 1 / 3 ≈ 0.333 |
| Moscow | 3 | 4 | 3 / 4 = 0.750 |
| New York | 2 | 2 | 2 / 2 = 1.000 |
| All cities | 6 | 9 | 6 / 9 ≈ 0.667 |

A split at 0.5 separates Rome from the two higher-rate cities. How useful that separation is depends on what happens on new visits. An unusually clean separation on the same rows can be an artifact of including their answers.

### Give small groups less influence

For category *c*, let *n* be its count, *s* its target sum, and *μ* the mean over the current fitting rows. The smoothing weight *α* acts like extra observations at the overall mean.

```text
encoded(c) = (s + α × μ) / (n + α)
           = [n / (n + α)] × group mean + [α / (n + α)] × μ
```

For an unseen category, the encoder returns *μ* even when *α* is zero. Regression uses the same arithmetic with a continuous target.

Here is the second example from the original guide. Assume the wider training population has mean 0.60 and use *α* = 20. The six cities below are a subset of that population.

| City | Observations | Raw mean | Calculation | Smoothed |
| --- | ---: | ---: | --- | ---: |
| Moscow | 100 | 0.74 | (74 + 12) / 120 | 0.717 |
| New York | 50 | 0.66 | (33 + 12) / 70 | 0.643 |
| Beijing | 10 | 0.80 | (8 + 12) / 30 | 0.667 |
| Rome | 1 | 0.00 | (0 + 12) / 21 | 0.571 |
| Osaka | 5 | 1.00 | (5 + 12) / 25 | 0.680 |
| Seattle | 0 | unknown | training mean | 0.600 |

### Keep a row's answer out of its features

With `split=(5,)`, divide the training rows into five blocks. Each round estimates the group means, global mean and numeric bin boundaries on four blocks and writes encodings for the fifth. The output keeps the original row order.

| Round | Fold A | Fold B | Fold C | Fold D | Fold E |
| ---: | --- | --- | --- | --- | --- |
| 1 | **Encode** | Fit | Fit | Fit | Fit |
| 2 | Fit | **Encode** | Fit | Fit | Fit |
| 3 | Fit | Fit | **Encode** | Fit | Fit |
| 4 | Fit | Fit | Fit | **Encode** | Fit |
| 5 | Fit | Fit | Fit | Fit | **Encode** |

For the nine visits above, use three contiguous folds and zero smoothing so the arithmetic is visible.

| Rows encoded | Rows used for statistics | Values written in row order |
| --- | --- | --- |
| 1–3 | 4–9 | 1, 1, 1 |
| 4–6 | 1–3 and 7–9 | 0, 0, 2/3 |
| 7–9 | 1–6 | 1, 1/2, 2/3 |

Visit 3 is a negative example in Moscow. Its encoding is 1 because both Moscow visits outside that fold were purchases. A future Moscow visit receives 3/4 because all four training visits now contribute.

```python
import numpy as np
from target_encoding import TargetEncoder

cities = np.array([
    "Moscow", "New York", "Moscow", "Rome", "Rome",
    "Moscow", "New York", "Rome", "Moscow",
]).reshape(-1, 1)
purchases = np.array([1, 1, 0, 1, 0, 1, 1, 0, 1])
encoder = TargetEncoder(alpha=0, split=(3,))
train = encoder.fit_transform(cities, purchases)
future = encoder.transform([["Moscow"], ["Seattle"]])
np.testing.assert_allclose(train.ravel(), [1, 1, 1, 0, 0, 2/3, 1, 1/2, 2/3])
np.testing.assert_allclose(future.ravel(), [3/4, 2/3])
```

The historical default `split=(3, 3)` first isolates three blocks and then cross-fits **inside** each block. For nine visits, visit 1 uses only visits 2 and 3. This trades sample size for isolation. When estimating model performance, split off the outer validation set first and fit the entire pipeline on the outer training rows.

### From columns to a prediction

There are three ways to use the encoded matrix.

1. Pass the encoded columns to another estimator. The Ridge example learns a weight per column.
2. Combine the encodings with original numeric features. Compute both sets inside each training fold.
3. Let `TargetEncoderClassifier` or `TargetEncoderRegressor` average a subset of columns. During fitting, the estimator ranks columns by the standard deviation of their full-training encodings. It saves the selected indices and keeps them fixed for future rows.

For a new visit, if three selected columns yield 0.75, 0.30 and 0.45, their mean is 0.50. The binary classifier returns probabilities `[0.50, 0.50]` and breaks a tie in favor of class 0. A column with high spread can still be noisy, particularly when categories are rare. Compare alternatives on held-out data.

### Parameter reference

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

## Pipeline extensions in the development branch

The code below requires an editable install of this checkout. The released 1.2.0 wheel supports the earlier examples. Its manual Ridge pipeline is equivalent to the default `make_target_pipeline()` on all 50 benchmark folds.

```python
from target_encoding import make_target_pipeline

model = make_target_pipeline("ridge", include_input=True)
model.fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict(X_test)))
```

With `include_input=True`, two scalers learn from the raw numeric features and their out-of-fold encodings respectively. Ridge receives both blocks. Use the default `False` for string categories. With the default configuration, the encoding step uses five shuffled folds, seed 17, six quantile bins and smoothing weight 30. Fitting requires at least five training rows in each outer fold.

Use `"logistic"` to get a binary classifier, pass a cloneable estimator directly, or [register a plugin](docs/plugins.md). Built-in names require no additional packages.

## Evidence and development

The [five-dataset benchmark](experiments/README.md) compares the original averaging rule, quantile bins, Ridge, Random Forest, CatBoost and LightGBM on shared folds. The [example notebook](https://github.com/KirillTushin/target_encoding/blob/1.2.0/experiments/Example%20of%20usage.ipynb) shows both workflows.

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

[Contributor guide](CONTRIBUTING.md) · [Release history](CHANGELOG.md) · [MIT license](LICENSE.md)

Created by Kirill Tushin.
