# Target encoding

Turn tabular columns into smoothed target means for another model, or train an additive predictor directly from those means. The core package depends on NumPy, joblib and scikit-learn.

**2.0.0 release candidate in this checkout.** [Migration from 1.2.0](docs/migration.md) · [Worked example](#how-the-numbers-are-calculated) · [Algorithms](docs/algorithms.md) · [Independent evaluation](experiments/v2/README.md)

## Install

Use Python 3.9 or later. To try the candidate from this checkout, install it in a fresh virtual environment.

```sh
python -m pip install .
```

For offline use, install the built wheel and [import the package in your notebook](docs/migration.md#optional-integrations). The optional extras are `tables`, `neural`, `test`, `dev`, `benchmark` and `validation`.

## Try the classifier

```python
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from target_encoding import TargetEncodingClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = TargetEncodingClassifier().fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

| Goal | Import | Output |
| --- | --- | --- |
| Features for another model | `from target_encoding import TargetEncoder` | One column per feature, or per feature and class for multiclass targets |
| Binary or multiclass prediction | `from target_encoding import TargetEncodingClassifier` | Original labels or probabilities ordered by `classes_` |
| Numeric prediction | `from target_encoding import TargetEncodingRegressor` | One value per sample |
| Ranking with right censoring | `from target_encoding.survival import SurvivalRanker` | Higher scores indicate earlier events |

## What changed in 2.0

Across ten selected AMLB tasks per group, the binary classifier improved median ROC AUC by 0.0171 over 1.2.0 and the regressor reduced median relative RMSE by 20.8%. Multiclass log loss fell by a median 29.5% compared with a one-step model. These comparisons use separate references. Tree ensembles usually performed better in the same experiment. See [fold results, settings and limitations](experiments/v2/README.md).

## Choose the number of threads

All four estimators accept `n_jobs`. Use `n_jobs=4` to allow up to four threads or `-1` to use the available CPU count as the limit.

```python
model = TargetEncodingClassifier(n_jobs=4).fit(X_train, y_train)
```

The default (`None`) uses one thread unless a joblib context specifies a different count. Small inputs run sequentially when scheduling would cost more than the calculation. When parallelizing a grid search or outer folds, set the inner estimator to `n_jobs=1`. In `make_target_pipeline`, an explicit `n_jobs` applies only to the cloned encoder. See [parallel execution](docs/algorithms.md#parallel-execution) for details.

## Combine features

Two columns can carry useful information together even if each looks uninformative on its own. Add a table for their joint values with the same parameter on all four estimators.

```python
from target_encoding import TargetEncoder

encoder = TargetEncoder(max_bins=4, interactions=[(0, 1), (2, 3)])
encoded = encoder.fit_transform(X_train, y_train)
print(encoder.get_feature_names_out()[-2:])  # x0 & x1, x2 & x3
```

With named columns use `interactions=[("city", "age")]`. Each row is grouped by city and the bin of its age. The original columns stay in place. Groups may contain more than two columns. The default is `None`. Use `"pairwise"` for all pairs on small tables. With 45 columns this adds 990 candidates, so compare a short list on held-out data first. [How joint features work](docs/algorithms.md#joint-features)

### Let the estimator choose pairs

```python
model = TargetEncodingClassifier(
    interactions="auto", max_interactions=3, interaction_alpha=20
).fit(X_train, y_train)

for pair, gain in zip(model.interactions_, model.interaction_scores_):
    print(pair, gain)
```

The same options work with the regressor, encoder and survival ranker. Automatic selection keeps at most one pair by default. A pair must improve the estimated squared error over both individual columns and the global mean. Gains are screening scores on training data. Check performance on separate rows. For the encoder, automatic columns represent ranks and may contain different pairs across folds. Use explicit pairs when column identity matters. [Selection details](docs/algorithms.md#automatic-pair-selection)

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
3. Fit `TargetEncodingClassifier` or `TargetEncodingRegressor` directly. Each step ranks columns by the variance of their group estimates on training rows. The selected columns and their estimates stay fixed for future rows.

For a one-step classifier, if three selected columns yield 0.75, 0.30 and 0.45, their mean is 0.50. The binary classifier returns probabilities `[0.50, 0.50]` and breaks a tie in favor of class 0. A column with high spread can still be noisy, particularly when categories are rare. Compare alternatives on held-out data.

The iterative classifier adds corrections to class scores, then normalizes them into probabilities. The regressor starts at the training mean and fits the remaining errors. See [the worked regression step and survival calculations](docs/algorithms.md).

### Defaults by task

| Class and target | Smoothing | Bins | Training |
| --- | ---: | --- | --- |
| Encoder, binary | 10 | 30 uniform | Nested (3, 3) |
| Encoder, multiclass | 5 | 16 quantile | 5 folds |
| Encoder, regression | 10 | 30 quantile | 5 folds |
| Classifier | 10 | 4, 8, 16 quantile | 12 steps, 10 features, learning rate 0.8 |
| Regressor | 10 | 8, 16, 32 quantile | 24 steps, 3 features, learning rate 0.5 |
| SurvivalRanker | 10 | 4 quantile | One residual step, up to 25 features |

`TargetEncoder` resolves `alpha=None`, `max_bins=None`, `binning="auto"` and `split="auto"` at fit time. Inspect `alpha_`, `max_bins_`, `binning_` and `split_` after fitting. Binary training sets with fewer than nine rows use up to five ordinary folds. Cross-fitting requires at least two rows. Numeric targets containing only 0 and 1 use binary settings. Set `target_type="continuous"` for numerical responses or `"multiclass"` for integer class codes. String labels are inferred.

### Parameter reference

| Setting | Behavior |
| --- | --- |
| `alpha=10` | Weight of the global mean. Zero uses the raw group mean. |
| `max_bins=30`, `binning="uniform"` | Numeric columns with at least this many unique values use histogram edges and NumPy digitization, preserving the legacy upper endpoint convention. |
| `binning="quantile"` | Numeric columns with more than `max_bins` values use quantile boundaries learned from training rows. Duplicate boundaries are merged. |
| `split=(5,)` | Each row is encoded using the other four folds. A scikit-learn splitter can replace the integer. |
| `split=(3, 3)` | Historical default. Each of three outer blocks is encoded independently using three inner folds within that block. Each row uses about 2/9 of the data. |
| `split=()` | Encode the same rows used to compute the means. This can leak labels during training. |

Use a two-dimensional array in the same column order at fit and prediction time. Missing inputs form a separate group. Unseen values use the training prior. For mixed input, use a pandas or Polars table so numeric columns retain their types. Each validation row must occur exactly once. Splitters such as `TimeSeriesSplit` leave some rows uncovered and require a separate time-aware workflow.

`transform_train(X, y)` and `fit_transform(X, y)` are equivalent. `transform_test(X)` and `transform(X)` both use the full training statistics. Calling `fit(X, y).transform(X)` bypasses cross-fitting.

## Pipeline extensions

The default `make_target_pipeline()` uses the settings from the manual Ridge example. It accepts a built-in model name, a cloneable estimator or an installed plugin.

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
