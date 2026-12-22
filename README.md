# Target encoding

[![PyPI version](https://img.shields.io/pypi/v/target-encoding?logo=pypi&logoColor=white)](https://pypi.org/project/target-encoding/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://pypi.org/project/target-encoding/#description)
[![Total downloads](https://img.shields.io/pepy/dt/target-encoding?color=0d9488&label=total%20downloads)](https://pepy.tech/projects/target-encoding)
[![Monthly downloads](https://img.shields.io/pypi/dm/target-encoding?color=0d9488)](https://pypistats.org/packages/target-encoding)
[![GitHub stars](https://img.shields.io/github/stars/KirillTushin/target_encoding?style=flat&logo=github&color=e3a008)](https://github.com/KirillTushin/target_encoding/stargazers)
[![MIT license](https://img.shields.io/github/license/KirillTushin/target_encoding)](https://github.com/KirillTushin/target_encoding/blob/master/LICENSE.md)

**Encode a category with the mean of its target.** A city becomes a purchase rate, a product becomes an average price, and a numeric interval becomes a group of similar observations. For every training row, `TargetEncoder` estimates the mean using other folds. For future predictions, it uses the full training set.

[Quick start](#quick-start) · [Worked example](#how-the-numbers-are-calculated) · [Parameters](#parameter-reference) · [Benchmarks](#benchmark-results) · [Migration](https://github.com/KirillTushin/target_encoding/blob/master/docs/migration.md) · [CI](https://github.com/KirillTushin/target_encoding/actions)

## Install

Install the latest published version from PyPI with Python 3.9 or later.

```sh
python -m pip install target-encoding
```

This guide covers **2.0.0**. For a local checkout, run `python -m pip install .` at the repository root. The PyPI badge shows the latest published version. The core dependencies are NumPy, scikit-learn and joblib. See [offline installation and optional integrations](https://github.com/KirillTushin/target_encoding/blob/master/docs/migration.md#optional-integrations).

## Quick start

Use `fit_transform` on training rows. Use `transform` on new rows, including validation and test data.

```python
from target_encoding import TargetEncoder

cities = [["Rome"], ["Paris"], ["Rome"], ["Paris"], ["Rome"], ["Paris"]]
purchases = [0, 1, 0, 1, 1, 1]

encoder = TargetEncoder(alpha=2, split=3)
train = encoder.fit_transform(cities, purchases)
future = encoder.transform([["Rome"], ["Paris"], ["Tokyo"]])

print(train.ravel().round(3))    # [0.625 0.875 0.625 0.875 0.25  0.75 ]
print(future.ravel().round(3))   # [0.467 0.867 0.667]
print(encoder.target_mean_)      # 0.6666666666666666
```

Rome has one purchase in three visits. With two extra observations at the overall rate of 4/6, its smoothed value is (1 + 2 × 4/6) / 5 ≈ **0.467**. Tokyo has no history, so it receives the training mean. Rows from the same city can have different training encodings because they were held out in different folds.

**Keep the encoder inside the pipeline during cross-validation.** Calling `fit(X, y).transform(X)` lets a row influence its own training feature. Precomputing the encodings before an outer validation split can also leak labels.

| Goal | Import | Output |
| --- | --- | --- |
| Features for another model | `from target_encoding import TargetEncoder` | One column per feature, or per feature and class for multiclass targets |
| Binary or multiclass prediction | `from target_encoding import TargetEncodingClassifier` | Original labels or probabilities ordered by `classes_` |
| Numeric prediction | `from target_encoding import TargetEncodingRegressor` | One value per sample |
| Ranking with right censoring | `from target_encoding.survival import SurvivalRanker` | Higher scores indicate earlier events |

## How the numbers are calculated

### Three ways to encode a city

Each row is one visit. A purchase is 1 and a visit without a purchase is 0. The final column uses all nine visits to illustrate the arithmetic. The training calculation below holds out each row.

| Encoding | Columns per city feature | What a value means |
| --- | ---: | --- |
| Integer code | 1 | An arbitrary category ID |
| One-hot | One per city | Whether this visit belongs to each city |
| Target mean | 1 for a binary target | The purchase rate among visits to the same city |

The one-hot columns follow the order Moscow, New York, Rome.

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

For a category `c`, divide the sum of its targets by its number of observations. For binary values, this gives the fraction of positive outcomes.

> **ȳ<sub>c</sub> = sum of targets in group c / number of rows in group c**

| City | Purchases | Visits | Calculation |
| --- | ---: | ---: | --- |
| Rome | 1 | 3 | 1 / 3 ≈ 0.333 |
| Moscow | 3 | 4 | 3 / 4 = 0.750 |
| New York | 2 | 2 | 2 / 2 = 1.000 |
| All cities | 6 | 9 | 6 / 9 ≈ 0.667 |

A split at 0.5 illustrates how the encoding changes the groups.

| Encoding | Values ≤ 0.5 | Purchases | Values > 0.5 | Purchases |
| --- | --- | ---: | --- | ---: |
| Integer code | Moscow | 3 / 4 | New York, Rome | 3 / 5 |
| Target mean | Rome | 1 / 3 | Moscow, New York | 5 / 6 |

With mean encoding, the two cities with higher purchase rates fall on the same side of the threshold. This separation is measured on the rows that supplied the answers. Its usefulness must be tested on new visits.

### Give small groups less influence

A single purchase in a new city gives a raw rate of 100%. Smoothing pulls this estimate toward the overall training mean. With more observations, the city earns more weight.

> **E(c) = (n<sub>c</sub> × ȳ<sub>c</sub> + α × μ) / (n<sub>c</sub> + α)**

| Symbol | Meaning |
| --- | --- |
| *n*<sub>c</sub> | Number of fitting rows for the category or bin |
| *ȳ*<sub>c</sub> | Mean target in that group |
| *μ* | Mean target across all fitting rows |
| *α* | Weight of the overall mean, expressed as extra observations |

In code, the estimate is `(group_sum + alpha * global_mean) / (count + alpha)`. An unseen category always receives the overall mean, including when `alpha=0`. A missing input is a group of its own if it occurred during fitting.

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

With `split=(5,)`, divide the training rows into five blocks. Each round estimates the group means, global mean and numeric bin boundaries on the four **Fit** blocks. It writes encodings for the remaining block. The output keeps the original row order.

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

### One split or two?

The historical binary default `split=(3, 3)` divides the rows into three blocks, then cross-fits **inside each block**. For the first visit in Moscow, the source of the estimate changes as follows, still with `alpha=0`.

| Call or split | Rows supplying statistics for visit 1 | Moscow values | Result |
| --- | --- | --- | ---: |
| `split=()` | 1–9, including visit 1 | 1, 0, 1, 1 | 0.75 |
| `split=3` | 4–9 | 1, 1 | 1.00 |
| `split=(3, 3)` | 2 and 3 | 0 | 0.00 |
| `transform` on a future Moscow visit | 1–9 after fitting | 1, 0, 1, 1 | 0.75 |

Nested splitting uses fewer examples per estimate. For performance evaluation, hold out the outer validation rows before computing any training encodings. In each outer round, fit the encoder and the downstream model together on the outer training rows.

### Beyond binary targets

Regression averages a numeric response directly. For multiclass targets the encoder averages an indicator for each class. If a group has two blue, one green and one red observation, its unsmoothed output in sorted class order is `[0.50, 0.25, 0.25]`. Every class uses its own training frequency for smoothing.

> **P(k | c) = (n<sub>c,k</sub> + α × p<sub>k</sub>) / (n<sub>c</sub> + α)**

Here *n*<sub>c,k</sub> counts rows of class *k* in group *c*, and *p*<sub>k</sub> is the frequency of class *k* in the fitting rows. Pass `target_type="multiclass"` for integer class codes. Inspect `classes_` to read the output order.

### From columns to a prediction

There are three ways to use the encoded matrix.

1. Pass the encoded columns to another estimator. The Ridge example learns a weight per column.
2. Combine the encodings with original numeric features. Compute both sets inside each training fold.
3. Fit `TargetEncodingClassifier` or `TargetEncodingRegressor` directly. Each step ranks columns by the variance of their group estimates on training rows. The selected columns and their estimates stay fixed for future rows.

For a one-step classifier, if three selected columns yield 0.75, 0.30 and 0.45, their mean is 0.50. The binary classifier returns probabilities `[0.50, 0.50]` and breaks a tie in favor of class 0. A column with high spread can still be noisy, particularly when categories are rare. Compare alternatives on held-out data.

The iterative classifier adds corrections to class scores, then normalizes them into probabilities. The regressor starts at the training mean and fits the remaining errors. See [the worked regression step and survival calculations](https://github.com/KirillTushin/target_encoding/blob/master/docs/algorithms.md).

## Compare encoded and raw features

The original example compares a random forest on raw features with one on encoded features. Here we also give a third forest both sets of columns and score the standalone classifier. All four models see the same training and test rows.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from target_encoding import TargetEncoder, TargetEncodingClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
encoder = TargetEncoder(split=5)
train_te = encoder.fit_transform(X_train, y_train)
test_te = encoder.transform(X_test)

for name, train, test in [
    ("Raw", X_train, X_test),
    ("Encoded", train_te, test_te),
    ("Both", np.c_[X_train, train_te], np.c_[X_test, test_te]),
]:
    forest = RandomForestClassifier(n_estimators=100, random_state=42)
    scores = forest.fit(train, y_train).predict_proba(test)[:, 1]
    print(name, roc_auc_score(y_test, scores))

model = TargetEncodingClassifier().fit(X_train, y_train)
print("Standalone", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
```

This is a usage example on one split. The following snippets reuse its train and test arrays. For comparisons across tasks, see the [benchmark results](#benchmark-results).

## Combine features

Two columns can carry useful information together even if each looks uninformative on its own. Add a table for their joint values with the same parameter on all four estimators.

```python
from target_encoding import TargetEncoder

encoder = TargetEncoder(max_bins=4, interactions=[(0, 1), (2, 3)])
encoded = encoder.fit_transform(X_train, y_train)
print(encoder.get_feature_names_out()[-2:])  # x0 & x1, x2 & x3
```

With named columns use `interactions=[("city", "age")]`. Each row is grouped by city and the bin of its age. The original columns stay in place. Groups may contain more than two columns. The default is `None`. Use `"pairwise"` for all pairs on small tables. With 45 columns this adds 990 candidates, so compare a short list on held-out data first. [How joint features work](https://github.com/KirillTushin/target_encoding/blob/master/docs/algorithms.md#joint-features)

### Let the estimator choose pairs

```python
model = TargetEncodingClassifier(
    interactions="auto", max_interactions=3, interaction_alpha=20
).fit(X_train, y_train)

for pair, gain in zip(model.interactions_, model.interaction_scores_):
    print(pair, gain)
```

The same options work with the regressor, encoder and survival ranker. Automatic selection keeps at most one pair by default. A pair must improve the estimated squared error over both individual columns and the global mean. Gains are screening scores on training data. Check performance on separate rows. For the encoder, automatic columns represent ranks and may contain different pairs across folds. Use explicit pairs when column identity matters. [Selection details](https://github.com/KirillTushin/target_encoding/blob/master/docs/algorithms.md#automatic-pair-selection)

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

## Pipeline extensions

The default `make_target_pipeline()` uses the settings from the manual Ridge example. It accepts a built-in model name, a cloneable estimator or an installed plugin.

```python
from target_encoding import make_target_pipeline

model = make_target_pipeline("ridge", include_input=True)
model.fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict(X_test)))
```

With `include_input=True`, two scalers learn from the raw numeric features and their out-of-fold encodings respectively. Ridge receives both blocks. Use the default `False` for string categories. With the default configuration, the encoding step uses five shuffled folds, seed 17, six quantile bins and smoothing weight 30. Fitting requires at least five training rows in each outer fold.

Use `"logistic"` for logistic regression, pass a cloneable estimator directly, or [register a plugin](https://github.com/KirillTushin/target_encoding/blob/master/docs/plugins.md). Built-in names require no additional packages.

## Choose the number of threads

All four estimators accept `n_jobs`. Use `n_jobs=4` to allow up to four threads or `-1` to use the available CPU count as the limit.

```python
model = TargetEncodingClassifier(n_jobs=4).fit(X_train, y_train)
```

The default (`None`) uses one thread unless a joblib context specifies a different count. Small inputs run sequentially when scheduling would cost more than the calculation. When parallelizing a grid search or outer folds, set the inner estimator to `n_jobs=1`. In `make_target_pipeline`, an explicit `n_jobs` applies only to the cloned encoder. See [parallel execution](https://github.com/KirillTushin/target_encoding/blob/master/docs/algorithms.md#parallel-execution) for details.

## Defaults by task

| Class and target | Smoothing | Bins | Training |
| --- | ---: | --- | --- |
| Encoder, binary | 10 | 30 uniform | Nested (3, 3) |
| Encoder, multiclass | 5 | 16 quantile | 5 folds |
| Encoder, regression | 10 | 30 quantile | 5 folds |
| Classifier | 10 | 4, 8, 16 quantile | 12 steps, 10 features, learning rate 0.8 |
| Regressor | 10 | 8, 16, 32 quantile | 24 steps, 3 features, learning rate 0.5 |
| SurvivalRanker | 10 | 4 quantile | One residual step, up to 25 features |

`TargetEncoder` resolves `alpha=None`, `max_bins=None`, `binning="auto"` and `split="auto"` at fit time. Inspect `alpha_`, `max_bins_`, `binning_` and `split_` after fitting. Binary training sets with fewer than nine rows use up to five ordinary folds. Cross-fitting requires at least two rows. Numeric targets containing only 0 and 1 use binary settings. Set `target_type="continuous"` for numerical responses or `"multiclass"` for integer class codes. String labels are inferred. For binary string labels or explicit binary mode, the encoder returns the rate of the second sorted label. `target_mean_` stores the full-training fallback. Multiclass outputs follow `classes_` within each feature. Generated names use suffixes such as `__2` to resolve collisions.

## Parameter reference

| Setting | Behavior |
| --- | --- |
| `n_jobs=None` | Follow the joblib context, normally one worker. Use `-1` to allow all CPUs. |
| `alpha=10` | Weight of the global mean. Zero uses the raw group mean. |
| `max_bins=30`, `binning="uniform"` | Numeric columns with at least this many unique values use histogram edges and NumPy digitization, preserving the legacy upper endpoint convention. |
| `binning="quantile"` | Numeric columns with more than `max_bins` values use quantile boundaries learned from training rows. Duplicate boundaries are merged. |
| `split=(5,)` | Each row is encoded using the other four folds. A scikit-learn splitter can replace the integer. |
| `split=(3, 3)` | Historical default. Each of three outer blocks is encoded independently using three inner folds within that block. Each row uses about 2/9 of the data. |
| `split=()` | Encode the same rows used to compute the means. This can leak labels during training. |

Use a two-dimensional array in the same column order at fit and prediction time. Missing inputs form a separate group. Unseen values use the training prior. For mixed input, use a pandas or Polars table so numeric columns retain their types. Each validation row must occur exactly once. Splitters such as `TimeSeriesSplit` leave some rows uncovered and require a separate time-aware workflow.

`transform_train(X, y)` and `fit_transform(X, y)` are equivalent. `transform_test(X)` and `transform(X)` both use the full training statistics. Calling `fit(X, y).transform(X)` bypasses cross-fitting.

## Benchmark results

We used 12 [TabArena](https://arxiv.org/abs/2506.16791) tasks for development. We then evaluated frozen settings on 30 different [AutoML Benchmark](https://jmlr.org/papers/v25/22-0493.html) tasks, using all ten official OpenML folds per task.

### Does the encoder help a linear model?

The table summarizes the **tested candidate settings**. We kept the previous binary defaults because the candidate did not improve median AUC.

| Encoder pipeline | Reference | Tasks improved | Median change |
| --- | --- | ---: | ---: |
| Binary + logistic regression | 1.2.0 | 5 / 10 | ROC AUC −0.00077 |
| Multiclass + logistic regression | scikit-learn TargetEncoder | 8 / 10 | Log loss −3.49% |
| Regression + Ridge | 1.2.0 | 8 / 10 | RMSE −1.73% |

### How competitive are the standalone models?

The standalone classifier improved median binary ROC AUC by 0.0171 over 1.2.0. The regressor reduced median relative RMSE by 20.8%. Multiclass log loss fell by a median 29.5% against a one-step model. The standalone models beat all four tree baselines on 2 of 30 tasks. On `credit-g` the classifier had the highest AUC and shortest fit time among the five local models. The table shows mean ROC AUC and median time per fold on one thread. Shared preprocessing is excluded.

| Local model | ROC AUC ↑ | Fit (ms) ↓ | Predict probabilities (ms) ↓ |
| --- | ---: | ---: | ---: |
| TargetEncodingClassifier | **0.79157** | **7.67** | 0.473 |
| CatBoost | 0.78695 | 40.95 | **0.159** |
| Random Forest | 0.78662 | 38.36 | 1.623 |
| XGBoost | 0.77833 | 14.46 | 0.286 |
| LightGBM | 0.77705 | 14.76 | 0.824 |

### How does TE compare with published AutoML runs?

On `credit-g`, standalone TE scored above the one-hour results for H2O AutoML (0.77886), auto-sklearn (0.77819) and FLAML (0.78776). AutoGluon scored 0.79552. On Mercedes-Benz, the TE regressor had lower RMSE than AutoGluon on all ten folds. H2O had the lowest average error among these systems.

**Across all 30 tasks**, standalone TE beat at least one of the four systems on three tasks. The best of the four scored higher on AUC or lower on loss on every task. These historical [AMLB 2023Q2 results](https://github.com/PGijsbers/amlb-results) use the same tasks, folds and metrics. Preprocessing, hardware and budgets differ. See the [complete comparison, timings and limitations](https://github.com/KirillTushin/target_encoding/blob/master/experiments/v2/AUTOML.md) for both time budgets.

[Protocol and limitations](https://github.com/KirillTushin/target_encoding/blob/master/experiments/v2/README.md) · [Per-fold results](https://github.com/KirillTushin/target_encoding/blob/master/experiments/v2/results/folds.csv) · [Earlier five-dataset comparison](https://github.com/KirillTushin/target_encoding/blob/master/experiments/README.md)

## Development

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

[Contributor guide](https://github.com/KirillTushin/target_encoding/blob/master/CONTRIBUTING.md) · [Release history](https://github.com/KirillTushin/target_encoding/blob/master/CHANGELOG.md) · [MIT license](https://github.com/KirillTushin/target_encoding/blob/master/LICENSE.md)

Created by Kirill Tushin.
