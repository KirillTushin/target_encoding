# Target encoding

[![PyPI version](https://img.shields.io/pypi/v/target-encoding?logo=pypi&logoColor=white)](https://pypi.org/project/target-encoding/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Total downloads](https://img.shields.io/pepy/dt/target-encoding?color=087970&label=total%20downloads)](https://pepy.tech/projects/target-encoding)
[![Monthly downloads](https://img.shields.io/pypi/dm/target-encoding?color=087970)](https://pypistats.org/packages/target-encoding)
[![GitHub stars](https://img.shields.io/github/stars/KirillTushin/target_encoding?style=flat&logo=github&color=52677a)](https://github.com/KirillTushin/target_encoding)
[![MIT license](https://img.shields.io/pypi/l/target-encoding)](https://github.com/KirillTushin/target_encoding/blob/master/LICENSE.md)

**Turn categories, numeric bins and pairs of features into target means in a scikit-learn pipeline.** A city becomes a purchase rate. A product becomes an average price. During cross-fitting, each training row gets its features from other folds to keep its own label out of the calculation.

**Try it in your browser** · [When two 50% averages hide a 90% purchase rate](https://kirilltushin.github.io/target_encoding/) · [Spot target leakage](https://kirilltushin.github.io/target_encoding/grouped.html) · [Compare 30 datasets](https://kirilltushin.github.io/target_encoding/benchmarks.html)

[Quick start](#quick-start) · [The math](#how-target-encoding-works) · [Cross-fitting](#why-training-values-differ) · [Models](#using-the-encoder) · [Parameters](#parameters) · [Benchmarks](#benchmarks)

## Quick start

```sh
python -m pip install target-encoding
```

This README covers **2.0.0**. To install this checkout, run `python -m pip install .` at the repository root. Python 3.9+, NumPy, scikit-learn and joblib are required.

Each row below represents a visit. A purchase is `1` and a visit without a purchase is `0`.

```python
from target_encoding import TargetEncoder

X = [
    ["Moscow"], ["New York"], ["Moscow"],
    ["Rome"], ["Rome"], ["Moscow"],
    ["New York"], ["Rome"], ["Moscow"],
]
y = [1, 1, 0, 1, 0, 1, 1, 0, 1]

encoder = TargetEncoder(alpha=3, split=3)
train = encoder.fit_transform(X, y)
future = encoder.transform([["Moscow"], ["New York"], ["Rome"], ["Tokyo"]])

print(future.ravel().round(3))  # [0.714 0.8   0.5   0.667]
```

| City | Purchases | Visits | Observed rate | Encoded value |
| --- | ---: | ---: | ---: | ---: |
| Moscow | 3 | 4 | 0.750 | **0.714** |
| New York | 2 | 2 | 1.000 | **0.800** |
| Rome | 1 | 3 | 0.333 | **0.500** |
| Tokyo | — | 0 | Unknown | **0.667** |

New York has a perfect record, but only two visits. Smoothing pulls its estimate toward the overall purchase rate. Tokyo has no history, so it gets the overall rate directly. [Try your own counts and smoothing weight](https://kirilltushin.github.io/target_encoding/calculator.html) in the browser and generate the matching Python code.

## How target encoding works

**1. Compute two averages.** Across all *N* visits, the average target is the overall purchase rate. For each city *c*, divide its purchase count by its visit count.

```math
\mu = \frac{\sum_{i=1}^{N} y_i}{N}
\qquad
\bar y_c = \frac{s_c}{n_c}
```

**2. Smooth small groups.** For a city with *s* purchases in *n* visits, `alpha` adds extra visits at the overall rate. This has the largest effect on cities with little history.

```math
\mathrm{TE}(c) = \frac{s_c + \alpha\mu}{n_c + \alpha}
```

**3. Calculate Moscow’s value.** Three of four visits to Moscow led to purchases. With `alpha=3` we add three visits at the overall purchase rate of 6 in 9.

```math
\mathrm{TE}(\text{Moscow}) =
\frac{3 + 3 \cdot (6/9)}{4 + 3}
= \frac{5}{7} \approx 0.714
```

Set `alpha=0` to use the raw mean for observed groups. An unseen group always receives the training mean, even with zero smoothing. Missing inputs form their own group if seen during fitting. Missing targets are invalid.

<details>
<summary><strong>Compare integer codes, one-hot encoding and target means</strong></summary>

The same three cities give three different representations. One-hot columns follow the order Moscow, New York, Rome.

| City | Integer code | One-hot vector | Raw target mean |
| --- | ---: | --- | ---: |
| Moscow | 0 | `1 0 0` | 0.750 |
| New York | 1 | `0 1 0` | 1.000 |
| Rome | 2 | `0 0 1` | 0.333 |

At a threshold of 0.5, integer codes separate Moscow from the other cities. Raw target means separate Rome, the city with the lowest observed purchase rate. The second split depends on the labels, so we need to evaluate it on held-out rows.

</details>

## Why training values differ

**Use `fit_transform(X, y)` for training and `transform(X_new)` for prediction.** A training row must not contribute its own answer to its feature. With `split=3` the encoder holds out one block at a time and computes the statistics on the other two. [Flip one label in your browser](https://kirilltushin.github.io/target_encoding/flip.html) to see which estimates change and rerun the check in Python.

| Rows encoded | Rows used for the means | Values in original order |
| --- | --- | --- |
| 1–3 | 4–9 | 0.800 · 0.750 · 0.800 |
| 4–6 | 1–3 and 7–9 | 0.500 · 0.500 · 0.667 |
| 7–9 | 1–6 | 0.750 · 0.600 · 0.667 |

For **visit 1**, we use rows 4–9. Both Moscow visits in that subset were purchases. Across all six rows there were four purchases.

```math
\mathrm{TE}_{\text{fold 1}}(\text{Moscow}) =
\frac{2 + 3 \cdot (4/6)}{2 + 3} = 0.800
```

For a **new visit**, the fitted encoder uses all nine training rows. That gives Moscow **0.714** again. Calling `fit(X, y).transform(X)` on the training set bypasses cross-fitting and can leak labels.

**What if several rows share one label?** Two items in the same order share a delivery outcome. If one item stays in training, the order ID can reveal the answer for its partner. [Switch between item and order splits](https://kirilltushin.github.io/target_encoding/grouped.html) or [run grouped cross-fitting in Colab](https://colab.research.google.com/github/KirillTushin/target_encoding/blob/master/examples/grouped.ipynb).

<details>
<summary><strong>How the binary default differs from the example</strong></summary>

The example uses `split=3` to make each calculation visible. For binary targets with at least nine rows, the default `split=(3, 3)` first divides the data into three blocks, then cross-fits **inside each block**. The first visit gets a different estimate because the training subset changes.

| Setting | Rows supplying statistics for visit 1 | Value |
| --- | --- | ---: |
| `split=3` | 4–9 | 0.800 |
| `split=(3, 3)` | 2 and 3 | 0.375 |
| `split=()` | 1–9, including visit 1 | 0.714 |

All three rows use `alpha=3`. The empty tuple explicitly enables in-sample encoding. For smaller binary datasets the default uses up to five ordinary folds. Cross-fitting needs at least two rows.

</details>

## Using the encoder

| Goal | Class | Output |
| --- | --- | --- |
| Create features for another model | `TargetEncoder` | One column per feature, or per feature and class |
| Classify rows | `TargetEncodingClassifier` | Labels or class probabilities |
| Predict a number | `TargetEncodingRegressor` | One prediction per row |

### A scikit-learn pipeline

Using the same nine visits, let logistic regression learn a weight for the encoded city. In cross-validation, fit the entire pipeline inside each training split.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from target_encoding import TargetEncoder

model = make_pipeline(
    TargetEncoder(alpha=3, split=3),
    LogisticRegression(),
)
model.fit(X, y)
probabilities = model.predict_proba([["Rome"], ["Tokyo"]])[:, 1]
```

### Combinations of features

A city can have different purchase rates on weekdays and weekends. Add one column for their joint mean. When one input is numeric, the combination uses its bin.

```python
from target_encoding import TargetEncoder

days = ["weekend", "weekday", "weekday"] * 3
visits = [city + [day] for city, day in zip(X, days)]
pairs = TargetEncoder(interactions=[(0, 1)], split=3)
features = pairs.fit_transform(visits, y)
print(features.shape)  # (9, 3)
```

The three output columns encode the city, the day type and their combination. An unseen pair gets the training mean. For a DataFrame, use names such as `interactions=[("city", "age")]`. Set `interactions="auto"` to search for useful pairs.

**Try a case where only the pair helps.** In a simulated store, the purchase rate is 50% in each region and 50% for each day type. On weekends it reaches 90% in the North and falls to 10% in the South. [Explore the four cells](https://kirilltushin.github.io/target_encoding/) or [run the experiment in Colab](https://colab.research.google.com/github/KirillTushin/target_encoding/blob/master/examples/pairs.ipynb) to see what happens when the pattern disappears.

<details>
<summary><strong>Automatic selection and sparse combinations</strong></summary>

Use `interactions="pairwise"` for every pair or `"auto"` to search within each training fold. Automatic selection ranks eligible features on at most 4,096 rows and tests pairs among the top 24. It compares each pair with its stronger individual feature. Here *G* is the reduction in leave-one-out squared error relative to the global mean.

```math
\Delta_{a,b} = G_{a,b} - \max(0, G_a, G_b)
```

Only positive gains qualify. `max_interactions` defaults to one. Automatic pairs use at least 20 units of smoothing unless you set `interaction_alpha`.

The encoder stores automatic features by rank. Different folds may select different pairs. Use explicit groups when column identity matters. Inspect `interactions_` and `interaction_scores_` after fitting.

</details>

<details>
<summary><strong>Regression and multiclass targets</strong></summary>

Regression averages the numeric response directly. Multiclass encoding averages one indicator per class. For each class *k*, add its overall frequency weighted by `alpha` to its count in the group.

```math
\widehat P(y=k \mid c) =
\frac{n_{c,k}+\alpha p_k}{n_c+\alpha}
```

Two blue, one green and one red observation give the unsmoothed vector `[0.50, 0.25, 0.25]`. For unseen groups the vector is the fitted class distribution. The encoder exposes its fallback as `target_mean_`.

Automatic mode infers the target type from all training labels before splitting. It treats strings as class labels and numeric values limited to 0 and 1 as binary. Set `target_type="multiclass"` for integer class codes or `target_type="continuous"` to keep regression settings even when a training sample contains only zeros and ones.

</details>

<details>
<summary><strong>Standalone models and right-censored outcomes</strong></summary>

The classifier and regressor use group statistics directly. By default, each step selects the features whose group estimates vary most across training rows. The selected columns stay fixed at prediction time.

With `n_iter=1`, the classifier averages the selected class probabilities. At its default learning rate, the regressor moves halfway from the training mean toward the average of its selected group estimates. Set `n_iter=1, learning_rate=1` to reach that average in a single step.

```python
from target_encoding import TargetEncodingClassifier, TargetEncodingRegressor

classifier = TargetEncodingClassifier().fit(X, y)
labels = classifier.predict([["Rome"], ["Tokyo"]])

prices = [115, 145, 125, 90, 75, 120, 150, 100, 110]
regressor = TargetEncodingRegressor().fit(X, prices)
estimates = regressor.predict([["Rome"], ["Tokyo"]])
```

The iterative regressor starts at the training mean. It computes the remaining error, then encodes that error for each selected feature. At step *t*, the model averages these estimates over its selected features *S*. The learning rate η scales the correction.

```math
r_i^{(t)} = y_i - F_{t-1}(x_i)
```

```math
F_t(x) = F_{t-1}(x) +
\frac{\eta}{|S_t|}\cdot\sum_{j\in S_t}\mathrm{TE}_{r^{(t)},j}(x_j)
```

For classification, the iterative model starts from log class frequencies, applies bounded corrections to each class score and converts scores to probabilities with softmax.

```math
P(y=k \mid x) = \frac{\exp F_k(x)}{\sum_j \exp F_j(x)}
```

For right-censored observations, import `SurvivalRanker` from `target_encoding.survival`. Pass a two-column target with the event indicator first and elapsed time second. A larger score indicates greater risk of an early event.

</details>

## Parameters

Use `alpha` for smoothing, `max_bins` and `binning` for numeric intervals, and `split` for cross-fitting. The encoder learns its bin boundaries on each fitting subset. `interactions` is off by default.

All estimators accept `n_jobs`. The default follows joblib, typically one thread. Use `-1` to allow all CPUs or `1` when parallelizing outer folds.

### Defaults by task

| Estimator | Smoothing | Numeric bins | Training |
| --- | ---: | --- | --- |
| Binary encoder | 10 | 30 uniform | Nested `(3, 3)` |
| Multiclass encoder | 5 | 16 quantile | 5 folds |
| Regression encoder | 10 | 30 quantile | 5 folds |
| Classifier | 10 | 4, 8, 16 quantile | 12 steps, 10 features, rate 0.8 |
| Regressor | 10 | 8, 16, 32 quantile | 24 steps, 3 features, rate 0.5 |

Inspect `alpha_`, `max_bins_`, `binning_` and `split_` after fitting. Keep the same column order at prediction time.

<details>
<summary><strong>DataFrames, tensors and plugins</strong></summary>

Use a pandas or Polars table to preserve mixed column types. The default output is a dense NumPy matrix. Call `get_feature_names_out()` to inspect column names. With a compatible scikit-learn version, use `set_output(transform="pandas")` or `set_output(transform="polars")`. Convert cross-fitted features to tensors with `torch.as_tensor` or `tf.convert_to_tensor`.

**TensorFlow 2.22.1 compatibility.** With NumPy 2.6.0, TensorFlow can fail to import with an `_tf_api_names` error. For this combination, use a separate Python 3.12 environment with `python -m pip install "target-encoding[neural]==2.0.0" "numpy<2.6"`. The NumPy constraint applies only to this optional integration.

The factory `make_target_pipeline` accepts `"ridge"`, `"logistic"`, a cloneable estimator or an installed plugin. Its default encoder uses five shuffled folds, six quantile bins and smoothing weight 30. Supply your own `encoder` to change this. Set `include_input=True` to combine standardized numeric inputs and encodings.

A plugin exposes a zero-argument factory returning an unfitted scikit-learn estimator. Register it in the extension package's `pyproject.toml`.

```toml
[project.entry-points."target_encoding.estimators"]
extra-trees = "my_models:extra_trees"
```

Import `available_estimators` from `target_encoding.plugins` to list registered names. Selecting an installed plugin runs its factory.

</details>

## Benchmarks

We used 12 [TabArena](https://papers.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html) tasks for development. We froze the settings after the first ten and checked them on the remaining two. We then evaluated the frozen settings on 30 separate [AutoML Benchmark](https://jmlr.org/papers/v25/22-0493.html) tasks using all ten official OpenML folds per task.

**Encoder quality.** Each row summarizes ten tasks. We kept the previous binary defaults because the candidate did not improve median AUC.

| Pipeline | Reference encoder | Wins | Median change |
| --- | --- | ---: | ---: |
| Binary + logistic regression | 1.2.0 | 5 / 10 | AUC −0.00077 |
| Multiclass + logistic regression | scikit-learn | 8 / 10 | Log loss −3.49% |
| Regression + Ridge | 1.2.0 | 8 / 10 | RMSE −1.73% |

**Standalone quality and speed.** Our models beat all four tree baselines on **2 of 30 tasks**. On [credit-g](https://www.openml.org/t/168757), the classifier had the highest mean AUC and shortest median fit time among five fixed configurations. Times are milliseconds per fold on one thread, excluding shared preprocessing.

| Model | ROC AUC ↑ | Fit (ms) ↓ | Predict (ms) ↓ |
| --- | ---: | ---: | ---: |
| TargetEncodingClassifier | **0.79157** | **7.67** | 0.473 |
| CatBoost | 0.78695 | 40.95 | **0.159** |
| Random Forest | 0.78662 | 38.36 | 1.623 |
| XGBoost | 0.77833 | 14.46 | 0.286 |
| LightGBM | 0.77705 | 14.76 | 0.824 |

Against [archived AMLB 2023Q2 results](https://github.com/PGijsbers/amlb-results), standalone TE beat at least one of AutoGluon, H2O AutoML, auto-sklearn and FLAML on **3 of 30 tasks**. The best of the four scored better on each task. Hardware and preprocessing differed across studies.

[Compare all 30 tasks fold by fold](https://kirilltushin.github.io/target_encoding/benchmarks.html) or see the [protocol, scores and reproduction commands](https://github.com/KirillTushin/target_encoding/blob/master/experiments/v2/RESULTS.md).

## Upgrading from 1.2

Retrain existing models and regenerate training features. Use `TargetEncoder` for feature generation and `TargetEncodingClassifier` or `TargetEncodingRegressor` for prediction. The old `TargetEncoderClassifier` and `TargetEncoderRegressor` names remain available.

For `TargetEncoder.fit`, rename the keyword arguments `dataset` and `target_array` to `X` and `y`. Positional calls still work. Replace `transform_train` with `fit_transform` and `transform_test` with `transform`.

---

Created by [Kirill Tushin](https://github.com/KirillTushin) · [Releases](https://github.com/KirillTushin/target_encoding/releases) · [Issues](https://github.com/KirillTushin/target_encoding/issues) · [MIT license](https://github.com/KirillTushin/target_encoding/blob/master/LICENSE.md)
