# Target encoding

[![PyPI version](https://img.shields.io/pypi/v/target-encoding?logo=pypi&logoColor=white)](https://pypi.org/project/target-encoding/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Total downloads](https://img.shields.io/pepy/dt/target-encoding?color=087970&label=total%20downloads)](https://pepy.tech/projects/target-encoding)
[![Monthly downloads](https://img.shields.io/pypi/dm/target-encoding?color=087970)](https://pypistats.org/packages/target-encoding)
[![GitHub stars](https://img.shields.io/github/stars/KirillTushin/target_encoding?style=flat&logo=github&color=52677a)](https://github.com/KirillTushin/target_encoding)
[![MIT license](https://img.shields.io/pypi/l/target-encoding)](https://github.com/KirillTushin/target_encoding/blob/master/LICENSE.md)

**Encode each category with its target mean.** A city becomes a purchase rate. A product becomes an average price. Each training row gets an estimate from other rows. Smoothing pulls rare categories toward the overall mean.

[Quick start](#quick-start) · [Worked example](#how-the-numbers-are-calculated) · [Recipes](docs/recipes.md) · [API](docs/reference.md) · [Benchmarks](#benchmark-results) · [Migration](docs/migration.md)

## Quick start

```sh
python -m pip install target-encoding
```

This checkout documents **2.0.0**. To try it before publication, run `python -m pip install .` at the repository root. PyPI lists the latest published version.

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

**Rome** has one purchase in three visits. **Paris** has three in three. **Tokyo** is new. With `alpha=2` each known city receives two extra visits at the overall purchase rate μ = 4/6.

> **E(city) = (purchases + α × μ) / (visits + α)**

| City | Observed rate | Smoothed estimate | New visit |
| --- | ---: | --- | ---: |
| Rome | 1 / 3 | (1 + 2 × 4/6) / 5 | **0.467** |
| Paris | 3 / 3 | (3 + 2 × 4/6) / 5 | **0.867** |
| Tokyo | Unseen | Training mean | **0.667** |

**Why do training rows look different?** `fit_transform` computes each row's value from other folds. `transform` uses the full training set. Fit the encoder inside the pipeline for each outer validation split. Calling `fit(X, y).transform(X)` on training data leaks labels.

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Encode categories and numeric bins | [`TargetEncoder`](docs/reference.md) |
| Learn joint means for pairs of features | [Manual or automatic pairs](docs/recipes.md#combine-features) |
| Predict a class or a number directly | [`TargetEncodingClassifier` and `TargetEncodingRegressor`](docs/reference.md#standalone-models) |
| Train with scikit-learn or extend the pipeline | [Recipes](docs/recipes.md) · [Plugins](docs/plugins.md) |
| Prepare tensors and DataFrames | [Optional integrations](docs/migration.md#optional-integrations) |
| Rank right-censored outcomes | [`SurvivalRanker`](docs/algorithms.md#right-censored-outcomes) |

## How the numbers are calculated

Follow nine visits from raw city names to a prediction. Expand any step for the calculations or read the [mathematical reference](docs/algorithms.md).

<details>
<summary><strong>1 · Compare integer codes, one-hot vectors and means</strong></summary>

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

</details>

<details>
<summary><strong>2 · Smooth rare categories and handle unseen cities</strong></summary>

A single purchase in a new city gives a raw rate of 100%. Smoothing pulls this estimate toward the overall training mean. With more observations, the city earns more weight.

> **E(c) = (n<sub>c</sub> × ȳ<sub>c</sub> + α × μ) / (n<sub>c</sub> + α)**

| Symbol | Meaning |
| --- | --- |
| *n*<sub>c</sub> | Number of fitting rows for the category or bin |
| *ȳ*<sub>c</sub> | Mean target in that group |
| *μ* | Mean target across all fitting rows |
| *α* | Weight of the overall mean, expressed as extra observations |

In code, the estimate is `(group_sum + alpha * global_mean) / (count + alpha)`. An unseen category always receives the overall mean, including when `alpha=0`. A missing input is a group of its own if it occurred during fitting.

For a second example, assume the wider training population has mean 0.60 and use *α* = 20. The six cities below are a subset of that population.

| City | Observations | Raw mean | Calculation | Smoothed |
| --- | ---: | ---: | --- | ---: |
| Moscow | 100 | 0.74 | (74 + 12) / 120 | 0.717 |
| New York | 50 | 0.66 | (33 + 12) / 70 | 0.643 |
| Beijing | 10 | 0.80 | (8 + 12) / 30 | 0.667 |
| Rome | 1 | 0.00 | (0 + 12) / 21 | 0.571 |
| Osaka | 5 | 1.00 | (5 + 12) / 25 | 0.680 |
| Seattle | 0 | unknown | training mean | 0.600 |

</details>

<details>
<summary><strong>3 · Trace a row through cross-fitting</strong></summary>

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

</details>

<details>
<summary><strong>4 · Compare ordinary and nested splits</strong></summary>

The historical binary default `split=(3, 3)` divides the rows into three blocks, then cross-fits **inside each block**. For the first visit in Moscow, the source of the estimate changes as follows, still with `alpha=0`.

| Call or split | Rows supplying statistics for visit 1 | Moscow values | Result |
| --- | --- | --- | ---: |
| `split=()` | 1–9, including visit 1 | 1, 0, 1, 1 | 0.75 |
| `split=3` | 4–9 | 1, 1 | 1.00 |
| `split=(3, 3)` | 2 and 3 | 0 | 0.00 |
| `transform` on a future Moscow visit | 1–9 after fitting | 1, 0, 1, 1 | 0.75 |

Nested splitting uses fewer examples per estimate. For performance evaluation, hold out the outer validation rows before computing any training encodings. In each outer round, fit the encoder and the downstream model together on the outer training rows.

</details>

<details>
<summary><strong>5 · Encode multiclass and numeric targets</strong></summary>

Regression averages a numeric response directly. For multiclass targets the encoder averages an indicator for each class. If a group has two blue, one green and one red observation, its unsmoothed output in sorted class order is `[0.50, 0.25, 0.25]`. Every class uses its own training frequency for smoothing.

> **P(k | c) = (n<sub>c,k</sub> + α × p<sub>k</sub>) / (n<sub>c</sub> + α)**

Here *n*<sub>c,k</sub> counts rows of class *k* in group *c*, and *p*<sub>k</sub> is the frequency of class *k* in the fitting rows. Pass `target_type="multiclass"` for integer class codes. Inspect `classes_` to read the output order.

</details>

<details>
<summary><strong>6 · Turn the encoded columns into a prediction</strong></summary>

There are three ways to use the encoded matrix.

1. Pass the encoded columns to another estimator. The Ridge example learns a weight per column.
2. Combine the encodings with original numeric features. Compute both sets inside each training fold.
3. Fit `TargetEncodingClassifier` or `TargetEncodingRegressor` directly. Each step ranks columns by the variance of their group estimates on training rows. The selected columns and their estimates stay fixed for future rows.

For a one-step classifier, if three selected columns yield 0.75, 0.30 and 0.45, their mean is 0.50. The binary classifier returns probabilities `[0.50, 0.50]` and breaks a tie in favor of class 0. A column with high spread can still be noisy, particularly when categories are rare. Compare alternatives on held-out data.

The iterative classifier adds corrections to class scores, then normalizes them into probabilities. The regressor starts at the training mean and fits the remaining errors. See [the worked regression step and survival calculations](docs/algorithms.md).

</details>

## Benchmark results

We used **12 of 51** [TabArena v0.1 tasks](https://papers.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html) for development and **30 of 104** [AutoML Benchmark tasks](https://jmlr.org/papers/v25/22-0493.html) for evaluation. Each evaluation task used all ten official OpenML folds. [Task selection and sources](experiments/v2/README.md#benchmark-sources)

### What changed for the encoder?

Each row summarizes ten tasks with a linear model trained on the encodings. The binary candidate fell short of the release criterion, so binary encoding keeps its 1.2.0 defaults.

| Pipeline | Reference encoder | Wins | Median change |
| --- | --- | ---: | ---: |
| Binary + logistic | 1.2.0 | 5 / 10 | AUC −0.00077 |
| Multiclass + logistic | scikit-learn | 8 / 10 | Log loss −3.49% |
| Regression + Ridge | 1.2.0 | 8 / 10 | RMSE −1.73% |

### When is the standalone model competitive?

The standalone models beat all four fixed tree baselines on **2 of 30 tasks**. On [credit-g](https://www.openml.org/t/168757) the classifier had the highest mean AUC and shortest median fit time. CatBoost predicted fastest. Timings use one thread on the same machine and exclude shared preprocessing.

| Local model | ROC AUC ↑ | Fit (ms) ↓ | Predict (ms) ↓ |
| --- | ---: | ---: | ---: |
| TE classifier | **0.79157** | **7.67** | 0.473 |
| CatBoost | 0.78695 | 40.95 | **0.159** |
| Random Forest | 0.78662 | 38.36 | 1.623 |
| XGBoost | 0.77833 | 14.46 | 0.286 |
| LightGBM | 0.77705 | 14.76 | 0.824 |

Against [published AMLB runs](https://github.com/PGijsbers/amlb-results), standalone TE beat at least one of AutoGluon, H2O AutoML, auto-sklearn and FLAML on **3 of 30 tasks**. At least one of the four scored better on each task. The archive covers 2023 versions with different hardware and preprocessing.

[All results](experiments/v2/README.md) · [AutoML comparison](experiments/v2/AUTOML.md) · [Fold scores](experiments/v2/results/folds.csv) · [Earlier experiment](experiments/README.md)

## Project

[Build the offline guide](CONTRIBUTING.md#documentation) to adjust smoothing and explore all 30 evaluation tasks by model and time budget.

[Notebook](experiments/Example%20of%20usage.ipynb) · [Contributing](CONTRIBUTING.md) · [CI](https://github.com/KirillTushin/target_encoding/actions) · [Release history](CHANGELOG.md) · [Cite this software](CITATION.cff) · [MIT license](LICENSE.md)

Created by [Kirill Tushin](https://github.com/KirillTushin).
