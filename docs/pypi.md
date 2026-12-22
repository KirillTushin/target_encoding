# Target encoding

[![PyPI version](https://img.shields.io/pypi/v/target-encoding?logo=pypi&logoColor=white)](https://pypi.org/project/target-encoding/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Total downloads](https://img.shields.io/pepy/dt/target-encoding?color=087970&label=total%20downloads)](https://pepy.tech/projects/target-encoding)
[![Monthly downloads](https://img.shields.io/pypi/dm/target-encoding?color=087970)](https://pypistats.org/packages/target-encoding)
[![GitHub stars](https://img.shields.io/github/stars/KirillTushin/target_encoding?style=flat&logo=github&color=52677a)](https://github.com/KirillTushin/target_encoding)
[![MIT license](https://img.shields.io/pypi/l/target-encoding)](https://github.com/KirillTushin/target_encoding/blob/master/LICENSE.md)

**Encode each category with its target mean.** A city becomes a purchase rate. A product becomes an average price. Each training row gets an estimate from other rows. Smoothing pulls rare categories toward the overall mean.

[Source and full guide](https://github.com/KirillTushin/target_encoding) · [Releases](https://github.com/KirillTushin/target_encoding/releases) · [Report an issue](https://github.com/KirillTushin/target_encoding/issues)

## Quick start

Install with `python -m pip install target-encoding`. This guide covers 2.0.0. The core requires Python 3.9+, NumPy, scikit-learn and joblib.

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

## Where do the numbers come from?

When predicting a new visit, combine the purchases for that city with `alpha` extra visits at the training rate μ. Here μ = 4/6 and α = 2.

> **E(city) = (purchases + α × μ) / (visits + α)**

| City | Purchases / visits | Calculation | Encoded |
| --- | ---: | --- | ---: |
| Rome | 1 / 3 | (1 + 2 × 4/6) / 5 | 0.467 |
| Paris | 3 / 3 | (3 + 2 × 4/6) / 5 | 0.867 |
| Tokyo | Unseen | 4 / 6 | 0.667 |

During training, `fit_transform` holds each row out while computing its encoding. Use `transform` for new rows. In cross-validation, fit the encoder inside the pipeline on each training split.

## Which estimator do I need?

| Goal | Class |
| --- | --- |
| Generate features for another model | `TargetEncoder` |
| Estimate class probabilities | `TargetEncodingClassifier` |
| Predict a numeric response | `TargetEncodingRegressor` |

Use `interactions=[(0, 1)]` to learn a joint mean from two columns or `interactions="auto"` to select pairs on the training data. Numeric columns can be binned. Unseen groups receive the fitted `target_mean_`.

## Evaluation

We developed settings on 12 of 51 [TabArena v0.1 tasks](https://papers.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html) and tested them on 30 of 104 [AutoML Benchmark tasks](https://jmlr.org/papers/v25/22-0493.html). Each test task used all ten official folds. The standalone models beat all four fixed tree baselines on two tasks. See the [project guide](https://github.com/KirillTushin/target_encoding#benchmark-results) for timings, baselines, limitations and the fold records.

Upgrading from 1.2.0? Retrain saved models. Use `TargetEncoder` for feature generation and the new classifier or regressor for predictions.
