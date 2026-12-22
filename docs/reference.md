# Estimator reference

[Overview](../README.md) · [Fit and predict](#fit-and-predict) · [Defaults](#defaults-by-task) · [Parameters](#encoder-parameters) · [Joint features](#joint-features)

## Fit and predict

Import the first three classes from `target_encoding`. The risk model lives in `target_encoding.survival`.

| Class | Training | Output on new rows |
| --- | --- | --- |
| `TargetEncoder` | `fit_transform(X, y)` | `transform(X)` returns numeric features |
| `TargetEncodingClassifier` | `fit(X, y)` | `predict(X)` gives labels, `predict_proba(X)` follows `classes_` |
| `TargetEncodingRegressor` | `fit(X, y)` | `predict(X)` gives one number per row |
| `SurvivalRanker` | `fit(X, y)` with event and time | `predict(X)` gives relative risk, higher means earlier events |

For labeled inputs, keep column names and order unchanged after fitting. Use `get_feature_names_out()` on the encoder to inspect the output schema.

## Defaults by task

| Class and target | Smoothing | Bins | Training |
| --- | ---: | --- | --- |
| Encoder, binary | 10 | 30 uniform | Nested `(3, 3)` |
| Encoder, multiclass | 5 | 16 quantile | 5 folds |
| Encoder, regression | 10 | 30 quantile | 5 folds |
| Classifier | 10 | 4, 8, 16 quantile | 12 steps, 10 features, learning rate 0.8 |
| Regressor | 10 | 8, 16, 32 quantile | 24 steps, 3 features, learning rate 0.5 |
| SurvivalRanker | 10 | 4 quantile | One residual step, up to 25 features |

`TargetEncoder` resolves `alpha=None`, `max_bins=None`, `binning="auto"` and `split="auto"` at fit time. Inspect `alpha_`, `max_bins_`, `binning_` and `split_` after fitting.

Binary training sets with fewer than nine rows use up to five ordinary folds. Cross-fitting requires at least two rows.

Numeric targets containing only 0 and 1 use binary settings. Set `target_type="continuous"` for numerical responses or `"multiclass"` for integer class codes. String labels are inferred. For binary string labels or explicit binary mode, the encoder returns the rate of the second sorted label.

`target_mean_` stores the full-training fallback. Multiclass outputs follow `classes_` within each feature. Generated names use suffixes such as `__2` to resolve collisions.

## Encoder parameters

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

## Joint features

| Setting | Effect |
| --- | --- |
| `interactions=None` | Only individual columns |
| `interactions=[(0, 1)]` | Add the mean for each joint category or pair of bins |
| `interactions="pairwise"` | Try every pair, up to 990 pairs for 45 inputs |
| `interactions="auto"` | Keep pairs with positive estimated gain over both individual features |
| `max_interactions=1` | Limit the number of automatically selected pairs |
| `interaction_alpha=None` | Use `max(alpha, 20)` for automatic pairs and `alpha` for explicit groups |

Automatic selection can choose different pairs in different folds. For stable column identities, pass explicit groups. [See the selection rule](algorithms.md#automatic-pair-selection) or [run a worked example](recipes.md#combine-features).

## Standalone models

`n_iter` sets the number of updates. A tuple of bin counts in `max_bins` cycles across steps. `used_features` limits the number of group estimates averaged per step. `learning_rate` scales each additive update. To see the arithmetic, read [one regression step](algorithms.md#a-regression-step) or [classification](algorithms.md#classification).

For the special case of survival data, see [right-censored outcomes](algorithms.md#right-censored-outcomes). To configure an estimator after the encoder, see [pipeline plugins](plugins.md).
