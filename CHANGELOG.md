# Release history

[Overview](README.md) · [Migration](README.md#upgrading-from-12) · [Evaluation](experiments/v2/RESULTS.md)

## 2.0.0

The new release separates feature generation from prediction. Choose a [workflow](README.md#using-the-encoder), then check the [defaults for your target](README.md#defaults-by-task).

### Upgrading from 1.2.0

Retrain existing models and regenerate training features after upgrading. The [migration guide](README.md#upgrading-from-12) lists the compatibility names and method changes.

- Use `TargetEncoder` for feature generation. The new `TargetEncodingClassifier` and `TargetEncodingRegressor` expose predictor methods only. The previous `TargetEncoderClassifier` and `TargetEncoderRegressor` remain available for compatibility.
- The encoder resolves defaults from the target. Binary encoding retains the historical settings. Regression and multiclass encoding use quantile bins and five folds when enough rows are available.
- Use `fit(X, y)`, `fit_transform(X, y)` and `transform(X)`. The legacy `transform_train` and `transform_test` methods remain available. Only `split=()` explicitly requests in-sample encodings. An empty list raises an error.

### Target encoding

- Added multiclass probabilities, mixed-table input, separate groups for missing values and the fitted `target_mean_` fallback for unseen values.
- Added optional joint categories and numeric bins with `interactions`. Automatic pair selection runs within each training fold and has separate controls for the number of pairs and their smoothing.
- Preserved integer categories, rejected missing targets before text conversion and made generated feature names unique. Named inputs are checked for reordered columns.
- Kept nullable integer IDs exact in pandas and Polars when a batch includes missing values. Fixed prediction with the compatibility estimators under scikit-learn's pandas output mode.
- Added `n_jobs`, batched histogram calculations, reusable numeric partitions and prediction on independent row blocks. The default follows joblib and usually uses one thread.

### Models and integrations

- Added iterative classification and regression with configurable bin resolutions and validation-based feature selection.
- Added `target_encoding.survival.SurvivalRanker` for right-censored outcomes. It defaults to one residual step and offers optional hazard updates, subsample ranking, weighting and centering.
- Added `make_target_pipeline` for Ridge, logistic regression, estimator objects and [plugins](README.md#parameters). Optional raw numeric inputs can accompany the encoded features.
- Restored the [worked guide](README.md#how-target-encoding-works) in Markdown. Added [independent benchmarks](experiments/v2/RESULTS.md) with separate decisions for each task and estimator type, plus a [comparison with published AutoML scores](experiments/v2/AUTOML.md).

## 1.2.0

This version fixed cross-fitting and made prediction independent of the order of surrounding rows.

- Fixed early termination of training cross-fitting. Two-level splitting now maps inner rows back to their original positions. Invalid splits that omit or repeat held-out rows or overlap training and validation rows raise an error.
- Fixed batch-dependent classification and regression. Both predictors store the training-time column ranking in `selected_features_`.
- Added opt-in quantile binning for numeric columns. The default keeps the previous uniform histogram boundaries. String categories retain their identities.
- Added `fit_transform` and `transform`, estimator cloning, classifier and regressor mixins, and support for serializing fitted estimators. The existing `transform_train` and `transform_test` API remains available.
- Added a reproducible five-dataset benchmark with a cross-fitted Ridge example and tree-based baselines.
- Switched to isolated builds. Runtime requirements are Python 3.9+, NumPy 1.20+ and scikit-learn 1.0+. Binary targets must use 0 and 1.

Re-fit saved models and regenerate training features after upgrading. Scores produced with 1.1.0 can change under the corrected cross-fitting and feature selection.
