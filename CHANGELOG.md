# Release history

## 2.0.0

- Added `n_jobs` to the encoder, prediction models and pipeline factory. Small tables share histogram calculations across columns. Large tables can use threads to process folds, columns, feature pairs and prediction batches.

- Added optional training-fold pair selection with `interactions="auto"`, a `max_interactions` limit and separate `interaction_alpha` smoothing.
- Added optional joint categories and numeric bins through `interactions` on all four estimators. Integer labels in pandas categorical columns now retain their category identity.
- Added optional subsample-based feature ranking, spread weighting, centering and configurable log-ratio clipping in `SurvivalRanker`.
- Added `TargetEncodingClassifier` and `TargetEncodingRegressor` with additive updates, multiple bin resolutions and optional validation-based feature selection.
- Added multiclass probability encoding, missing-value groups, mixed-table input and a specialized `target_encoding.survival.SurvivalRanker`.
- Changed encoder defaults independently by target. Binary encoding and the one-step risk rule retain their baseline settings. See [migration instructions](docs/migration.md) and [the benchmark](experiments/v2/README.md).
- Vectorized numeric lookups, reused training partitions and restricted inference to selected columns. Refit all previously saved estimators.
- New prediction classes no longer inherit transformer methods. Use `X` and `y` keyword arguments and a separate encoder for feature generation.
- Added `make_target_pipeline` for Ridge, logistic regression, estimator objects and optional installed plugins. Numeric inputs can travel alongside their cross-fitted encodings.
- Preserved column names and added checks for reordered DataFrame columns and invalid fold indices.
- Separated statistics, splitting, encoding and prediction while retaining the historical module paths.
- Restored the worked example in Markdown and added five-dataset comparisons for the new pipeline options.

## 1.2.0

- Fixed early termination of training cross-fitting. Two-level splitting now maps inner rows back to their original positions. Invalid splits that omit or repeat held-out rows or overlap training and validation rows raise an error.
- Fixed batch-dependent classification and regression. Both predictors store the training-time column ranking in `selected_features_`.
- Added opt-in quantile binning for numeric columns. The default keeps the previous uniform histogram boundaries. String categories retain their identities.
- Added `fit_transform` and `transform`, estimator cloning, classifier and regressor mixins, and support for serializing fitted estimators. The existing `transform_train` and `transform_test` API remains available.
- Added a reproducible five-dataset benchmark with a cross-fitted Ridge example and tree-based baselines.
- Switched to isolated builds. Runtime requirements are Python 3.9+, NumPy 1.20+ and scikit-learn 1.0+. Binary targets must use 0 and 1.

Re-fit saved models and regenerate training features after upgrading. Scores produced with 1.1.0 can change under the corrected cross-fitting and feature selection.
