# Moving from 1.2.0

Install the wheel in a separate environment. Record the original estimator parameters and training column order, then retrain. Serialized fitted models are specific to their training version. Keep 1.2.0 available to load existing artifacts until you have validated the replacement.

| Old call | Recommended call |
| --- | --- |
| `TargetEncoderClassifier()` | `TargetEncodingClassifier()` |
| `TargetEncoderRegressor()` | `TargetEncodingRegressor()` |
| `enc.transform_train(dataset, target_array)` | `enc.fit_transform(X, y)` |
| `enc.transform_test(dataset)` | `enc.transform(X)` |
| `fit(dataset=X, target_array=y)` | `fit(X=X, y=y)` |
| Use a predictor as a transformer | Use `TargetEncoder` as its own pipeline step |

The historical classifier and regressor names remain importable as compatibility classes. The historical classifier requires labels 0 and 1. The new classifier returns the original labels and exposes their probability order in `classes_`. Its predictions are estimates. Check calibration on independent observations before using a probability threshold.

For an explicit one-step model, pass `alpha=10, max_bins=30, used_features=10, binning="uniform", n_iter=1, learning_rate=1.0`. The historical encoder configuration is `TargetEncoder(alpha=10, max_bins=30, split=(3, 3), binning="uniform", target_type="continuous")`. That split requires at least nine training rows. Use a smaller fold count when appropriate. For a shuffled split, pass a seeded `KFold` object.

## Encoding training rows

Use `fit_transform` inside the outer training split. For new rows, `transform` uses the statistics from all fitting rows. An empty `split=[]` is rejected to avoid accidentally encoding each row with its own label. The historical `split=()` opt-out remains available. The fitted `split_` is a tuple for both `fit` and `fit_transform`.

The fitted `target_mean_` is the training mean for regression or the positive rate for binary encoding. For multiclass encoding it is a vector of frequencies in `classes_` order. This is the fallback for an unseen group. Each held-out training fold uses its own fallback.

## Features and labels

- Numeric targets retain their numeric meaning in auto mode. Pass `target_type="multiclass"` for integer class codes, or `target_type="binary"` to encode the probability of the second sorted label. Numeric 0/1 targets use the binary defaults. For strings, auto mode infers binary or multiclass. Use explicit continuous mode for integer responses.
- Multiclass encoding generates one column per feature and class, in feature-major order. A class absent from one inner training partition still has its own output column. Its estimated probability there is zero.
- Use named DataFrames for mixed numeric and string columns. Keep the same names, types and order at inference. Missing inputs form their own group. A missing value first encountered at prediction time receives the training mean. Missing targets are invalid. Keep missing entries distinct from the literal string `"nan"` when building a NumPy array, for example with `dtype=object`.
- For a grouped evaluation, generate non-overlapping splits inside each outer training fold. Supply the resulting list as `split=(folds,)`. Each training row must be held out exactly once. A forecasting split with an uncovered warm-up period needs a separate time-aware workflow.
- For early stopping, first split the outer training rows into fitting and monitoring subsets. Use `fit_transform` only on the fitting subset, then `transform` on the monitoring subset. Leave the outer test rows untouched.

## Optional integrations

Use the `tables` extra for pandas and Polars. On scikit-learn versions supporting the format, call `set_output(transform="pandas")` or `set_output(transform="polars")`. The default output is a dense NumPy matrix. If a generated name duplicates another column, `get_feature_names_out()` appends a suffix such as `__2`. For PyTorch use `torch.as_tensor(features, dtype=torch.float32)`. For TensorFlow use `tf.convert_to_tensor(features, dtype=tf.float32)`. Compute training features inside each fold before passing them to a neural network.

For an offline Kaggle notebook, build a wheel, attach it as a private dataset and install it with `%pip install --no-index --no-deps /kaggle/input/<dataset>/<wheel>.whl` when compatible NumPy, joblib and scikit-learn are already installed. Import the package normally and check `target_encoding.__version__`. Keep the library source out of the notebook.
