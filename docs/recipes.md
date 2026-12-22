# Recipes for tabular data

[Overview](../README.md) · [Combinations](#combine-features) · [Ridge](#learn-feature-weights-with-ridge) · [Pipelines](#pipeline-extensions) · [Threads](#choose-the-number-of-threads)

Run the first example once to create the training and test arrays for the recipes below. For an interactive session, open the [example notebook](../experiments/Example%20of%20usage.ipynb).

## Compare encoded and raw features

Fit three forests on the same split. Change only the input representation. The standalone classifier provides a fourth reference.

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

This is a usage example on one split. The following snippets reuse its train and test arrays. For comparisons across tasks, see the [benchmark results](../experiments/v2/README.md).

## Combine features

Two columns can carry useful information together even if each looks uninformative on its own. Add a table for their joint values with the same parameter on all four estimators.

```python
from target_encoding import TargetEncoder

encoder = TargetEncoder(max_bins=4, interactions=[(0, 1), (2, 3)])
encoded = encoder.fit_transform(X_train, y_train)
print(encoder.get_feature_names_out()[-2:])  # x0 & x1, x2 & x3
```

With named columns use `interactions=[("city", "age")]`. Each row is grouped by city and the bin of its age. The original columns stay in place. Groups may contain more than two columns. The default is `None`. Use `"pairwise"` for all pairs on small tables. With 45 columns this adds 990 candidates, so compare a short list on held-out data first. [How joint features work](algorithms.md#joint-features)

### Let the estimator choose pairs

```python
model = TargetEncodingClassifier(
    interactions="auto", max_interactions=3, interaction_alpha=20
).fit(X_train, y_train)

for pair, gain in zip(model.interactions_, model.interaction_scores_):
    print(pair, gain)
```

The same options work with the regressor, encoder and survival ranker. Automatic selection keeps at most one pair by default. A pair must improve the estimated squared error over both individual columns and the global mean. Gains are screening scores on training data. Check performance on separate rows. For the encoder, automatic columns represent ranks and may contain different pairs across folds. Use explicit pairs when column identity matters. [Selection details](algorithms.md#automatic-pair-selection)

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

Use `"logistic"` for logistic regression, pass a cloneable estimator directly, or [register a plugin](plugins.md). Built-in names require no additional packages.

## Choose the number of threads

All four estimators accept `n_jobs`. Use `n_jobs=4` to allow up to four threads or `-1` to use the available CPU count as the limit.

```python
model = TargetEncodingClassifier(n_jobs=4).fit(X_train, y_train)
```

The default (`None`) uses one thread unless a joblib context specifies a different count. Small inputs run sequentially when scheduling would cost more than the calculation. When parallelizing a grid search or outer folds, set the inner estimator to `n_jobs=1`. In `make_target_pipeline`, an explicit `n_jobs` applies only to the cloned encoder. See [parallel execution](algorithms.md#parallel-execution) for details.
