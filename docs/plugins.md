# Estimator plugins

[Overview](../README.md) · [Pipeline recipes](recipes.md#pipeline-extensions) · [Register a name](#register-a-reusable-name)

The 2.0 pipeline factory accepts a scikit-learn estimator instance or a registered name. Pass `n_jobs` to set the cloned encoder’s thread limit. The final estimator keeps its own settings.

## Use an existing estimator

The simplest extension is an ordinary scikit-learn estimator. The pipeline clones both inputs before fitting. The same constructor works with a compatible third-party model if its package is installed.

```python
from sklearn.ensemble import RandomForestRegressor
from target_encoding import TargetEncoder, make_target_pipeline

model = make_target_pipeline(
    RandomForestRegressor(n_estimators=100, random_state=17),
    encoder=TargetEncoder(split=(5,), alpha=20),
)
model.set_params(encoder__alpha=10, estimator__max_depth=4)
```

Fit the whole pipeline inside the outer validation loop. The estimator learns from cross-fitted features. Predictions use full training statistics. Choose an estimator that accepts your target type.

| What to tune | Example parameter |
| --- | --- |
| Encoder | `encoder__alpha` |
| Encoder with `include_input=True` | `features__encoded__encoder__alpha` |
| Random forest | `estimator__max_depth` |

Use `include_input=True` only with numeric input. For a registered predictor, use the same `estimator__` prefix.

## Register a reusable name

For an independently distributed extension, expose a zero-argument factory in your package. This example uses a standard extra-trees regressor.

```python
# my_models.py
from sklearn.ensemble import ExtraTreesRegressor


def extra_trees():
    return ExtraTreesRegressor(n_estimators=150, random_state=17)
```

Declare the factory in that package's `pyproject.toml` alongside its own dependencies.

```toml
[project.entry-points."target_encoding.estimators"]
extra-trees = "my_models:extra_trees"
```

Install the package in the same environment. The name becomes available without changes to the encoder.

```python
from target_encoding import make_target_pipeline
from target_encoding.plugins import available_estimators

print(available_estimators())
model = make_target_pipeline("extra-trees")
```

### Discovery and conflicts

Discovery reads installed metadata. Selecting an external name imports the corresponding module and executes its factory. Use trusted packages.

The built-in names `ridge` and `logistic` are reserved. Duplicate external names raise an error at selection time. Pass an estimator instance to resolve a conflict. The factory must return an unfitted, cloneable predictor with `fit`, `predict` and `get_params`.
