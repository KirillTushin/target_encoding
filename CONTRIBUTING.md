# Contributing

[Overview](README.md) · [Code map](#code-map) · [Documentation](#documentation) · [Distribution checks](#distribution-checks)

Create a virtual environment and install the development and test extras from the checkout.

```sh
python -m pip install -e ".[test,dev]"
python -m pytest --cov=target_encoding
mypy --ignore-missing-imports --check-untyped-defs target_encoding
pre-commit run --all-files
```

The optional hooks use the active environment's Ruff. Run `pre-commit install` if you want these checks on local commits. The [2.0 benchmark](experiments/v2/RESULTS.md) includes a pinned environment, a fixed protocol and an offline check of the results. The [original five-dataset benchmark](experiments/RESULTS.md) is archived separately.

## Documentation

[README.md](README.md) is the single source for the user guide and the PyPI description. Keep the examples in reading order. Run `python -m pytest -q tests/test_documentation.py` to check them.

Write equations in fenced `math` blocks and explain each calculation in plain language. GitHub renders the LaTeX directly. During a build, [setup.py](setup.py) uses `latex2mathml` to format the equations for PyPI with Unicode symbols, subscripts and superscripts. Check the grouping of fractions in the wheel description because they use a slash and parentheses.

## Code map

- `_table.py` validates dense inputs and preserves the feature schema.
- `_columns.py` learns interval boundaries, category codes and smoothed means. The 1.x statistic remains in `_statistics.py`.
- `_interactions.py` resolves column groups, caches partitions and combines their codes.
- `_selection.py` estimates leave-one-out gains for automatic pairs.
- `_parallel.py` schedules independent blocks in order and releases worker threads after each operation.
- `_boost.py` selects features and fits additive steps for all three prediction tasks.
- `survival.py` computes risk updates and concordance.
- `_splits.py` maps each nested block back to original row indices and checks coverage and separation.
- `encoding.py` owns the training and inference paths, input checks and column order.
- `estimators.py` owns feature selection and the standalone prediction rules.
- `plugins.py` constructs scikit-learn pipelines and resolves optional [estimator factories](README.md#parameters).
- `target_encoding.py` and `utils.py` preserve historical import paths. Keep compatibility tests when moving a class.

## Changes to predictions

Add a small deterministic regression test first. Check that unseen categories use the training prior, each cross-fitted row excludes its own label, and prediction is independent of batch composition. Record split definitions and fold-level results for performance claims. Keep downloaded data and private experiments outside the distribution.

## Distribution checks

Build in a fresh directory, check both archives, then test the wheel in a separate environment outside the repository. CI covers this on Python 3.12 and tests the source across Python 3.9 through 3.14. The workflow has read-only repository access and no publishing step.

```sh
python -m build --outdir /tmp/target-encoding-build
python -m twine check --strict /tmp/target-encoding-build/*
```
