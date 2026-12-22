# Contributing

[Overview](README.md) · [Code map](#code-map) · [Documentation](#documentation) · [Distribution checks](#distribution-checks)

Create a virtual environment and install the development and test extras from the checkout.

```sh
python -m pip install -e ".[test,dev]"
python -m pytest --cov=target_encoding
mypy --ignore-missing-imports --check-untyped-defs target_encoding
pre-commit run --all-files
```

The optional hooks use the active environment's Ruff. Run `pre-commit install` if you want these checks on local commits. The [2.0 benchmark](experiments/v2/README.md) includes a pinned environment, a fixed protocol and an offline check of the results. The [original five-dataset benchmark](experiments/README.md) is archived separately.

## Documentation

The [repository README](README.md) contains the full worked example. The shorter [PyPI description](docs/pypi.md) uses absolute links. Keep their quick starts identical. Run the example tests with `python -m pytest -q tests/test_documentation.py`.

To build a local guide with an interactive smoothing example and a browser for the archived scores, run these commands from the repository root.

```sh
python -m pip install -r docs/requirements.txt
python docs/build.py
```

Open `dist/docs/index.html` in a browser. The guide works offline. The separate `dist/docs/pypi.html` previews the package description with live badges. The builder checks links between Markdown documents, resolves section anchors and reads the two published time budgets from the archived CSV.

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
- `plugins.py` constructs scikit-learn pipelines and resolves optional [estimator factories](docs/plugins.md).
- `target_encoding.py` and `utils.py` preserve historical import paths. Keep compatibility tests when moving a class.

## Changes to predictions

Add a small deterministic regression test first. Check that unseen categories use the training prior, each cross-fitted row excludes its own label, and prediction is independent of batch composition. Record split definitions and fold-level results for performance claims. Keep downloaded data and private experiments outside the distribution.

## Distribution checks

Build in a fresh directory, check both archives, then test the wheel in a separate environment outside the repository. CI covers this on Python 3.12 and tests the source across Python 3.9 through 3.14. The workflow has read-only repository access and no publishing step.

```sh
python -m build --outdir /tmp/target-encoding-build
python -m twine check --strict /tmp/target-encoding-build/*
```
