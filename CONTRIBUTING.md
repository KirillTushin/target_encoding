# Contributing

Create a virtual environment and install the development and test extras from the checkout.

```sh
python -m pip install -e ".[test,dev]"
python -m pytest --cov=target_encoding
pre-commit run --all-files
```

The optional hooks use the active environment's Ruff. Run `pre-commit install` if you want these checks on local commits. The numerical benchmark uses its own pinned [environment and protocol](experiments/README.md).

## Code map

- `_statistics.py` owns interval boundaries, smoothed means and prior values for a single column.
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
