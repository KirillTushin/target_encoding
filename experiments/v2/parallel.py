"""Measure wall time after warm-up, checking every output across worker counts."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from target_encoding import TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor
from target_encoding.survival import SurvivalRanker

from .control import CONTROLS
from .data import folds, prepare, read_task

OUT = Path(__file__).resolve().parents[1] / "runs/v2/jobs"


def measure(name, factories, x, y, z, repeats=5, seed=42):
    """Time the full public methods on the same prepared matrices."""
    rng = np.random.default_rng(seed)
    rows = []
    ref = None
    for run in range(-1, repeats):
        for label in rng.permutation(list(factories)):
            model = factories[label]()
            start = perf_counter_ns()
            if hasattr(model, "fit_transform"):
                train = model.fit_transform(x, y)
                predict = model.transform
            else:
                model.fit(x, y)
                train = None
                predict = getattr(model, "predict_proba", model.predict)
            mid = perf_counter_ns()
            predictions = predict(z)
            end = perf_counter_ns()
            signature = (predictions, train, model.interaction_scores_, model.interactions_)
            if ref is None:
                ref = signature
            else:
                for a, b in zip(signature[:3], ref[:3]):
                    np.testing.assert_array_equal(a, b)
                assert signature[3] == ref[3]
            if run >= 0:
                rows.append(
                    dict(
                        name=name,
                        run=run,
                        mode=label,
                        n=len(x),
                        p=x.shape[1],
                        test=len(z),
                        fit_ms=(mid - start) / 1e6,
                        predict_ms=(end - mid) / 1e6,
                    )
                )
    result = pd.DataFrame(rows)
    print(name, result.groupby("mode")[["fit_ms", "predict_ms"]].median().round(3), flush=True)
    return result


def problems():
    for task, cls, name in [
        ("adult", TargetEncodingClassifier, "classifier"),
        ("diamonds", TargetEncodingRegressor, "regressor"),
        ("adult", TargetEncoder, "encoder"),
    ]:
        row = next(row for row in CONTROLS if row[2] == task)
        frame, y = read_task(row)
        a, b = folds(row)[0]
        x, z = prepare(frame, a, b)
        params = dict(split=5) if cls is TargetEncoder else {}
        yield name, cls, params, x, y[a], z
    rng = np.random.default_rng(42)
    x = np.asfortranarray(rng.normal(size=(65536, 32)))
    z = np.asfortranarray(rng.normal(size=x.shape))
    y = np.c_[x[:, 0] + x[:, 1] > 0, rng.integers(1, 201, len(x))]
    yield (
        "survival",
        SurvivalRanker,
        dict(objective="hazard", max_bins=(4, 2, 8), n_iter=6, used_features=15, center=True),
        x,
        y,
        z,
    )


def factories(cls, options):
    return {str(k): lambda k=k: cls(**options, n_jobs=k) for k in [1, 2, 4, -1]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        for name, cls, params, x, y, z in problems():
            opts = dict(params, interactions="auto", max_interactions=3)
            data = measure(name, factories(cls, opts), x, y, z, args.repeats)
            data.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
