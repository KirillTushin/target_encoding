"""Recheck timings on two highlighted tasks with one model running at a time."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .control import CONTROLS, estimators, evaluate
from .data import folds, prepare, read_task
from .fetch import ROOT


def measure(row):
    task, _, name, _, k = row
    frame, y = read_task(row)
    splits = folds(row)
    rng = np.random.default_rng(20261221)
    # Load optional libraries before imposing thread limits.
    models = dict(estimators("external", k))
    with threadpool_limits(limits=1):
        for i in range(-1, 10):
            tr, va = splits[max(0, i)]  # One untimed warm-up pass on fold zero.
            x, z = prepare(frame, tr, va)
            models = dict(estimators("external", k))
            models.update([next(estimators("new", k))])
            for key in rng.permutation(list(models)):
                scores = evaluate(key, models[key], x, z, y[tr], y[va], k)
                if i >= 0:
                    yield dict(task=task, name=name, fold=i, **scores)


if __name__ == "__main__":
    results = ROOT / "v2" / "results"
    tasks = [row for row in CONTROLS if row[0] in (168757, 233215)]
    runs = pd.DataFrame(record for row in tasks for record in measure(row))
    keys = ["task", "fold", "model"]
    reference = pd.read_csv(results / "folds.csv").set_index(keys)
    expected = reference.loc[runs.set_index(keys).index, "primary"]
    np.testing.assert_allclose(runs.primary, expected, rtol=1e-8, atol=1e-10)
    runs.to_csv(results / "paired.csv", index=False)
    print((1000 * runs.groupby(["name", "model"])[["fit", "predict"]].median()).round(3))
