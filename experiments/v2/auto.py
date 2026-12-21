"""Exploratory paired timing and quality comparison on the cached benchmark tasks.

Run from the checkout with the validation extras and the data from experiments.v2.
Each trial is sequential. The one-thread CPU clock is less sensitive to unrelated load.
"""

from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from threadpoolctl import threadpool_limits

from target_encoding import TargetEncodingClassifier, TargetEncodingRegressor
from target_encoding.survival import SurvivalRanker

from .control import CONTROLS, PROTOCOL
from .data import folds, prepare, read_task
from .risk import SURVIVAL, problem, reference_c

OUT = Path(__file__).resolve().parents[1] / "runs/v2/auto"


def sample():
    for k in (0, 2, 3):
        group = [r for r in CONTROLS if min(3, r[-1]) == k]
        yield from sorted(group, key=lambda row: row[-2])[:2]


def trial(model, x, z, y):
    start = perf_counter_ns()
    cpu = thread_time_ns()
    model.fit(x, y)
    mid = thread_time_ns()
    fitted = perf_counter_ns()
    pred = model.predict_proba(z) if hasattr(model, "predict_proba") else model.predict(z)
    end = thread_time_ns()
    elapsed = perf_counter_ns()
    return pred, dict(
        fit=(mid - cpu) * 1e-6,
        predict=(end - mid) * 1e-6,
        fit_wall=(fitted - start) * 1e-6,
        predict_wall=(elapsed - fitted) * 1e-6,
        count=len(model.interactions_),
    )


def evaluate(name, task, frame, y, parts, estimator, config, metric, *, all_pairs=False):
    rng = np.random.default_rng(42)
    rows = []
    for i, (a, b) in enumerate(parts):
        x, z = prepare(frame, a, b)
        labels = ["off", "auto"]
        if all_pairs:
            labels.append("pairwise")
        for run in [-1, 0] if not i else [0]:
            for key in rng.permutation(labels):
                model = estimator(**config, interactions=None if key == "off" else str(key))
                pred, values = trial(model, x, z, y[a])
                if run == 0:
                    rows.append(
                        dict(
                            name=name,
                            task=task,
                            fold=i,
                            mode=key,
                            score=metric(y[b], pred),
                            width=x.shape[1],
                            **values,
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{task}-{name}.csv", index=False)
    print(name, task, len(parts), flush=True)
    return df


def summarize(d):
    m = d.groupby(["task", "name", "mode"])[["score"]].mean()
    seconds = d.groupby(["task", "name", "mode"])[
        ["fit", "predict", "fit_wall", "predict_wall", "count"]
    ].median()
    m = m.join(seconds).unstack("mode")
    summary = pd.DataFrame()
    for col in ("score", "fit", "predict", "fit_wall", "predict_wall", "count"):
        for label in ("off", "auto", "pairwise"):
            summary[col + "_" + label] = m[col, label]
    summary["fit_ratio"] = summary.fit_auto / summary.fit_off
    summary["change"] = summary.score_auto - summary.score_off
    summary.to_csv(OUT / "summary.csv")
    print(
        summary[["score_off", "score_auto", "change", "fit_off", "fit_auto", "fit_ratio"]]
        .round(6)
        .to_string()
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    hazard = dict(PROTOCOL["survival"])
    hazard["max_bins"] = tuple(hazard["max_bins"])
    results = []
    for dataset, name in SURVIVAL.items():
        frame, y, parts, _ = problem(dataset, name)
        for tag, config in [("residual", {}), ("hazard", hazard)]:
            results.append(
                evaluate(
                    name,
                    tag,
                    frame,
                    y,
                    parts,
                    SurvivalRanker,
                    config,
                    lambda y, p: reference_c(y[:, 1], -p, y[:, 0]),
                    all_pairs=True,
                )
            )
    for row in sample():
        frame, y = read_task(row)
        k = row[-1]
        if k == 0:
            task, metric, estimator = (
                "rmse",
                lambda y, p: np.sqrt(mean_squared_error(y, p)),
                TargetEncodingRegressor,
            )
        elif k == 2:
            task, metric, estimator = (
                "auc",
                lambda y, p: roc_auc_score(y, p[:, 1]),
                TargetEncodingClassifier,
            )
        else:
            task, metric, estimator = "logloss", log_loss, TargetEncodingClassifier
        results.append(evaluate(row[2], task, frame, y, folds(row), estimator, {}, metric))
    d = pd.concat(results, ignore_index=True)
    assert len(d) == 96 * 2 * 3 + 60 * 2
    d.to_csv(OUT / "folds.csv", index=False)
    summarize(d)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
