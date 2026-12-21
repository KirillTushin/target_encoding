"""Replay the chosen defaults from an installed 2.0 wheel on every AMLB fold."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from threadpoolctl import threadpool_limits

import target_encoding as te

from .control import CONTROLS, OUT, evaluate
from .data import folds, prepare, read_task
from .fetch import ROOT


def check(row):
    task, _, name, _, k = row
    X, y = read_task(row)
    errors = []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(folds(row)):
            x, z = prepare(X, tr, va)
            expected = {}
            for mode in ("new", "old"):
                path = OUT / mode / f"{task}-{fold}.json"
                if path.exists():
                    expected.update({r["model"]: r for r in json.loads(path.read_text())})
            for label, model in [
                ("candidate", te.TargetEncodingClassifier() if k else te.TargetEncodingRegressor()),
                (
                    "base_encoder" if k == 2 else "candidate_encoder",
                    te.TargetEncoder(target_type="multiclass" if k > 2 else "auto"),
                ),
            ]:
                actual = evaluate(label, model, x, z, y[tr], y[va], k)
                errors.append(
                    abs(actual["primary"] - expected[label]["primary"])
                    / max(1, abs(expected[label]["primary"]))
                )
    print(name, len(errors), max(errors), flush=True)
    return dict(task=task, checks=len(errors), max_scaled_difference=max(errors))


if __name__ == "__main__":
    assert (
        te.__version__ == "2.0.0"
        and Path(te.__file__).resolve().parent != ROOT.parent / "target_encoding"
    )
    with ProcessPoolExecutor(5) as pool:
        results = list(pool.map(check, sorted(CONTROLS, key=lambda row: -row[3])))
    (OUT.parent / "verification.json").write_text(json.dumps(results, indent=2) + "\n")
    assert max(r["max_scaled_difference"] for r in results) < 1e-8
