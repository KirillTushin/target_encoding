"""Fixed AMLB comparison using installed wheels from separate environments."""

import argparse
import json
import os
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from .data import folds, prepare, read_task
from .fetch import CACHE, ROOT, TASKS

OUT = ROOT / "runs" / "v2" / "control"
PROTOCOL = json.loads((ROOT / "v2" / "protocol.json").read_text())
CONTROLS = TASKS[12:]


def estimators(mode, k):
    from target_encoding import TargetEncoder

    if mode == "old":
        from target_encoding import TargetEncoderClassifier, TargetEncoderRegressor

        if k > 2:
            raise ValueError("1.2.0 has no multiclass model")
        yield "base", TargetEncoderClassifier() if k else TargetEncoderRegressor()
        yield "base_encoder", TargetEncoder()
    elif mode == "new":
        from target_encoding import TargetEncodingClassifier, TargetEncodingRegressor

        if k > 2:
            from sklearn.preprocessing import TargetEncoder as SklearnEncoder

            yield (
                "base",
                TargetEncodingClassifier(
                    alpha=10,
                    max_bins=30,
                    used_features=10,
                    binning="uniform",
                    n_iter=1,
                    learning_rate=1.0,
                ),
            )
            yield "base_encoder", SklearnEncoder(target_type="multiclass", cv=5, random_state=17)
        params = dict(PROTOCOL["classifier" if k else "regressor"])
        params["max_bins"] = tuple(params["max_bins"])
        yield "candidate", (TargetEncodingClassifier if k else TargetEncodingRegressor)(**params)
        enc = PROTOCOL["encoder_classification" if k else "encoder_regression"]
        yield (
            "candidate_encoder",
            TargetEncoder(**enc, target_type="multiclass" if k > 2 else "continuous"),
        )
    elif mode == "external":
        from catboost import CatBoostClassifier, CatBoostRegressor
        from lightgbm import LGBMClassifier, LGBMRegressor
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from xgboost import XGBClassifier, XGBRegressor

        yield (
            "rf",
            (RandomForestClassifier if k else RandomForestRegressor)(
                n_estimators=64, max_depth=12, n_jobs=1, random_state=17
            ),
        )
        yield (
            "catboost",
            (CatBoostClassifier if k else CatBoostRegressor)(
                depth=6,
                iterations=100,
                learning_rate=0.1,
                thread_count=1,
                random_seed=17,
                verbose=False,
                allow_writing_files=False,
            ),
        )
        yield (
            "lightgbm",
            (LGBMClassifier if k else LGBMRegressor)(
                n_estimators=100, verbosity=-1, random_state=17, n_jobs=1
            ),
        )
        yield (
            "xgboost",
            (XGBClassifier if k else XGBRegressor)(
                max_depth=6, n_estimators=100, learning_rate=0.1, n_jobs=1, random_state=17
            ),
        )
    else:
        raise ValueError(mode)


def evaluate(key, est, x, z, train, y, k):
    t0 = perf_counter()
    if key.endswith("_encoder"):
        x = est.fit_transform(x, train)
        z = est.transform(z)
        est = LogisticRegression(max_iter=500) if k else Ridge(alpha=10)
    est.fit(x, train)
    t1 = perf_counter()
    pred = est.predict_proba(z) if k else est.predict(z)
    t2 = perf_counter()
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    if k:
        np.testing.assert_array_equal(est.classes_, np.arange(k))
        np.testing.assert_allclose(pred.sum(axis=1), 1, atol=1e-5)
        loss = log_loss(y, pred, labels=np.arange(k))
        if k == 2:
            primary, secondary = roc_auc_score(y, pred[:, 1]), loss
        else:
            primary, secondary = (
                loss,
                f1_score(
                    y,
                    np.argmax(pred, axis=1),
                    labels=np.arange(k),
                    average="macro",
                    zero_division=0,
                ),
            )
    else:
        primary, secondary = np.sqrt(mean_squared_error(y, pred)), mean_absolute_error(y, pred)
    return dict(
        model=key, primary=float(primary), secondary=float(secondary), fit=t1 - t0, predict=t2 - t1
    )


def run(job):
    row, mode, numbers = job
    task, _, name, _, k = row
    assert row in CONTROLS
    path = OUT / mode
    path.mkdir(exist_ok=True, parents=True)
    needed = [i for i in numbers if not (path / f"{task}-{i}.json").exists()]
    if not needed:
        return
    frame, y = read_task(row)
    splits = folds(row)
    with threadpool_limits(limits=1):
        for i in needed:
            tr, va = splits[i]
            x, z = prepare(frame, tr, va)
            results = []
            for key, est in estimators(mode, k):
                with warnings.catch_warnings(record=True) as seen:
                    record = evaluate(key, est, x, z, y[tr], y[va], k)
                    record["warnings"] = sorted({str(w.message)[:160] for w in seen})
                results.append(dict(task=task, fold=i, name=name, k=k, **record))
            file = path / f"{task}-{i}.json"
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(results))
            tmp.replace(file)
            print("done", mode, task, i, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["new", "old", "external"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--tasks", type=int, nargs="+")
    args = parser.parse_args()
    import target_encoding as te

    print(te.__file__, te.__version__, flush=True)
    if os.path.samefile(ROOT.parent / "target_encoding", os.path.dirname(te.__file__)):
        raise ValueError("Run from outside the checkout with an installed distribution")
    if args.mode == "old":
        assert te.__version__ == "1.2.0" and not hasattr(te, "TargetEncodingClassifier")
    manifest = json.loads((OUT.parent / "data.json").read_text())
    audited = {item["task"]: item["files"] for item in manifest}
    jobs = []
    for row in sorted(CONTROLS, key=lambda r: -r[3]):
        if (row[4] > 2 and args.mode == "old") or (args.tasks and row[0] not in args.tasks):
            continue
        from .audit import digest

        if row[0] not in audited or any(
            digest(CACHE / name) != expected for name, expected in audited[row[0]].items()
        ):
            raise FileNotFoundError(row[2])
        jobs.append((row, args.mode, range(10)))
    failures = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [(job, pool.submit(run, job)) for job in jobs]
        for job, f in futures:
            try:
                f.result()
            except Exception:
                failures.append(job[0][2])
                traceback.print_exc()
    if failures:
        raise SystemExit(str(failures))


if __name__ == "__main__":
    main()
