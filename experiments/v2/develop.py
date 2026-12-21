"""Small fixed search on TabArena development tasks. Never opens AMLB labels."""

import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from target_encoding import TargetEncoder, TargetEncodingClassifier, TargetEncodingRegressor

from .data import folds, prepare, read_task
from .fetch import CACHE, ROOT, TASKS

OUT = ROOT / "runs" / "v2"
DEV = TASKS[:12]
MODELS = {
    "mean": {},
    "quantile": dict(binning="quantile", max_bins=10),
    "selection": dict(binning="quantile", max_bins=10, selection="validation"),
    "steps": dict(binning="quantile", max_bins=10, n_iter=8, learning_rate=0.8),
    "cyclic": dict(binning="quantile", max_bins=(4, 8, 16), n_iter=12, learning_rate=0.8),
    "focused": dict(
        binning="quantile", max_bins=(8, 16, 32), used_features=3, n_iter=24, learning_rate=0.5
    ),
}
ENCODERS = {
    "legacy": {},
    "five": dict(split=5),
    "shuffled": dict(split=(KFold(5, shuffle=True, random_state=17),)),
    "quantile": dict(split=5, binning="quantile"),
    "smooth": dict(split=5, binning="quantile", max_bins=10, alpha=30),
    "fine": dict(split=5, binning="quantile", max_bins=16, alpha=5),
}


# Keep the tuning grid reproducible after changing shipped defaults.
for _key, _settings in MODELS.items():
    MODELS[_key] = {
        "alpha": 10,
        "max_bins": 30,
        "binning": "uniform",
        "used_features": 10,
        "n_iter": 1,
        "learning_rate": 1.0,
        **_settings,
    }
for _key, _settings in ENCODERS.items():
    ENCODERS[_key] = {
        "alpha": 10,
        "max_bins": 30,
        "binning": "uniform",
        "split": (3, 3),
        **_settings,
    }


def learner(k):
    return LogisticRegression(max_iter=500) if k else Ridge(alpha=10)


def model(k):
    return TargetEncodingClassifier if k else TargetEncodingRegressor


def encoder(k, params):
    return TargetEncoder(**params, target_type="multiclass" if k > 2 else "continuous")


def metric(k, y, p):
    if k == 2:
        return roc_auc_score(y, p[:, 1])
    if k > 2:
        return log_loss(y, p, labels=np.arange(k))
    return np.sqrt(mean_squared_error(y, p))


def predict(m, x, y, z, k):
    m.fit(x, y)
    return m.predict_proba(z) if k else m.predict(z)


def run(row):
    task, _, name, _, k = row
    assert row in DEV
    path = OUT / f"permuted-{task}.json"
    if path.exists():
        return
    try:
        frame, y = read_task(row)
        scores = []
        with threadpool_limits(limits=1):
            for fold, (tr, va) in enumerate(folds(row)):
                x, z = prepare(frame, tr, va)
                for key, params in MODELS.items():
                    start = perf_counter()
                    p = predict(model(k)(**params), x, y[tr], z, k)
                    scores.append(
                        [
                            name,
                            k,
                            fold,
                            "standalone",
                            key,
                            metric(k, y[va], p),
                            perf_counter() - start,
                        ]
                    )
                for key, params in ENCODERS.items():
                    start = perf_counter()
                    enc = encoder(k, params)
                    xx = enc.fit_transform(x, y[tr])
                    zz = enc.transform(z)
                    p = predict(learner(k), xx, y[tr], zz, k)
                    scores.append(
                        [name, k, fold, "linear", key, metric(k, y[va], p), perf_counter() - start]
                    )
                    if fold in (0, 1, 2):
                        start = perf_counter()
                        tree = (ExtraTreesClassifier if k else ExtraTreesRegressor)(
                            n_estimators=20, max_depth=10, random_state=17, n_jobs=1
                        )
                        p = predict(tree, xx, y[tr], zz, k)
                        scores.append(
                            [
                                name,
                                k,
                                fold,
                                "tree",
                                key,
                                metric(k, y[va], p),
                                perf_counter() - start,
                            ]
                        )
                        boost = (LGBMClassifier if k else LGBMRegressor)(
                            n_estimators=40, num_leaves=15, verbosity=-1, random_state=17, n_jobs=1
                        )
                        start = perf_counter()
                        p = predict(boost, xx, y[tr], zz, k)
                        scores.append(
                            [
                                name,
                                k,
                                fold,
                                "booster",
                                key,
                                metric(k, y[va], p),
                                perf_counter() - start,
                            ]
                        )
        path.write_text(json.dumps(scores))
        print("ok", name, flush=True)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    available = [r for r in DEV if (CACHE / f"{r[1]}.pq").is_file()]
    print("ready", len(available), flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as pool:
        list(pool.map(run, available))
