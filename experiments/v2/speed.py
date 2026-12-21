"""Paired CPU microbenchmark. Use two separately installed wheel directories."""

import argparse
import gc
import json
import os
import pickle
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits


def bench(version):
    import target_encoding as te
    from target_encoding import TargetEncoder

    if version == "reference":
        assert not hasattr(te, "TargetEncodingClassifier")
        from target_encoding import TargetEncoderClassifier as Classifier
    else:
        from target_encoding import TargetEncodingClassifier as Classifier
    rng = np.random.default_rng(42)
    rows = []
    for name, n, m in [("continuous", 12000, 32), ("discrete", 24000, 16)]:
        x = rng.normal(size=(n, m)) if name == "continuous" else rng.integers(0, 12, size=(n, m))
        y = (x[:, 0] > np.median(x[:, 0])).astype(int)
        x = np.asfortranarray(x)
        z = x[::3].copy()
        for warm in (True, False):
            gc.collect()
            enc = TargetEncoder(split=(5,), alpha=10, max_bins=30, binning="uniform")
            model = Classifier(
                alpha=10,
                max_bins=30,
                binning="uniform",
                used_features=10,
                **({} if version == "reference" else {"n_iter": 1, "learning_rate": 1.0}),
            )
            start = perf_counter()
            enc.fit(x, y)
            fit = perf_counter()
            held = enc.fit_transform(x, y)
            oof = perf_counter()
            encoded = enc.transform(z)
            transform = perf_counter()
            model.fit(x, y)
            train = perf_counter()
            probs = model.predict_proba(z)
            predict = perf_counter()
            if not warm:
                rows.append(
                    dict(
                        workload=name,
                        release=version,
                        fit=fit - start,
                        fit_transform=oof - fit,
                        transform=transform - oof,
                        fit_classifier=train - transform,
                        predict=predict - train,
                        model_bytes=len(pickle.dumps(model)),
                        maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        checksum=[float(t.sum()) for t in (held, encoded, probs[:, 1])],
                    )
                )
    print(json.dumps(rows))


def compare(old, new):
    rows = []
    for i in range(10):
        pair = []
        for version in ["reference", "candidate"] if i % 2 == 0 else ["candidate", "reference"]:
            env = dict(os.environ, PYTHONPATH=str(old if version == "reference" else new))
            raw = subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), "--child", version], env=env
            )
            data = json.loads(raw)
            pair.append([row["checksum"] for row in data])
            rows.extend([dict(repeat=i, **row) for row in data])
        np.testing.assert_allclose(pair[0], pair[1], rtol=1e-10)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child")
    parser.add_argument("--old", type=Path)
    parser.add_argument("--new", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.child:
            bench(args.child)
        else:
            compare(args.old.resolve(), args.new.resolve())
