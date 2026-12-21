"""Sensitivity check for tasks with at least 5% repeated input rows."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from target_encoding import (
    TargetEncoderClassifier,
    TargetEncoderRegressor,
    TargetEncodingClassifier,
    TargetEncodingRegressor,
)

from .control import CONTROLS, OUT, evaluate
from .data import prepare, read_task
from .fetch import ROOT


def main():
    flagged = {
        r["task"]
        for r in json.loads((OUT.parent / "data.json").read_text())
        if r["repeated"] / r["rows"] >= 0.05
    }
    records = []
    for row in CONTROLS:
        if row[0] not in flagged:
            continue
        task, _, name, _, k = row
        X, y = read_task(row)
        keys = pd.util.hash_pandas_object(X, index=False).to_numpy()
        for i, (tr, va) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=keys)):
            assert not np.intersect1d(keys[tr], keys[va]).size
            tr = np.random.default_rng(20261221 + i).permutation(tr)
            x, z = prepare(X, tr, va)
            if k > 2:
                baseline = TargetEncodingClassifier(
                    alpha=10,
                    max_bins=30,
                    used_features=10,
                    binning="uniform",
                    n_iter=1,
                    learning_rate=1.0,
                )
            else:
                baseline = TargetEncoderClassifier() if k else TargetEncoderRegressor()
            model = TargetEncodingClassifier() if k else TargetEncodingRegressor()
            for label, m in [("base", baseline), ("candidate", model)]:
                result = evaluate(label, m, x, z, y[tr], y[va], k)
                records.append(dict(name=name, task=task, fold=i, k=k, **result))
    d = pd.DataFrame(records)
    d.to_csv(ROOT / "v2" / "results" / "grouped.csv", index=False)
    print(d.pivot_table(index="name", columns="model", values="primary").to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
