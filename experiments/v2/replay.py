"""Replay the three archived TE paths from the original installed distribution."""

from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from experiments.benchmark import matrices, predictions, problems
from target_encoding import __version__


def main():
    old = pd.read_csv(Path(__file__).parents[1] / "fold_scores.csv").set_index(
        ["problem", "fold", "model"]
    )
    for name, X, y in problems():
        y = y.to_numpy(dtype=int)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=512)
        errors = []
        for fold, (tr, va) in enumerate(cv.split(X, y)):
            x, z = matrices(X.iloc[tr], X.iloc[va])
            for method, score in islice(predictions(x, z, y[tr]), 3):
                errors.append(
                    abs(roc_auc_score(y[va], score) - old.loc[(name, fold, method), "auc"])
                )
        print(__version__, name, len(errors), max(errors), flush=True)
        np.testing.assert_allclose(errors, 0, atol=1e-10)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
