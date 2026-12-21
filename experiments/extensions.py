"""Recheck the default pipeline and test additional feature views on shared splits."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from target_encoding import TargetEncoder, make_target_pipeline

from .benchmark import DATA, HERE, RUNS, matrices, problems


def variants(seed):
    yield "TE + Ridge", make_target_pipeline()
    yield "TE + logistic", make_target_pipeline("logistic")

    def view(bins):
        return TargetEncoder(
            alpha=30,
            max_bins=bins,
            binning="quantile",
            split=(KFold(5, shuffle=True, random_state=seed),),
        )

    yield "TE 3 scales", make_pipeline(make_union(view(3), view(6), view(15)), Ridge(alpha=10))
    yield "TE scaled", make_pipeline(view(6), StandardScaler(), Ridge(alpha=10))
    yield "TE + input", make_target_pipeline(include_input=True)


def main():
    DATA.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    scores = []
    for name, X, y in problems():
        y = y.to_numpy(dtype=int)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=512)
        for fold, (tr, va) in enumerate(cv.split(X, y)):
            x, z = matrices(X.iloc[tr], X.iloc[va])
            for label, model in variants(17):
                model.fit(x, y[tr])
                risk = (
                    model.predict_proba(z)[:, 1]
                    if hasattr(model, "predict_proba")
                    else model.predict(z)
                )
                scores.append([name, fold, label, roc_auc_score(y[va], risk)])
        print(name, flush=True)
    result = pd.DataFrame(scores, columns=["problem", "fold", "model", "auc"])
    table = result.pivot(index=["problem", "fold"], columns="model", values="auc")
    reference = pd.read_csv(HERE / "fold_scores.csv").pivot(
        index=["problem", "fold"], columns="model", values="auc"
    )
    assert table.index.equals(reference.index)
    np.testing.assert_allclose(table["TE + Ridge"], reference["TE + Ridge"], atol=1e-10, rtol=0)
    table.to_csv(RUNS / "extensions.csv")
    print(table.groupby(level=0).mean().round(5).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
