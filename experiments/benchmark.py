"""Binary classification benchmark. Run with python -m experiments.benchmark."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from target_encoding import TargetEncoder, TargetEncoderClassifier

HERE = Path(__file__).parent
DATA = HERE / "data"
RUNS = HERE / "runs"


def archive(key):
    path = DATA / (key.split("/")[0] + ".zip")
    if not path.exists():
        urlretrieve("https://archive.ics.uci.edu/static/public/" + key + ".zip", path)
    print(path.name, sha256(path.read_bytes()).hexdigest(), flush=True)
    return ZipFile(path)


def problems():
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    yield "Wisconsin", X, y
    with archive("94/spambase") as z:
        X = pd.read_csv(z.open("spambase.data"), header=None)
        y = X.pop(57)
        yield "Spambase", X, y
    with archive("186/wine+quality") as z:
        X = pd.read_csv(z.open("winequality-red.csv"), sep=";")
        y = X.pop("quality").ge(6)
        yield "Wine red >=6", X, y
    with archive("222/bank+marketing") as z:
        bank = ZipFile(BytesIO(z.read("bank.zip")))
        X = pd.read_csv(bank.open("bank.csv"), sep=";").drop(columns="duration")
        y = X.pop("y").eq("yes")
        yield "Bank (4521)", X, y
    with archive("350/default+of+credit+card+clients") as z:
        X = pd.read_excel(z.open("default of credit card clients.xls"), header=1)
        y = X.pop(X.columns[-1])
        yield "Credit default", X.drop(columns="ID"), y


def matrices(train, valid):
    numeric = train.select_dtypes(include="number").columns
    x, z = (df[numeric].to_numpy(dtype=float) for df in (train, valid))
    categorical = train.columns.difference(numeric)
    if len(categorical):
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        x = np.column_stack((x, ohe.fit_transform(train[categorical])))
        z = np.column_stack((z, ohe.transform(valid[categorical])))
    return x, z


def predictions(x, z, y):
    model = TargetEncoderClassifier().fit(x, y)
    yield "TE", model.predict_proba(z)[:, 1]
    opts = dict(alpha=30, max_bins=6, binning="quantile")
    model = TargetEncoderClassifier(**opts, used_features=x.shape[1]).fit(x, y)
    yield "TE pooled", model.predict_proba(z)[:, 1]
    cv = KFold(5, shuffle=True, random_state=17)
    enc = TargetEncoder(**opts, split=(cv,))
    model = Ridge(alpha=10).fit(enc.fit_transform(x, y), y)
    yield "TE + Ridge", model.predict(enc.transform(z))
    # An unbinned linear baseline separates gains due to encoding from Ridge.
    scale = StandardScaler()
    plain = Ridge(alpha=10).fit(scale.fit_transform(x), y)
    yield "Ridge", plain.predict(scale.transform(z))
    rf = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=2)
    yield "Random Forest", rf.fit(x, y).predict_proba(z)[:, 1]
    cat = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    yield "CatBoost", cat.fit(x, y).predict_proba(z)[:, 1]
    booster = lgb.train(
        dict(
            objective="binary",
            learning_rate=0.05,
            num_leaves=15,
            num_threads=2,
            seed=42,
            verbosity=-1,
            force_col_wise=True,
        ),
        lgb.Dataset(x, label=y),
        200,
    )
    yield "LightGBM", booster.predict(z, num_threads=2)


def main():
    DATA.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    scores = []
    for name, X, y in problems():
        y = y.to_numpy(dtype=int)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=512)
        for fold, (tr, va) in enumerate(cv.split(X, y)):
            x, z = matrices(X.iloc[tr], X.iloc[va])
            start = perf_counter()
            for model, risk in predictions(x, z, y[tr]):
                elapsed = perf_counter() - start
                scores.append([name, len(X), fold, model, roc_auc_score(y[va], risk), elapsed])
                start = perf_counter()
        df = pd.DataFrame(scores, columns=["problem", "n", "fold", "model", "auc", "seconds"])
        df.to_csv(RUNS / "binary.csv", index=False)
        print(
            df.pivot_table(index="problem", columns="model", values="auc").round(5).to_string(),
            flush=True,
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
