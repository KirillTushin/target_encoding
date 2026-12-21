"""One immutable row order and fixed outer folds per OpenML task."""

import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder

from .fetch import CACHE


def read_task(row):
    task, data, name, n, k = row
    meta = json.loads((CACHE / f"t{task}.json").read_bytes())["task"]
    target = next(
        t["data_set"]["target_feature"] for t in meta["input"] if t["name"] == "source_data"
    )
    frame = pd.read_parquet(CACHE / f"{data}.pq", engine="fastparquet")
    y = frame.pop(target)
    if len(frame) != n or y.isna().any() or (k and y.nunique() != k):
        raise ValueError(f"Bad metadata for {name}")
    if k:
        y = pd.factorize(y.astype(str), sort=True)[0]
    else:
        y = y.to_numpy(dtype=float)
    drop = {"id", "unitid", "school_name", "url", "university", "refid", "user_id", "product_id"}
    frame = frame.drop(columns=[c for c in frame if c.lower() in drop])
    return frame, y


def folds(row):
    task, _, _, n, _ = row
    path = CACHE / f"{task}.arff"
    with path.open() as f:
        for _i, line in enumerate(f):
            if line.strip().lower() == "@data":
                break
        else:
            raise ValueError("Missing @data")
    count = 3 if task >= 363000 else 10
    parts = pd.read_csv(
        path,
        skiprows=_i + 1,
        header=None,
        names=["kind", "id", "repeat", "fold"],
        dtype={"kind": "category", "id": np.int32, "repeat": np.int16, "fold": np.int16},
    )
    first = parts[parts["repeat"] == 0]
    assert len(first) == n * count
    seen = np.zeros(n, dtype=int)
    pairs = []
    for number in range(count):
        b = first[first.fold == number]
        assert np.array_equal(np.sort(b.id), np.arange(n))
        tr = b.loc[b.kind == "TRAIN", "id"].to_numpy()
        va = b.loc[b.kind == "TEST", "id"].to_numpy()
        assert len(tr) + len(va) == n and len(tr) and len(va)
        seen[va] += 1
        # OpenML can list TRAIN rows in target order. Restore row order first,
        # then apply the same label-blind permutation to every method.
        tr = np.random.default_rng(20261221 + number).permutation(np.sort(tr))
        pairs.append((tr, np.sort(va)))
    assert np.all(seen == 1)
    return pairs


def prepare(frame, tr, va):
    """Same numeric matrix for all methods, train-only medians and codebooks."""
    parts = []
    numeric = frame.select_dtypes(include="number")
    cats = frame.drop(columns=numeric.columns)
    if numeric.shape[1]:
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        parts.append((imputer.fit_transform(numeric.iloc[tr]), imputer.transform(numeric.iloc[va])))
    if cats.shape[1]:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        cats = cats.astype("string").fillna("__MISSING__").to_numpy(dtype=str)
        parts.append((enc.fit_transform(cats[tr]), enc.transform(cats[va])))
    return tuple(np.asfortranarray(np.column_stack(block)) for block in zip(*parts))
