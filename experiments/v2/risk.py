"""Paired risk ranking on Burk et al. v2.2 repeated CV assignments."""

import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index as reference_c
from threadpoolctl import threadpool_limits

from target_encoding.survival import SurvivalRanker, concordance_index

from .audit import digest
from .control import OUT, PROTOCOL
from .data import prepare
from .fetch import CACHE, SURVIVAL


def files(name):
    for base in ("datasets", "resamplings/repeated_cv"):
        rel = f"{base}/{name}.csv"
        path = CACHE / rel.replace("/", "_")
        if (CACHE / "survival.zip").exists():
            with ZipFile(CACHE / "survival.zip") as archive:
                (entry,) = [f for f in archive.namelist() if f.endswith("/" + rel)]
                content = archive.read(entry)
                if path.exists():
                    assert path.read_bytes() == content
                else:
                    path.write_bytes(content)
        yield path


def problem(data, name):
    x = pd.read_parquet(CACHE / f"{data}.pq", engine="fastparquet")
    sample, assignments = files(name)
    src = pd.read_csv(sample)
    assert set(src.columns) == set(x.columns)
    for col in x.columns:
        if not x[col].astype(str).equals(src[col].astype(str)):
            np.testing.assert_allclose(
                x[col].astype(float), src[col].astype(float), rtol=1e-6, atol=1e-8
            )
    y = x[["status", "time"]].to_numpy(dtype=float)
    x = x.drop(columns=["time", "status"])
    folds = []
    parts = pd.read_csv(assignments)
    for _, block in parts.groupby("iteration"):
        assert np.array_equal(np.sort(block.row_id), np.arange(len(x)) + 1)
        tr, va = (block.loc[block["set"] == s, "row_id"].to_numpy() - 1 for s in ("train", "test"))
        assert len(tr) + len(va) == len(x)
        folds.append((tr, va))
    assert np.all(np.bincount(np.concatenate([v for _, v in folds])) == len(folds) // 3)
    return x, y, folds, {p.name: digest(p) for p in (sample, assignments)}


def cox(x, z, y):
    # Constant columns can occur in small training folds.
    mask = x.std(axis=0) > 0
    frame = pd.DataFrame(x[:, mask])
    frame.columns = frame.columns.astype(str)
    valid = pd.DataFrame(z[:, mask], columns=frame.columns)
    frame["time"] = y[:, 1]
    frame["status"] = y[:, 0]
    m = CoxPHFitter(penalizer=0.1).fit(frame, duration_col="time", event_col="status")
    return m.predict_log_partial_hazard(valid).to_numpy()


def main():
    directory = OUT / "survival"
    directory.mkdir(exist_ok=True, parents=True)
    params = dict(PROTOCOL["survival"])
    params["max_bins"] = tuple(params["max_bins"])
    hashes = {}
    for data, name in SURVIVAL.items():
        frame, y, parts, source = problem(data, name)
        hashes.update(source)
        for fold, (tr, va) in enumerate(parts):
            path = directory / f"{data}-{fold}.json"
            if path.exists():
                continue
            x, z = prepare(frame, tr, va)
            records = []
            for key, est in [
                (
                    "base",
                    SurvivalRanker(n_iter=1, objective="residual", max_bins=4, learning_rate=1.0),
                ),
                ("candidate", SurvivalRanker(**params)),
                ("cox", None),
            ]:
                t = perf_counter()
                risk = cox(x, z, y[tr]) if est is None else est.fit(x, y[tr]).predict(z)
                elapsed = perf_counter() - t
                value = concordance_index(y[va], risk)
                np.testing.assert_allclose(
                    value, reference_c(y[va, 1], -risk, y[va, 0]), atol=1e-12
                )
                records.append(
                    dict(
                        name=name,
                        k=-1,
                        task=data,
                        fold=fold,
                        model=key,
                        primary=value,
                        fit_predict=elapsed,
                    )
                )
            path.write_text(json.dumps(records))
        print(name, len(parts), flush=True)
    (OUT.parent / "risk_sources.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
