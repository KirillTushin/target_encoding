"""Audit task identities, exact row overlaps, fold membership, versions and file digests."""

import hashlib
import json

import numpy as np
import pandas as pd

from .data import folds, read_task
from .fetch import CACHE, ROOT, SURVIVAL, TASKS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(row):
    task, data, name, n, k = row
    meta = json.loads((CACHE / f"{data}.json").read_bytes())["data_set_description"]
    files = [f"{data}.json", f"{data}.pq"]
    if task:
        X, y = read_task(row)
        parts = folds(row)
        files += [f"t{task}.json", f"{task}.arff"]
        if k:
            assert all(
                len(np.unique(y[a])) == k and (k > 2 or len(np.unique(y[b])) == k) for a, b in parts
            )
        label = next(
            i["data_set"]["target_feature"]
            for i in json.loads((CACHE / f"t{task}.json").read_bytes())["task"]["input"]
            if i["name"] == "source_data"
        )
    else:
        X = pd.read_parquet(CACHE / f"{data}.pq", engine="fastparquet").drop(
            columns=["time", "status"]
        )
        label = "status,time"
    hashes = pd.util.hash_pandas_object(X, index=False)
    return dict(
        name=name,
        id=data,
        task=task,
        version=meta["version"],
        source=meta.get("original_data_url", ""),
        license=meta.get("licence"),
        target=label,
        rows=len(X),
        features=X.shape[1],
        repeated=int(hashes.duplicated().sum()),
        files={fn: digest(CACHE / fn) for fn in files},
    ), hashes.to_numpy()


def audit():
    groups = {}
    manifest = []
    missing = []
    for row in TASKS + [[None, k, v, None, None] for k, v in SURVIVAL.items()]:
        if not (CACHE / f"{row[1]}.pq").exists():
            missing.append(row[2])
            continue
        meta, hashes = inspect(row)
        for previous, values in groups.setdefault(meta["features"], {}).items():
            shared = len(np.intersect1d(values, hashes))
            if shared:
                raise ValueError(f"{previous} and {row[2]} share {shared} input rows")
        groups[meta["features"]][row[2]] = hashes
        manifest.append(meta)
        print(
            meta["name"],
            meta["rows"],
            meta["features"],
            meta["repeated"],
            str(meta["source"])[:65],
            flush=True,
        )
    path = ROOT / "runs" / "v2" / "data.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    if missing:
        raise SystemExit(f"Still missing {missing}")


if __name__ == "__main__":
    audit()
