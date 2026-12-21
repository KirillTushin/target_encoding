"""Recompute paired task-level gates from immutable per-fold records."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .control import CONTROLS, OUT, PROTOCOL
from .fetch import SURVIVAL


def group(k):
    if k == -1:
        return "survival"
    if k == 0:
        return "regression"
    if k == 2:
        return "binary"
    return "multiclass"


def calculate(pairs, kind):
    if kind in ("binary", "survival"):
        return pairs.candidate - pairs.base
    if (pairs.base <= 0).any():
        raise ValueError("Inspect nonpositive reference loss before reporting relative effects")
    return 1 - pairs.candidate / pairs.base


def gate(pairs, kind, method):
    diff = calculate(pairs, kind).to_numpy()
    n, min_wins, margin, tolerance = PROTOCOL["gates"][kind]
    if len(diff) != n:
        raise ValueError(f"{kind} requires {n} complete tasks")
    wins = int((diff > 0).sum())
    median = float(np.median(diff))
    worst = float(diff.min())
    rng = np.random.default_rng(20261221)
    boot = np.median(rng.choice(diff, (20000, n), replace=True), axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    loo = [np.median(np.delete(diff, i)) for i in range(n)]
    return dict(
        task=kind,
        method=method,
        sets=n,
        wins=wins,
        ties=int((diff == 0).sum()),
        median=median,
        low=low,
        high=high,
        worst=worst,
        min_loo=min(loo),
        max_loo=max(loo),
        passed=wins >= min_wins and median >= margin and worst >= -tolerance,
    )


def validate(frames):
    """Require one finite primary score per model and official outer fold."""
    models = (
        "base",
        "candidate",
        "base_encoder",
        "candidate_encoder",
        "catboost",
        "lightgbm",
        "rf",
        "xgboost",
    )
    counts = dict(gbsg=15, metabric=15, support=3, lung=30, veteran=30, check_times=3)
    expected = {
        (task, name, k, group(k), fold, model)
        for task, _, name, _, k in CONTROLS
        for fold in range(10)
        for model in models
    }
    expected.update(
        (task, name, -1, "survival", fold, model)
        for task, name in SURVIVAL.items()
        for fold in range(counts[name])
        for model in ("base", "candidate", "cox")
    )
    keys = ["task", "name", "k", "group", "fold", "model"]
    actual = set(frames[keys].itertuples(index=False, name=None))
    if actual != expected or len(frames) != len(expected):
        raise ValueError("Missing, repeated or unexpected fold records")
    if not np.isfinite(frames.primary).all():
        raise ValueError("All primary scores must be finite")


def score(frames, dest):
    validate(frames)
    dest.mkdir(exist_ok=True, parents=True)
    records = []
    task_rows = []
    for kind in ["binary", "multiclass", "regression", "survival"]:
        g = frames[frames.group == kind]
        means = g.pivot_table(index="name", columns="model", values="primary")

        def pair(suffix, means=means):
            return means[["base" + suffix, "candidate" + suffix]].set_axis(
                ["base", "candidate"], axis=1
            )

        for suffix in [""] if kind == "survival" else ["", "_encoder"]:
            pairs = pair(suffix)
            if not np.isfinite(pairs).all(axis=None):
                raise ValueError("Missing paired results")
            records.append(gate(pairs, kind, "encoder" if suffix else "standalone"))
            means["gain" + suffix] = calculate(pairs, kind)
        means.insert(0, "task", kind)
        task_rows.append(means)
    if task_rows:
        pd.concat(task_rows).to_csv(dest / "tasks.csv")
        pd.DataFrame(records).to_csv(dest / "decisions.csv", index=False)
        print(pd.DataFrame(records).round(5).to_string(index=False))


def check_archive(dest):
    """Verify the published aggregates offline without modifying the archive."""
    raw = pd.read_csv(dest / "folds.csv", float_precision="round_trip")
    with TemporaryDirectory() as temp:
        score(raw, Path(temp))
        for name in ("tasks.csv", "decisions.csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(dest / name),
                pd.read_csv(Path(temp) / name),
                rtol=1e-10,
                atol=1e-12,
            )
    print(f"Verified both summary tables from {len(raw)} fold records.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help=check_archive.__doc__)
    args = parser.parse_args()
    dest = Path(__file__).parent / "results"
    if args.check:
        return check_archive(dest)
    frames = []
    for name in ["new", "old", "external", "survival"]:
        for path in sorted((OUT / name).glob("*.json")):
            frames.extend(json.loads(path.read_text()))
    if not frames:
        parser.error("No raw scores found. Use --check for the archived comparison.")
    a = pd.DataFrame(frames)
    a["group"] = a.k.map(group)
    score(a, dest)
    a.to_csv(dest / "folds.csv", index=False)


if __name__ == "__main__":
    main()
