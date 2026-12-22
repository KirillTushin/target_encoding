"""Compare frozen local scores with the published AMLB 2023Q2 fold results."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
SHA256 = "b248b83031189bd16aa558315c6666c1083418b40a2a083d81573952bb71c69f"
METRICS = {"binary": "auc", "multiclass": "neg_logloss", "regression": "neg_rmse"}
KEY = ["constraint", "framework", "version", "task"]


def local_scores():
    """Recover the shipped defaults, including the retained binary encoder."""
    tasks = json.loads((ROOT / "tasks.json").read_text())[12:]
    folds = pd.read_csv(RESULTS / "folds.csv", float_precision="round_trip")
    folds = folds[folds.task.isin([r[0] for r in tasks])].copy()
    encoder = np.where(folds.group == "binary", "base_encoder", "candidate_encoder")
    rows = folds[(folds.model == "candidate") | (folds.model == encoder)].copy()
    rows["method"] = np.where(rows.model == "candidate", "standalone", "pipeline")
    scores = rows.pivot(index=["task", "name", "group", "fold"], columns="method", values="primary")
    expected = {(t, name, i) for t, _, name, _, _ in tasks for i in range(10)}
    if set(scores.index.droplevel("group")) != expected or not np.isfinite(scores).all().all():
        raise ValueError("Incomplete local results")
    scores = scores.reset_index()
    scores["metric"] = scores.group.map(METRICS)
    return scores


def compare(archive, local):
    """Match task and fold, discarding the whole task for incomplete framework runs."""
    archive = archive[archive.source == "2023Q2"].copy()
    archive["task"] = archive.id.str.removeprefix("openml.org/t/").astype(int)
    matched = archive.merge(
        local, on=["task", "fold"], validate="many_to_one", suffixes=("", "_te")
    )
    if matched.duplicated(KEY + ["fold"]).any():
        raise ValueError("Ambiguous published fold")
    if not (matched.metric.eq(matched.metric_te) & matched.type.eq(matched.group)).all():
        raise ValueError("Incompatible task type or metric")
    # AMLB maximizes result. Its dedicated loss and RMSE columns are positive.
    matched["reference"] = np.where(matched.metric == "auc", matched.result, -matched.result)
    valid = np.isfinite(matched.reference) & matched["info"].isna()
    for metric in METRICS.values():
        reference = matched[metric.removeprefix("neg_")]
        valid &= (matched.metric != metric) | (matched.reference == reference)
    valid_rows = matched.loc[valid].copy()
    valid_rows = valid_rows[valid_rows.groupby(KEY).fold.transform("size") == 10].copy()
    direction = np.where(valid_rows.metric == "auc", 1, -1)
    for model in ["standalone", "pipeline"]:
        valid_rows[f"{model}_wins"] = (valid_rows[model] - valid_rows.reference) * direction > 0
    return (
        valid_rows.groupby(KEY + ["name", "metric"], as_index=False)
        .agg(
            reference=("reference", "mean"),
            standalone=("standalone", "mean"),
            pipeline=("pipeline", "mean"),
            standalone_folds_won=("standalone_wins", "sum"),
            pipeline_folds_won=("pipeline_wins", "sum"),
        )
        .sort_values(KEY)
        .reset_index(drop=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Path to the pinned amlb_all.csv (see AUTOML.md)"
    )
    parser.add_argument("--check", action="store_true", help="Verify the saved comparison")
    args = parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != SHA256:
        parser.error("Expected the AMLB snapshot specified in AUTOML.md")
    archive = pd.read_csv(args.archive, low_memory=False, float_precision="round_trip")
    pairs = compare(archive, local_scores())
    path = RESULTS / "automl.csv"
    if args.check:
        pd.testing.assert_frame_equal(pairs, pd.read_csv(path), rtol=1e-12, atol=1e-12)
    else:
        pairs.to_csv(path, index=False, float_format="%.15g")
    sign = np.where(pairs.metric == "auc", 1, -1)
    for model in ["standalone", "pipeline"]:
        pairs[model] = (pairs[model] - pairs.reference) * sign > 0
    print(
        pairs.groupby(KEY[:-1])
        .agg(tasks=("task", "size"), standalone=("standalone", "sum"), pipeline=("pipeline", "sum"))
        .to_string()
    )


if __name__ == "__main__":
    main()
