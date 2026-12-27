"""Refresh the data in benchmarks.html from the 2.0.0 archive, without training.

From the repository root, run `python examples/benchmarks.py` to update the
embedded JSON or append `--check` to verify it. Only the standard library is needed.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
TREES = ("catboost", "lightgbm", "rf", "xgboost")
MODELS = ("candidate", "base", *TREES)
TAG = '<script id="results" type="application/json">'


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def read_archive(source):
    """Keep the 30 AMLB controls, excluding development, survival and pipelines."""
    data = source / "results"
    controls = json.loads((source / "tasks.json").read_text(encoding="utf-8"))[12:]
    folds = defaultdict(dict)
    for row in rows(data / "folds.csv"):
        if row["group"] == "survival" or row["model"] not in MODELS:
            continue
        key = (int(row["task"]), row["name"], row["group"], row["model"])
        number = int(row["fold"])
        value = float(row["primary"])
        if number in folds[key] or not math.isfinite(value):
            raise ValueError(f"Bad fold {number} for {key}")
        folds[key][number] = value

    means = {}
    for row in rows(data / "tasks.csv"):
        if row["task"] == "survival":
            continue
        if row["name"] in means:
            raise ValueError(f"Duplicate task {row['name']}")
        means[row["name"]] = row

    output = []
    winners = []
    base_wins = 0
    for task, _, name, count, classes in controls:
        group = "regression" if not classes else "binary" if classes == 2 else "multiclass"
        record = means.pop(name)
        if record["task"] != group:
            raise ValueError(f"Unexpected family for {name}")
        scores = {}
        for model in MODELS:
            values = folds.pop((task, name, group, model))
            expected = float(record[model])
            if set(values) != set(range(10)) or not math.isclose(
                mean(values.values()), expected, rel_tol=1e-12
            ):
                raise ValueError(f"Incorrect fold set or mean for {name} and {model}")
            scores[model] = [expected, *(values[i] for i in range(10))]
        sign = 1 if group == "binary" else -1
        score = sign * scores["candidate"][0]
        if score > max(sign * scores[tree][0] for tree in TREES):
            winners.append(name)
        base_wins += score > sign * scores["base"][0]
        output.append(dict(id=task, name=name, group=group, rows=count, k=classes, scores=scores))

    if (
        means
        or folds
        or Counter(t["group"] for t in output) != dict(binary=10, multiclass=10, regression=10)
    ):
        raise ValueError("Unexpected tasks or folds")
    if set(winners) != {"credit-g", "OnlineNewsPopularity"} or base_wins != 29:
        raise ValueError("Review the page copy before updating changed results")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent / "experiments" / "v2")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--page", type=Path, default=HERE.parent / "docs" / "benchmarks.html")
    args = parser.parse_args()
    records = read_archive(args.source)
    # Retain exact scores, including very small differences. One JSON line per task.
    data = ",\n".join(json.dumps(t, separators=(",", ":"), allow_nan=False) for t in records)
    data = data.replace("<", r"\u003c")
    page = args.page
    html = page.read_text(encoding="utf-8")
    if html.count(TAG) != 1:
        raise ValueError("Expected one embedded data block")
    start = html.index(TAG) + len(TAG)
    end = html.index("</script>", start)
    updated = html[:start] + "\n[\n" + data + "\n]\n" + html[end:]
    if updated != html:
        if args.check:
            raise SystemExit("Embedded scores differ from the archive")
        page.write_text(updated, encoding="utf-8")
    print("Verified 30 tasks, 180 model means and 1,800 held-out scores.")


if __name__ == "__main__":
    main()
