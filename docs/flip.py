"""One-label sensitivity test. Install with pip install target-encoding==2.0.0."""

import json

from sklearn.model_selection import PredefinedSplit
from target_encoding import TargetEncoder

ROUTES = ["A", "A", "B", "B"] * 3
LATE = [1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0]
FOLDS = [i // 4 for i in range(len(LATE))]
X = [[r] for r in ROUTES]


def features(labels, alpha):
    enc = TargetEncoder(
        split=PredefinedSplit(FOLDS), alpha=alpha, target_type="binary", n_jobs=1
    )
    held_out = enc.fit_transform(X, labels)
    # Deliberately apply the full table back to its own training rows for comparison.
    full = enc.transform(X)
    return [v.ravel().round(10).tolist() for v in (held_out, full)]


def experiment():
    result = {"routes": ROUTES, "late": LATE, "folds": FOLDS}
    for alpha in (0, 4):
        rows = [features(LATE, alpha)]
        for i, label in enumerate(LATE):
            changed = LATE.copy()
            changed[i] = 1 - label
            rows.append(features(changed, alpha))
            assert rows[-1][0][i] == rows[0][0][i]
            assert rows[-1][1][i] != rows[0][1][i]
        result[str(alpha)] = rows
    return result


if __name__ == "__main__":
    print(json.dumps(experiment(), separators=(",", ":")))
