"""When every category averages 50%, a pair can still predict purchases.

Run with Python after installing target-encoding==2.0.0 from PyPI.
This synthetic example is designed to contain an interaction.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from target_encoding import TargetEncoder

# Give each region and day type a 50% purchase rate by construction.
pairs = np.array(
    [
        ["North", "weekday"],
        ["North", "weekend"],
        ["South", "weekday"],
        ["South", "weekend"],
    ]
)
purchases = [10, 90, 90, 10]
rng = np.random.default_rng(42)
X_train = np.repeat(pairs, 100, axis=0)
y_train = np.concatenate([np.arange(100) < n for n in purchases]).astype(int)
order = rng.permutation(len(y_train))
X_train, y_train = X_train[order], y_train[order]

# Draw 250 new outcomes per pair without reusing any training labels.
X_test = np.repeat(pairs, 250, axis=0)
y_test = rng.binomial(1, np.repeat([0.1, 0.9, 0.9, 0.1], 250))
print("Holdout purchases per pair", y_test.reshape(4, 250).sum(axis=1))

# The pipeline cross-fits training features and transforms the holdout separately.
models = {}
for name, interactions in [("Separate", None), ("With pair", [(0, 1)])]:
    model = make_pipeline(
        TargetEncoder(alpha=0, split=5, interactions=interactions),
        LogisticRegression(),
    )
    models[name] = model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]
    print(f"{name:10}  ROC AUC  {roc_auc_score(y_test, scores):.4f}")

# Inspect the features the second model receives for future visits.
encoder = models["With pair"][0]
features = encoder.transform(pairs)
np.testing.assert_allclose(features[:, :2], 0.5)
np.testing.assert_allclose(features[:, 2], np.array(purchases) / 100)
print("Region, day type, pair")
print(features)
print("New region on a weekday", encoder.transform([["West", "weekday"]])[0])

# Keep both models fixed and replace the holdout outcomes with fair coin flips.
print("Negative control")
y_control = rng.binomial(1, 0.5, len(y_test))
for name, model in models.items():
    scores = model.predict_proba(X_test)[:, 1]
    print(f"{name:10}  ROC AUC  {roc_auc_score(y_control, scores):.4f}")
