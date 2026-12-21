# How the standalone estimators learn

Each step fits a separate table of target statistics per input column. For a group of size n and a working target with training mean μ, the estimate is

```text
estimate = (sum of working targets in the group + alpha × μ) / (n + alpha)
```

Empty groups receive μ, including when alpha is zero. Numeric boundaries, group counts and feature rankings use the training sample. The fitted model stores selected tables. It discards row assignments. At prediction, each row follows the saved boundaries independently of other rows.

## Joint features

An interaction groups rows by the tuple of their individual codes. String categories and pandas categorical labels keep their identities. Continuous values follow the same numeric boundaries as the individual features. For example, with `interactions=[("city", "age")]`, people in Paris aged 21 and 23 share a group if their ages fall in the same interval. A new combination receives the prior even if each individual value appeared in training. Sparse, high-cardinality products store observed combinations and one fallback slot.

`TargetEncoder.fit_transform` learns every boundary, group and mean again inside each fold. The joint columns follow the original ones in the requested order, with one value per class for multiclass targets. For the predictors, each group competes for the same `used_features` slots as individual columns. Each step uses its current bin resolution. The fitted `interactions_` tuple maps the extra feature positions back to input indices, starting at `n_features_in_`. Selection by spread can favor sparse groups. Check the effect on new rows before enabling a long list.

## A regression step

Suppose the mean price is 100. Two items in a group sold for 115 and 125. Their residuals are 15 and 25. With alpha 10 and global mean residual zero, the group adds (15 + 25) / (2 + 10) = 3.333. With one selected feature and learning rate 0.5 the next prediction is 101.667. The next step fits the remaining residuals.

The default selection rule ranks features by the sum of count-weighted variances of the updates across outputs. At each step the top `used_features` estimates are averaged and multiplied by `learning_rate`. A tuple of bin counts cycles through resolutions. For example, `max_bins=(4, 8, 16)` repeats after three steps. Repeated resolutions reuse numeric partitions within a bounded training cache.

With `selection="validation"`, three shuffled partitions of the training rows estimate each column's squared-error improvement over predicting the fold mean. This selects a fixed shortlist before the first step. Use a separate outer split to evaluate it.

## Classification

The single-step rule averages smoothed probabilities. With multiple steps the initial scores are logarithms of class priors. For each class and row compute the indicator minus the current probability p, and curvature p × (1 − p). Smooth these quantities separately. Divide the group residual by the larger of the group curvature and 0.000001, then multiply by (K − 1) / K for K classes. Clip each correction to [−2, 2] before averaging. Apply softmax to obtain the next probabilities.

## Right-censored outcomes

A machine still operating on day 90 has survived at least 90 days. The two-column target records whether a failure was observed and the elapsed observation time. For an observed failure use 1, for a censored observation use 0. A two-field structured array in the same order works too.

```python
import numpy as np
from target_encoding.survival import SurvivalRanker

X = np.array([[0], [1], [1], [0], [1], [0]])
y = np.array([[1, 10], [0, 40], [1, 30], [1, 12], [0, 60], [1, 18]])
ranker = SurvivalRanker().fit(X, y)
risks = ranker.predict([[0], [1]])
assert risks[0] > risks[1]
```

At event time t, divide the number of events by the sum of exp(score) among all observations still at risk. This is the Breslow increment. Accumulate increments through each observation time and multiply by the observation's exp(score) to obtain the expected number of events. Scores are clipped to [−20, 20] for exponentiation.

The residual rule fits observed minus expected events. The hazard rule fits the logarithm of the ratio of their smoothed group means, with a floor of 10⁻¹² and a default correction limit of [−0.5, 0.5]. The returned score ranks earlier failures higher. It has no time units. The estimator does not estimate a survival curve.

Harrell's C counts comparable pairs where the observed earlier event has higher risk. A risk tie contributes half a point. At equal times an observed event precedes censoring and two events are incomparable. The implementation sweeps distinct times in reverse order and uses a tree of risk ranks to count pairs in O(n log n). No comparable pairs raises an error.

### Optional risk aggregation

Use `selection="stable"` when an apparent effect might come from only a few rows. Each step draws three independent half-samples without replacement from the training set. It scores each feature by the smallest standard deviation of its corrections across the three samples. These subsamples change the ranking, while the correction tables use all training observations. Set an integer `random_state` for repeatable draws.

The default `selection="spread"` uses the full training standard deviation. Set `weighting="spread"` to weight the selected features in proportion to their ranking scores plus 10⁻¹². The default gives them equal weight. With `center=True`, every step subtracts its training mean correction, including when predicting future observations. A prediction never depends on other rows in its batch.

For `objective="hazard"`, a positive `max_delta` bounds each log ratio before pooling. The default is 0.5. Set it to `None` to remove that bound. Unbounded updates can amplify noise in small groups. Compare these options on separate validation data before choosing them.

```python
model = SurvivalRanker(
    objective="hazard", max_bins=(4, 2, 8), n_iter=6, used_features=3,
    selection="stable", random_state=17, center=True, max_delta=0.5,
)
model.fit(X, y)
assert np.isfinite(model.predict(X)).all()
```
