# Target means and standalone estimators

[Overview](../README.md) · [API](reference.md) · [Joint features](#joint-features) · [Regression](#a-regression-step) · [Classification](#classification) · [Survival](#right-censored-outcomes) · [Threads](#parallel-execution)

## What the encoder learns

Start with the [nine visits in the worked example](../README.md#how-the-numbers-are-calculated). Let `T` be the rows available to fit a table. During cross-fitting, `T` excludes the rows being encoded. During inference it contains all training rows. Each category or numeric bin `c` stores a count and a sum during fitting.

```math
\begin{array}{rl}
\mu_T &= \displaystyle\frac{1}{|T|}\sum_{i\in T}y_i \\
n_c &= \displaystyle\sum_{i\in T}\mathbf{1}[x_i=c] \\
s_c &= \displaystyle\sum_{i\in T}\mathbf{1}[x_i=c]\,y_i
\end{array}
```

The raw group mean ȳ is the group sum divided by the count (`s_c / n_c`). Smoothing blends that estimate with the overall mean. For a nonempty group the weights sum to one.

```math
E_T(c) = \frac{n_c}{n_c+\alpha}\bar{y}_c
+ \frac{\alpha}{n_c+\alpha}\mu_T
```

The count formula covers both observed and unseen categories. The explicit empty-group rule also applies when smoothing is zero.

```math
E_T(c) =
\begin{cases}
\displaystyle\frac{s_c+\alpha\mu_T}{n_c+\alpha} & n_c>0,\\
\mu_T & n_c=0.
\end{cases}
```

| Target | Value averaged for each row | Fitted fallback `target_mean_` |
| --- | --- | --- |
| Continuous | Numeric response | Overall mean |
| Binary | Indicator of the second sorted label for explicit binary mode | Positive rate |
| Multiclass | One indicator per class | Vector of class frequencies |

For a multiclass group, each class uses the same denominator. Write `p_k` for the training frequency of class `k` and `n_{c,k}` for its count in group `c`.

```math
\widehat{p}_{c,k} = \frac{n_{c,k}+\alpha p_k}{n_c+\alpha}
```

For an unseen group use the training frequencies directly. The probabilities sum to one because the class counts sum to the group count and the class frequencies sum to one. The order is feature first, then class. Missing inputs get their own group. Each cross-fitted block learns its own means, boundaries and optional pair selection. The fitted object retains only the full-training tables and their metadata.

For another explanation of why training features need cross-fitting, see the [scikit-learn demonstration](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_target_encoder_cross_val.html). Its encoder has a different API and smoothing rule.

## Joint features

An interaction groups rows by the tuple of their individual codes. String categories and pandas categorical labels keep their identities. Continuous values follow the same numeric boundaries as the individual features. For example, with `interactions=[("city", "age")]`, people in Paris aged 21 and 23 share a group if their ages fall in the same interval. A new combination receives the prior even if each individual value appeared in training. Sparse, high-cardinality products store observed combinations and one fallback slot.

`TargetEncoder.fit_transform` learns every boundary, group and mean again inside each fold. The joint columns follow the original ones in the requested order, with one value per class for multiclass targets. For the predictors, each group competes for the same `used_features` slots as individual columns. Each step uses its current bin resolution. The fitted `interactions_` tuple maps the extra feature positions back to input indices, starting at `n_features_in_`. Selection by spread can favor sparse groups. Check the effect on new rows before enabling a long list.

| Training observation | What the pair learns |
| --- | --- |
| Paris, 21 and Paris, 23 | A shared estimate if both ages land in the same bin |
| Paris, 46 | A separate estimate if the age bin differs |
| Known city and known bin, unseen together | The training prior |

## Automatic pair selection

With `interactions="auto"`, the model screens pairs once per fit. It uses up to 4,096 training rows, sampled without replacement with a fixed seed of 17 for larger inputs. Numeric screening uses the largest bin count in the schedule, capped at eight. Columns with one observed level or over 64 observed levels are excluded from the search. All original columns remain available to the estimator.

1. Estimate the squared error of each individual table using a leave-one-out mean. Keep up to 24 inputs with the highest gain over the leave-one-out global mean.
2. Score their joint tables the same way, at most 276 pairs. Subtract the larger of zero and the two marginal gains. Sort by this incremental gain, breaking ties in input order. Keep at most `max_interactions` positive pairs. The default limit is one.
3. Learn the selected tables on **all** fitting rows at the requested resolutions. The usual `used_features` limit still applies. Increasing `interaction_alpha` shrinks rare joint cells toward the prior. It defaults to `max(alpha, 20)` in auto mode. Explicit groups and all pairs use `alpha` unless overridden.

For a centered target, cell size m, cell sum S, sample size n and smoothing a, the estimate excluding row i is

```math
\widehat{y}_{-i} = \frac{S-y_i\left(1+\frac{a}{n-1}\right)}{m-1+a}
```

A singleton receives the leave-one-out prior. The implementation uses sums and sums of squares by group. The predictor uses numeric targets for regression, one-hot class indicators for classification, and initial martingale residuals for survival. This calculation holds the bin boundaries and working targets fixed. It is an inexpensive screening heuristic. The fitted `interaction_scores_` are in squared target units, and can be optimistic after ranking many pairs. Searching the top 24 columns may miss a pure interaction with weak marginal signal on wide inputs.

For `TargetEncoder.fit_transform`, screening and binning repeat independently inside each training fold. The extra columns are named `interaction_1`, `interaction_2` and so on, up to the smaller of the limit and the number of possible pairs. Each column holds that rank's encoding in the current fold. Unfilled positions use the training prior. Multiclass outputs retain one column per class per rank. At inference `interactions_` describes the selection fitted on all training rows. Setting `interactions=None` disables the search.

## A regression step

Suppose the overall training mean is 100. Two items in one group sold for 115 and 125. Use one selected feature, smoothing weight 10 and learning rate 0.5.

| Step | Calculation | Result |
| --- | --- | ---: |
| Initial prediction | Mean across training rows | 100 |
| Residual sum in this group | (115 − 100) + (125 − 100) | 40 |
| Smoothed update | (40 + 10 × 0) / (2 + 10) | 3.333 |
| Next prediction | 100 + 0.5 × 3.333 | **101.667** |

The initial global mean residual is zero. Each subsequent step fits the remaining residuals.

The default selection rule ranks features by the sum of count-weighted variances of the updates across outputs. At each step the top `used_features` estimates are averaged and multiplied by `learning_rate`. A tuple of bin counts cycles through resolutions. For example, `max_bins=(4, 8, 16)` repeats after three steps. Repeated resolutions reuse numeric partitions within a bounded training cache.

With `selection="validation"`, three shuffled partitions of the training rows estimate each column's squared-error improvement over predicting the fold mean. This selects a fixed shortlist before the first step. Use a separate outer split to evaluate it.

## Classification

The single-step rule averages smoothed probabilities. With multiple steps, start from the logarithm of each class prior.

1. For each class, subtract the current probability *p* from its indicator. Compute the curvature *p* × (1 − *p*).
2. Smooth residuals and curvatures separately within each group. Divide the residual estimate by the curvature estimate, using a minimum denominator of 0.000001.
3. For *K* classes, multiply by (*K* − 1) / *K* and clip to [−2, 2]. Average the selected corrections, apply the learning rate and update the scores.
4. Apply softmax to get the next probabilities.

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

<details>
<summary><strong>Optional risk aggregation and limits</strong></summary>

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

</details>

## Parallel execution

`n_jobs` limits the number of threads within a single call. Positive integers set the limit directly. Negative integers follow joblib conventions, so `-1` allows all available CPUs and `-2` reserves one, with a minimum of one worker. Zero raises an error. `None` uses the joblib context's effective count, which defaults to one. The implementation uses a local thread pool even when the surrounding joblib backend uses processes.

- The encoder can cross-fit independent folds concurrently. Each fold fits its own partitions and selects its own pairs. Workers write to disjoint rows. If the estimated input copies exceed 256 MiB, folds run in sequence and columns can run concurrently within a fold.
- Predictors can score independent pairs, validation folds and groups of columns concurrently. Every boosting step waits for the previous step. Ranking uses input order to break ties. Predictions split by rows to preserve the order of updates within each row.
- The scheduler starts threads only for sufficiently large blocks. Small tables benefit from computing several histograms in one pass over disjoint ranges of group codes. Separate smoothing strengths use separate batches. Tables fitted on the full training rows can reuse the bin assignments from pair selection when the resolution matches.

Use one level of parallelism at a time. For parallel outer cross-validation, set `n_jobs=1` on the inner model. To compare settings on your machine, prepare the [benchmark data](../experiments/v2/README.md) and run `python -m experiments.v2.parallel` from the repository root. The script checks predictions across worker counts and records wall times after warm-up.
