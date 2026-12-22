# Validation protocol for the 2.0 candidate

[Results](RESULTS.md) · [Task sources](RESULTS.md#benchmark-sources) · [Task IDs](tasks.json) · [Frozen parameters](protocol.json)

The study plan below records the criteria used to select defaults. The later [comparison with published AutoML runs](AUTOML.md) had no role in those decisions.

| Task | Minimum wins | Minimum median gain | Maximum single loss |
| --- | ---: | ---: | ---: |
| Binary classification | 7 / 10 | 0.002 AUC | 0.010 AUC |
| Multiclass classification | 7 / 10 | 1% in log loss | 5% in log loss |
| Regression | 7 / 10 | 1% in RMSE | 5% in RMSE |
| Survival | 5 / 6 | 0.005 C | 0.010 C |

## Scope

The task allowlist in tasks.json is fixed. Each row gives the OpenML task, dataset, name, size and number of classes (zero for regression). The first 12 tasks are for development. The other 30 are from AMLB. The benchmark uses only these public sources and the separate survival collection.

## Freeze before scoring

Select one configuration per target in protocol.json. Use the same defaults in the binary and multiclass candidate for this evaluation. Compare with the published 1.2.0 wheel where applicable. For multiclass, compare the standalone estimator to one-step TE, and the encoder to scikit-learn TargetEncoder. Evaluate a separate Cox reference and a one-step residual baseline for censored targets.

The first ten available TabArena tasks informed the freeze. The two remaining development tasks, SDSS17 and superconductivity, will check the choices without changing them. The 12-step classifier retained most of the gain of the 24-step alternative while limiting its worst loss on seismic-bumps. For regression the 24-step model with three selected features won on all three early tasks. The encoder uses 5-fold quantile bins with alpha 5 and 16 bins for classification, alpha 10 and 30 bins for regression. All development configurations are in develop.py.

## Outer evaluation

Use all 10 official outer splits of each AMLB task, each row held out exactly once. Within training indices sort by row id and permute with seed 20261221 plus the fold number, independently of labels. Some OpenML split files list observations by class. Keep the permutation identical across methods. Use training medians and training ordinal codebooks for nominal columns. This tests the same dense matrix on both releases. High-cardinality codes may be binned as numbers. Compare direct categorical input separately.

Use a single fixed fit per method and outer fold, one thread per worker, no tuning or early stopping on control tasks. The budget is 300 fits per method, including the four fixed external references. Process audited tasks in batches, preserve all folds, resume failed jobs with unchanged settings, and withhold the decision until the full group has passed the data audit. For each task record package paths, file digests, code revision and outputs. A model change after reading results requires new independent tasks.

## Decision

Average each metric over the ten AMLB folds before comparing tasks. Use all supplied validation folds per dataset for survival. Use absolute increases for ROC AUC and Harrell C and relative reductions for log loss and RMSE. One task gets one vote. Each gate in protocol.json gives the task count, minimum number of strict wins, minimum median improvement and maximum single loss. Report secondary log loss, macro F1 and MAE respectively. A missing result cannot count as a win. Report paired task bootstrap intervals, leave-one-task-out sensitivity and limitations including repeated rows. These thresholds describe practical utility on the selected tasks.

Any passed AMLB direction allows release preparation after package correctness checks. Change defaults only in the passing directions. Keep opt-in settings in the others. Never infer standalone gains from downstream estimators. Reserve publication for a separate action.
