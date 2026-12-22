# Comparing TE with AutoML

[Results](RESULTS.md) · [Task sources](RESULTS.md#benchmark-sources) · [Win counts](#how-often-did-te-win) · [Timings](#how-long-did-training-take-locally) · [Reproduction](#how-to-reproduce-the-comparison)

We compared the **standalone classifier and regressor** with four AutoML systems on the same 30 [OpenML tasks](tasks.json) and ten outer folds per task. The [AMLB 2023Q2 archive](https://github.com/PGijsbers/amlb-results) contains results for both one-hour and four-hour budgets. These are historical versions. The comparison cannot establish current state-of-the-art performance.

**Three tasks account for all the standalone wins** against these four systems. On the other 27 tasks, all four systems scored better at both budgets. The best of the four beat standalone TE on every task.

[All 613 matched comparisons](results/automl.csv) · [Local fold scores](results/folds.csv) · [Timing rerun](results/paired.csv) · [Release decisions](RESULTS.md)

## How often did TE win?

Each cell counts tasks with a strictly better ten-fold mean out of 30. The pipeline uses `TargetEncoder` followed by logistic regression for classification or Ridge for regression. The standalone model and pipeline were scored separately, with the same TE predictions for both time budgets.

| Published system | Standalone vs 1 h | Standalone vs 4 h | Pipeline vs 1 h | Pipeline vs 4 h |
| --- | ---: | ---: | ---: | ---: |
| AutoGluon 0.8.0, benchmark preset | 2 | 2 | 3 | 3 |
| H2O AutoML 3.40.0.4 | 2 | 2 | 1 | 2 |
| auto-sklearn 0.15.0 | 2 | 1 | 1 | 0 |
| FLAML 1.2.4 | 1 | 1 | 0 | 0 |

These four systems have complete coverage at both budgets using one main configuration per framework. The CSV also includes alternative presets, frameworks with partial coverage and the archive's Random Forest reference. For example, LightAutoML covered 29 tasks at each budget. Standalone TE beat it on one task at each budget.

## Which results stand out?

These are the three tasks where the standalone model beat at least one of the four systems. Each score is the mean over ten official folds. Bold marks the best score in each task column. The system budgets are one hour per fold.

| Model | [credit-g](https://www.openml.org/t/168757) AUC ↑ | [Mercedes-Benz](https://www.openml.org/t/233215) RMSE ↓ | [OnlineNews](https://www.openml.org/t/359941) RMSE ↓ |
| --- | ---: | ---: | ---: |
| Standalone TE | 0.79157 | 8.3313 | 10,950.90 |
| AutoGluon | **0.79552** | 8.5790 | 3,320,058.91 |
| H2O AutoML | 0.77886 | **8.2685** | 11,574.31 |
| auto-sklearn | 0.77819 | 8.2992 | 11,015.95 |
| FLAML | 0.78776 | 8.2704 | **10,928.67** |

- **credit-g** has 1,000 rows. TE beat H2O on 6 folds, auto-sklearn on 9 and FLAML on 7. It beat AutoGluon on 4 folds and trailed by 0.00395 AUC on average. The archive's separate Random Forest reference reached 0.80076. The encoder plus logistic regression scored 0.76257.
- **Mercedes-Benz** is the most consistent pairwise win. TE had lower RMSE than AutoGluon on all ten folds at both budgets. Its mean RMSE was 0.76% above the best of the four one-hour systems. The same test rows appear at both budgets, so this is one ten-fold comparison per budget.
- **OnlineNewsPopularity** illustrates why the fold results matter. Two AutoGluon errors exceeded 3 million RMSE in the one-hour archive. TE beat H2O and auto-sklearn on the mean while winning only 4 and 3 folds against them. FLAML won 9 folds and its average error was lower. TE's RMSE was just 0.20% higher.

### Typical gap to the best of the four

For each task we took the best mean score among the four published systems at that budget. The table shows the median shortfall of standalone TE over ten tasks per group. For losses we report `100 × (TE / best − 1)`. A small reference loss can produce a large relative gap.

| Task group | 1 h | 4 h |
| --- | ---: | ---: |
| Binary, AUC points below best | 0.0333 | 0.0335 |
| Multiclass, log loss above best | 94.9% | 96.0% |
| Regression, RMSE above best | 13.9% | 14.9% |

## How long did training take locally?

We reran two of the highlighted tasks sequentially on an Apple M4 Pro with one thread per model. The same preprocessed matrices went to each estimator. We timed one fit and one prediction on the full test fold after a warm-up, varying model order per fold. Times are medians over ten folds in milliseconds. Prediction means `predict_proba` on credit-g and `predict` on Mercedes-Benz.

### credit-g

| Fixed local model | AUC ↑ | Fit (ms) | Predict (ms) |
| --- | ---: | ---: | ---: |
| Standalone TE | **0.79157** | **7.67** | 0.473 |
| CatBoost | 0.78695 | 40.95 | **0.159** |
| LightGBM | 0.77705 | 14.76 | 0.824 |
| Random Forest | 0.78662 | 38.36 | 1.623 |
| XGBoost | 0.77833 | 14.46 | 0.286 |

### Mercedes-Benz

| Fixed local model | RMSE ↓ | Fit (ms) | Predict (ms) |
| --- | ---: | ---: | ---: |
| Standalone TE | 8.3313 | 226.3 | 1.218 |
| CatBoost | **8.2836** | 811.8 | **0.544** |
| LightGBM | 8.5506 | **58.7** | 2.584 |
| Random Forest | 8.5729 | 1,210.9 | 2.855 |
| XGBoost | 8.5533 | 139.5 | 0.874 |

TE trained fastest on every credit-g fold. CatBoost had the lowest median prediction time on both datasets. The [fixed configurations](control.py) include 100 boosting rounds for each booster and 64 trees for Random Forest. The archive uses a different Random Forest configuration. The local timing excludes shared preprocessing and loading. AutoML budgets are resource limits, so we do not divide them by local runtimes to claim speedups.

## How to reproduce the comparison

The [release protocol](PROTOCOL.md) used 12 TabArena development tasks and 30 separate AMLB tasks. The comparison with archived AutoML results was added after the release settings were chosen. These examples were selected after inspecting scores. They provide no independent test of model selection. Folds share training rows and a win count is descriptive.

1. Read the local [fold records](results/folds.csv). For the pipeline, use the retained binary settings (`base_encoder`) and the selected multiclass and regression settings (`candidate_encoder`). The [installed-wheel replay](results/verification.json) checks all 600 local scores. Each standalone fit uses the same defaults for its task type. No per-task tuning or ensembling was used.
2. Keep `source=2023Q2` in the published file. Join on OpenML task ID and fold, checking the target type and metric. Keep framework, preset, version and constraint separate. Require one valid score for each fold from 0 to 9. Missing or failed runs exclude that task for that configuration. For example, `mljarsupervised_perform` has conflicting `result` and `logloss` on jannis fold 0, so we exclude that pair.
3. Compute the unweighted mean of the ten scores. Maximize ROC AUC. Restore positive log loss and RMSE from AMLB's signed scores and minimize them. The CSV keeps AMLB's original metric names and displays positive losses. One task gets one vote. Fold counts use the precision published in the archive.

We used training-only median imputation, ordinal category codes and removed selected ID columns as documented in [data.py](data.py). The archived systems used their own preprocessing, hardware and software. These differences prevent a controlled comparison of algorithms or compute costs. See the [AMLB paper](https://jmlr.org/papers/v25/22-0493.html) and the [benchmark team's caveats](https://openml.github.io/automlbenchmark/results.html).

From the repository root, with NumPy and pandas installed, verify the full table without training. The script verifies the SHA-256 digest of `amlb_all.csv` from revision `43a87ff4` before reading it.

```sh
mkdir -p experiments/runs/v2
curl -fL https://raw.githubusercontent.com/PGijsbers/amlb-results/43a87ff4c44f847f5c785ca1c8714c8e9ddfb7f0/data/amlb_all.csv -o experiments/runs/v2/amlb_all.csv
python -m experiments.v2.automl experiments/runs/v2/amlb_all.csv --check
```

Omit `--check` to regenerate [the CSV](results/automl.csv). To rerun local timings after [setting up the benchmark data and dependencies](RESULTS.md#verify-the-archived-results), run the following command. The script checks all 100 rerun scores against the original records before updating [paired.csv](results/paired.csv).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.v2.paired
```
