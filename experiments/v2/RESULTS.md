# Benchmark results

[Overview](../../README.md) · [Sources](#benchmark-sources) · [Tree models](#external-models) · [AutoML](AUTOML.md) · [Timings](#speed-and-memory) · [Reproduce](#reproduce)

The standalone classifier and regressor improved over their respective references on **29 of 30** evaluation tasks. Against four fixed tree models, they led on **2 of 30**. The first comparison measures progress within the library. The second compares different model families.

## Benchmark sources

| Role | Official collection | Tasks used | Evaluation |
| --- | --- | ---: | --- |
| Development | [TabArena v0.1](https://www.openml.org/search?type=study&study_type=task&id=457) | 12 / 51 | First repeat, 3 folds |
| Classification | [AMLB classification](https://www.openml.org/search?type=study&study_type=task&id=271) | 20 / 71 | 10 folds per task |
| Regression | [AMLB regression](https://www.openml.org/search?type=study&study_type=task&id=269) | 10 / 33 | 10 folds per task |
| Survival | [Burk et al. archive](https://zenodo.org/records/19486864) | 6 | 96 held-out folds in total |

[TabArena, NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html) provided the development tasks. [AMLB, JMLR 2024](https://jmlr.org/papers/v25/22-0493.html) provided the separate evaluation tasks. The survival study appeared in [Bioinformatics](https://pubmed.ncbi.nlm.nih.gov/41992491/). The scores below are local runs on selected tasks. No official leaderboard rank follows from this evaluation.

[Task IDs](tasks.json) · [Frozen protocol](PROTOCOL.md) · [Parameters](protocol.json) · [Fold records](results/folds.csv) · [Task means](results/tasks.csv) · [Decisions](results/decisions.csv)

## Findings

Each task casts one vote after averaging over its folds. Higher AUC and concordance are better. For log loss and RMSE, a positive gain means a relative reduction in error. A one-step model is the multiclass reference because 1.2.0 supported binary classification only.

| Model or pipeline | Reference | Wins | Median gain | Default decision |
| --- | --- | ---: | ---: | --- |
| Binary classifier | 1.2.0 | 9/10 | +0.01714 AUC | 12 steps |
| Multiclass classifier | One step | 10/10 | 29.51% | 12 steps |
| Regressor | 1.2.0 | 10/10 | 20.83% | 24 steps |
| Binary + logistic | 1.2.0 | 5/10 | −0.00077 AUC | Keep 1.2.0 settings |
| Multiclass + logistic | scikit-learn TargetEncoder | 8/10 | 3.49% | 16 quantile bins, alpha 5 |
| Regression + Ridge | 1.2.0 | 8/10 | 1.73% | 30 quantile bins, alpha 10 |
| Risk ranker | One residual step | 5/6 | +0.00670 C | Keep one residual step |

**Two candidates stayed optional.** The binary encoder lost 0.00077 median AUC. The six-step hazard variant lost 0.01294 concordance on lung, beyond the allowed loss of 0.01. The shipped defaults retain the previous binary encoding and one residual step for ranking.

<details>
<summary><strong>Uncertainty, worst task and secondary metrics</strong></summary>

| Model or pipeline | 95% bootstrap interval | Worst gain |
| --- | ---: | ---: |
| Binary classifier | +0.00564 to +0.02182 | −0.00501 |
| Multiclass classifier | 15.29% to 60.63% | 8.39% |
| Regressor | 14.08% to 39.80% | 0.80% |
| Binary + logistic | −0.00479 to +0.01499 | −0.01132 |
| Multiclass + logistic | 0.001% to 21.41% | −0.99% |
| Regression + Ridge | 0.009% to 3.55% | −0.79% |
| Risk ranker | −0.00574 to +0.01355 | −0.01294 |

The standalone models changed mean binary log loss from 0.404 to 0.314 and mean macro F1 from 0.359 to 0.615. The median relative reduction in MAE was 25.50%. The worst binary task was Amazon employee access. Intervals describe these small groups of tasks and cannot establish general superiority.

</details>

## External models

The following table counts tasks where the standalone candidate beat the listed external model, with the same outer splits, features and input preprocessing. All models used fixed settings. The learners had different training costs. This comparison does not represent their best achievable performance.

| Task group | CatBoost | LightGBM | Random Forest | XGBoost |
| --- | ---: | ---: | ---: | ---: |
| Binary ROC AUC | 1/10 | 2/10 | 3/10 | 2/10 |
| Multiclass log loss | 0/10 | 3/10 | 1/10 | 1/10 |
| Regression RMSE | 1/10 | 2/10 | 3/10 | 2/10 |

Mean binary ROC AUC was 0.8261 for TE, 0.8515 for CatBoost, 0.8585 for LightGBM, 0.8463 for Random Forest and 0.8585 for XGBoost. The candidate beat all four on credit-g (AUC 0.79157, next best 0.78695) and OnlineNewsPopularity (RMSE 10950.90, next best 11004.60). The small margins do not establish superiority on new data. The six-step risk candidate beat the penalized Cox reference on four of six tasks.

## Published AutoML results

The [comparison with AMLB 2023Q2](AUTOML.md) matches the same 30 tasks by OpenML task ID, fold and metric. The standalone models beat at least one of AutoGluon, H2O AutoML, auto-sklearn and FLAML on credit-g, Mercedes-Benz and OnlineNewsPopularity. The strongest of these four systems beat standalone TE on each of the 30 tasks. The [full table](results/automl.csv) includes other configurations and both time budgets. We also [reran local timings](results/paired.csv) sequentially on credit-g and Mercedes-Benz. This retrospective comparison did not affect the frozen defaults.

## What was held out

We checked 10 binary, 10 multiclass and 10 regression tasks. No task from the development set was reused. The two final development downloads were checked after the configuration freeze.

<details>
<summary><strong>Splits, duplicate rows, sensitivity checks and warnings</strong></summary>

- **Development** used 12 [TabArena v0.1 tasks](https://papers.neurips.cc/paper_files/paper/2025/hash/1697e3fb412da11dc9488249f9e7bbc9-Abstract-Datasets_and_Benchmarks_Track.html) with the first official repeat of three folds. [Development results](results/development.csv) include six standalone choices and six encoders paired with three downstream estimators. Median per-task rank correlations of encoder settings were about 0.59 between the linear model and either Extra Trees or LightGBM. On splice the linear and Extra Trees ranking correlation was −0.35. We therefore checked all six configurations with each learner.
- **Confirmation** used 10 binary, 10 multiclass and 10 regression tasks from [AMLB](https://jmlr.org/papers/v25/22-0493.html), with all 10 official folds from [OpenML classification](https://www.openml.org/search?type=study&study_type=task&id=271) and [regression](https://www.openml.org/search?type=study&study_type=task&id=269). We froze the candidates in commit `708e041`. [Input manifest](results/data.json) records provenance, versions, duplicate counts and SHA-256 digests. The 42 OpenML task datasets have distinct IDs. No exact common rows were detected by input-row hashes among same-width tables. This check cannot exclude every derivative or shared source.
- **Censoring** used six separate datasets and 96 repeated-CV assignments from [Burk et al.](https://pubmed.ncbi.nlm.nih.gov/41992491/). The [archive](https://zenodo.org/records/19486864) was checked against its published checksum. Row order and values matched the reference CSV files. The [file digests](results/risk_sources.json) cover all six datasets and assignments. All concordance values were checked against lifelines with the sign reversed for predicted risk.
- **Statistical uncertainty** uses 20,000 paired bootstrap resamples of whole tasks, seed 20261221. Intervals are descriptive for these small selected groups. The [decision file](results/decisions.csv) includes the range of median effects after leaving out one task at a time. Folds from one dataset are dependent.
- **Sensitivity to duplicate rows** was measured after the primary comparison using five grouped folds on each of the six AMLB tasks with at least 5% repeated input rows. Identical feature vectors stayed together. The standalone candidate improved on all six [grouped comparisons](results/grouped.csv). This does not rule out correlations between distinct records of the same subject.
- **Warnings** include five yeast folds where the rare class had only four training examples for the reference encoder. We preserved all classes in evaluation. Logistic regression hit 500 iterations for the new encoder in jannis fold 7. Increasing the cap to 3000 in a separate check gave 545 iterations and reduced fold log loss from 0.78202 to 0.78176. We kept the original score and settings. The [installed-wheel verification](results/verification.json) reproduced all 600 selected primary metrics.

</details>

## Speed and memory

The [raw timings](results/speed.json) compare 1.2.0 with an early 2.0.0 build, before the batched histograms and parallel execution added later. We ran 10 paired trials after warm-up, alternating package order on the same Apple Silicon machine. Both builds use the same one-step binary settings and the same five-fold encoder. Values are median times in milliseconds for 1.2.0 → early 2.0.0.

| Operation | Continuous, 12,000 × 32 | Discrete, 24,000 × 16 |
| --- | ---: | ---: |
| Encoder fit | 26.0 → 9.6 | 9.8 → 8.3 |
| Fit and cross-fit | 161.1 → 64.6 | 80.0 → 61.4 |
| Transform | 9.4 → 3.0 | 7.0 → 2.5 |
| Classifier fit | 53.1 → 13.0 | 31.1 → 11.6 |
| Predict probabilities | 9.4 → 1.3 | 7.0 → 1.9 |

The serialized classifier shrank by factors of 5.0 and 1.8 respectively. Median peak process RSS rose by roughly 2%, including interpreter and libraries. The iterative defaults spend more time on accuracy. Across the 100 binary folds median fit time rose from 33 ms to 113 ms. Across the 100 regression folds it rose from 46 ms to 74 ms. Those fold timings include concurrent workloads and have lower precision than the paired measurements.

## Verify the archived results

Run the following command from the checkout with NumPy, pandas, requests and scikit-learn installed. It checks all 2,688 model and fold combinations for completeness, recomputes the task means, intervals and decisions, and compares them with the two summary tables. It needs no network access or training data. The separate installed-wheel replay below trains the estimators again.

```sh
python -m experiments.v2.report --check
```

## Reproduce

Use Python 3.12 in a fresh environment. Run the commands from the repository root in a POSIX shell. Use a clean checkout for each new experiment. The scripts resume completed per-fold outputs. Never reuse results after changing the data, model or protocol.

```sh
python -m pip install -r experiments/v2/requirements.txt build
python -m build --outdir dist/v2
python -m pip install --no-deps --target experiments/runs/v2/reference target-encoding==1.2.0
python -m pip install --no-deps --target experiments/runs/v2/candidate dist/v2/*.whl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.v2.fetch
python -m experiments.v2.audit
python -m experiments.v2.develop
python -m experiments.v2.selection
root="$PWD"
(
  cd experiments/runs/v2
  PYTHONPATH="$PWD/reference:$root" python -m experiments.v2.control old
  export PYTHONPATH="$PWD/candidate:$root"
  python -m experiments.v2.control new
  python -m experiments.v2.control external
  python -m experiments.v2.risk
  python -m experiments.v2.grouped
  python -m experiments.v2.verify
)
python -m experiments.v2.report
python -m experiments.v2.speed --old experiments/runs/v2/reference --new experiments/runs/v2/candidate
```

The benchmark uses dense tables with train-only ordinal category codes and medians for both releases. This gives every estimator the same numeric inputs. It does not exercise each booster's native categorical support. Very large tasks can require several gigabytes per worker. Use `--workers 1` on the control commands when memory is limited.
