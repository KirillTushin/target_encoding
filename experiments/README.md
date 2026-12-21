# A five-dataset comparison

We tested whether learning separate weights for encoded columns helps over selecting ten columns and giving them equal weight. On these five binary tasks, the cross-fitted Ridge pipeline improved mean ROC AUC over the default classifier on every dataset. It beat Random Forest on two datasets. A tree ensemble led each task. On Wisconsin and Bank, Ridge on standardized inputs also beat Ridge on encoded inputs.

## Results

Each cell is mean validation ROC AUC over two repeats of five folds. The [fold-level results](fold_scores.csv) include elapsed fit and prediction time. Timing excludes shared input preparation, varies by machine and is only indicative.

| Dataset | Rows | Default TE | Pooled TE | TE + Ridge | Ridge | Random Forest | CatBoost | LightGBM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wisconsin | 569 | 0.9838 | 0.9849 | 0.9914 | 0.9937 | 0.9899 | 0.9937 | **0.9945** |
| Spambase | 4,601 | 0.9032 | 0.9511 | 0.9764 | 0.9512 | 0.9871 | 0.9878 | **0.9884** |
| Wine, red | 1,599 | 0.8025 | 0.8041 | 0.8184 | 0.8169 | **0.8935** | 0.8759 | 0.8644 |
| Bank | 4,521 | 0.6983 | 0.7178 | 0.7123 | 0.7212 | 0.7317 | **0.7579** | 0.7384 |
| Credit default | 30,000 | 0.7536 | 0.7552 | 0.7725 | 0.7170 | 0.7664 | **0.7852** | 0.7840 |

The folds reuse observations. Small differences should be treated as descriptive. These are exploratory random row splits with fixed model settings. Duplicates may occur across folds. No tuning budget, independent test set, grouped split or chronological evaluation was used. The pooled and Ridge variants change several settings together, so gains cannot be attributed solely to the choice of weights.

## Protocol

- Each model sees the same outer folds generated with `RepeatedStratifiedKFold` and seed 512. The common one-hot encoder for string columns is fitted inside each outer training fold. Tree models use the same numeric matrices as the other candidates.
- Default TE averages up to ten columns with the greatest training spread. Pooled TE averages all columns with six quantile bins and smoothing weight 30.
- TE + Ridge uses that quantile configuration with five shuffled inner folds and seed 17. Ridge learns weights on cross-fitted features with penalty 10. The plain Ridge control uses standardized raw features with the same penalty. We use both Ridge outputs as ranking scores.
- Random Forest uses 250 trees. CatBoost uses 300 iterations with depth 6. LightGBM uses 200 rounds with 15 leaves. Both boosting models use learning rate 0.05. See [the script](benchmark.py) for all parameters.

## Run locally

From the repository root with Python 3.12, install the pinned benchmark packages and run the module.

```sh
python -m pip install -r experiments/requirements.txt
python -m experiments.benchmark
```

The runner uses the built-in scikit-learn copy of Wisconsin and downloads the remaining public archives from UCI. It prints their SHA-256 digests and writes local results to `experiments/runs/binary.csv`. No original datasets are included in this repository.

## Data and targets

- [Breast Cancer Wisconsin Diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) uses the binary labels supplied by scikit-learn.
- [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) uses the spam indicator.
- [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) uses red wines and defines positive as a score of at least six.
- [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) uses the small bank.csv sample and the subscription label. Call duration is excluded because it is unavailable before the call ends.
- [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) uses the next-month default indicator and excludes the identifier.
