# Turbofan Remaining Useful Life Prediction (NASA C-MAPSS FD001)

ENGR 418 Applied Machine Learning for Engineers, UBC Okanagan. Solo project by Ian Su.

> **Status:** Experiments 1 (baselines on raw features) and 2 (rolling-window features, feature selection, PCA) are
> finished. Experiment 3 (comparison with bootstrap intervals) follows.

## Objective

Predict how many operating cycles a turbofan engine has left from its sensor history. Reproduce three classical
baselines (Linear Regression, Random Forest, Gradient Boosting), then test whether rolling-window degradation features,
feature selection and PCA improve them.

## Key findings

### Experiment 1: baselines on raw features

Experiment 1 reproduces the baselines reported by SAA v1 (see Acknowledgements) to the printed digits. RMSE in cycles:

| Model | Val. RMSE | 5-fold CV RMSE | Test RMSE | NASA score | Test RMSE, RUL < 50 | Test RMSE, RUL capped at 125 |
|---|---|---|---|---|---|---|
| Linear Regression | 20.21 | 21.19 ± 1.43 | 21.88 | 1307.6 | 23.91 | 20.79 |
| Random Forest | 17.01 | 18.49 ± 1.54 | 18.08 | 912.6 | 16.47 | 17.10 |
| Gradient Boosting | 17.00 | 18.53 ± 1.52 | 18.37 | 1047.7 | 16.49 | 17.39 |

- Validation is the one 80/20 engine split of the baseline. CV is grouped 5-fold over all 100 training engines
  (mean ± standard deviation over folds), and is the fairer estimate: the single split gives a lower error than the CV
  mean of every model.
- Random Forest and Gradient Boosting are not separated by this evidence: their CV difference (0.04) is far smaller
  than the spread between folds (1.5). Changing the random seed (five tried) changes
  the CV mean of either by a standard deviation below 0.01.
- All three models overestimate RUL on engines close to failure (mean error +19.0, +8.1 and +7.1 cycles for LR, RF and GB
  on the 30 engines with true RUL < 50). This is the expensive direction of the NASA score.
- Impurity importance puts s11 first (65% of the total). Permutation importance on the validation engines puts s9
  first, which rises towards failure in 71 of the 100 engines and falls in the other 29.

### Experiment 2: rolling-window features, feature selection and PCA

For each of the 15 kept sensors, the mean, standard deviation and slope of the last N cycles (the current one
included, only earlier readings of the same engine) are added to the raw features: 63 features in all. N, statistics, `cycle`,
feature selection and PCA are compared by grouped 5-fold cross-validation over the training engines. Nine configurations
were declared in `src/exp2_declared.py` and pushed before any of them was opened on the test set. Each was fit on the
80 engines that Experiment 1 fits on and opened once, at seed 42. Test metrics use the last cycle of each test engine:

| Model | Configuration | CV RMSE | Test RMSE | NASA score | Test RMSE, RUL < 50 | Test RMSE, RUL capped at 125 |
|---|---|---|---|---|---|---|
| Linear Regression | raw | 21.19 | 21.88 | 1307.6 | 23.91 | 20.79 |
| Linear Regression | headline (also the better reduction) (N=100, all, PCA 99%) | 17.00 | 17.18 | 444.7 | 14.71 | 15.75 |
| Linear Regression | all three statistics (N=100, all) | 17.16 | 17.20 | 441.0 | 15.48 | 15.77 |
| Linear Regression | with cycle (N=100, mean+std, cycle) | 16.77 | 18.26 | 507.2 | 16.45 | 16.90 |
| Random Forest | raw | 18.49 | 18.08 | 912.6 | 16.47 | 17.10 |
| Random Forest | headline (also the better reduction) (N=60, all, top 30 (RF imp.)) | 11.29 | 13.18 | 308.1 | 4.56 | 12.23 |
| Random Forest | all three statistics (N=60, all) | 11.40 | 13.23 | 311.9 | 4.76 | 12.30 |
| Random Forest | with cycle (N=60, all, cycle) | 10.13 | 13.77 | 320.3 | 4.56 | 12.64 |
| Gradient Boosting | raw | 18.53 | 18.37 | 1047.7 | 16.49 | 17.39 |
| Gradient Boosting | headline (also the better reduction) (N=60, all, top 30 (RF imp.)) | 11.00 | 13.24 | 277.2 | 4.74 | 12.45 |
| Gradient Boosting | all three statistics (N=60, all) | 11.13 | 13.55 | 288.0 | 4.40 | 12.77 |
| Gradient Boosting | with cycle (N=60, all, cycle) | 9.59 | 12.24 | 234.7 | 4.42 | 11.36 |

- Rolling features lower the error of every model, in CV and on the test engines: test RMSE falls from 18.08 to 13.18 (RF),
  18.37 to 13.24 (GB) and 21.88 to 17.18 (LR), and the NASA score from 912.6 to 308.1, 1047.7 to 277.2 and 1307.6 to 444.7.
  For engines with RUL < 50 the RMSE falls from 16.47 to 4.56 (RF).
- The slope does almost all of it for the tree models: slope alone reaches a CV RMSE of 11.68 (RF) and 11.13 (GB), against
  11.40 and 11.13 for all three statistics. Linear Regression gains nothing from the slope alone (-0.09 ± 0.05), and
  needs the mean and the standard deviation.
- The chosen window is N = 60 for RF and GB (chosen by the rule: smallest N within one standard error of the best). For LR
  the error still falls at N = 100, the end of the grid, so its best N is not settled; the grid was not extended, because
  a full window at N = 120 exists for only 42% of the training rows.
- Feature selection by Random Forest importance (top 30 of 63) changes the CV RMSE by -0.11 ± 0.01 (RF) and -0.12 ± 0.10 (GB)
  against all 63. The sign is the same in three other fold assignments, but it is a tenth of a cycle, and the headline
  is the lowest of 17 candidates, so its CV figure is slightly optimistic. Selection by F-test (4.5 to 7.5 cycles) and PCA
  (1.8 to 2.2 cycles) make RF and GB clearly worse. For LR, PCA at 99% of variance changes it by -0.15 ± 0.08.
- Adding `cycle` (engine age) lowers the CV RMSE of RF by 1.27 ± 0.33 and of GB by 1.54 ± 0.16, also on
  rows with a full window (-0.89 ± 0.33 and -1.27 ± 0.18). For LR it raises the error on full-window rows
  (+0.61 ± 0.08). On the test set it helped GB (13.55 to 12.24) and hurt LR (17.20 to 18.26) and RF (13.23 to 13.77), so
  only the GB gain is seen in both. The LR pair also differs in the slope, so it is not a clean ablation.
- The selection metric was fixed in advance: CV RMSE on every row of the held-out engines. The other metrics (low RUL, full
  windows, one random cycle per engine) prefer another configuration in 18 of 48 comparisons, mostly by small margins. The
  one that matters is LR with `cycle`: full-window and test-like RMSE preferred it without, and so did the test set.
- A pilot had shown that adding only the 30-cycle mean makes RF worse while its fit error falls. That repeats here at
  N = 30: the held-out error rises by 1.10 ± 0.44 while the fit error falls. Whether this is because smoothed levels
  identify individual engines is not settled: the notebook has evidence for and against.
- Only raw and the declared configurations were repeated, with five seeds and three shuffled fold assignments. Every gain
  over raw keeps its sign, and the seeds move the CV RMSE by at most 0.03 (standard deviation). The window sweep, the
  ablations and the selection results rest on one fold assignment. Compared with the headline, the configuration with
  `cycle` is better in all four assignments for RF and GB, and changes sign for LR.
- Windows are partly filled at test time: 88 of the 100 test engines have 60 cycles, and 70 have 100.
- No confidence intervals on the test set yet (Experiment 3), so differences of a few tenths of a cycle between test
  results, such as 13.18 against 13.24, are not findings.

## Metrics

RMSE in cycles, and the NASA/PHM08 asymmetric score (`src/metrics.py`). With d = predicted RUL - true RUL, each engine
adds exp(d/10) - 1 when d > 0 (RUL overestimated, a late warning) and exp(-d/13) - 1 when d < 0 (RUL underestimated, an
early warning). Overestimating is penalized more, because it risks a failure before maintenance. Lower is better.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name engr418-rul --display-name "ENGR418 RUL (.venv)"
python scripts/check_setup.py
```

In notebooks, select the `ENGR418 RUL (.venv)` kernel.

Exact versions of every package: `requirements.lock.txt`. Dataset source, checksums and column names: [data/README.md](data/README.md).

## Reproducing each result

Everything below is regenerated by one command. It is split into stages:

```bash
python src/main_rul.py exp1        # baselines on raw features, about 5 minutes
python src/main_rul.py exp2-cv     # Experiment 2: cross-validation on the training engines, about 2.5 hours
python src/main_rul.py exp2-test   # Experiment 2: opens the test set for the nine declared configurations, about 10 minutes
python src/main_rul.py             # all of them, in this order
```

`exp2-cv` can be stopped and started again: a configuration that is already in `results/results_log.csv` is skipped
(`--force` repeats it, `--recheck` repeats one Random Forest and one Gradient Boosting configuration and compares the
numbers). Test openings are logged as they happen; running the stage again must give the logged numbers or it stops.

Every run appends a row to `results/results_log.csv`. Running it again on the pinned package versions gives identical numbers.

| Output | Content | Produced by |
|---|---|---|
| `results/results_log.csv` | one row per run: model, parameters, seed, CV, validation and test metrics | `experiment1.py`, `results_io.py` |
| `results/exp1_comparison.csv`, `report/tables/exp1_comparison.tex` | baselines beside the reported values | `results_io.py` |
| `results/exp1_error_by_zone.csv`, `report/tables/exp1_error_by_zone.tex` | test error, bias and late engines by true RUL | `evaluate.py` |
| `results/exp1_cv_folds.csv` | RMSE of each held-out fold, for each model and seed | `evaluate.py` |
| `results/exp1_test_predictions.csv` | predicted and true RUL of every test engine | `experiment1.py` |
| `results/exp1_feature_importance.csv` | Random Forest importance, impurity and permutation | `evaluate.py` |
| `results/exp2_cv_folds.csv` | RMSE of each held-out fold of every cross-validated configuration | `cv.py` |
| `results/exp2_sweep.csv`, `exp2_ablation.csv`, `exp2_cycle.csv`, `exp2_reduction.csv`, `exp2_mechanism.csv`, `exp2_finalists.csv`, `exp2_ranking.csv` (and `report/tables/exp2_*.tex`, except the ranking) | window sweep, statistics ablation, cycle ablation, selection and PCA, the mean-only tests, finalist seeds and repeated folds, agreement between metrics | `exp2_report.py` |
| `results/exp2_engine_identification.csv` | how well one block of features identifies the engine | `exp2_report.py` |
| `results/exp2_importance.csv`, `exp2_importance_blocks.csv` | impurity and permutation importance, per feature and per block | `exp2_report.py` |
| `results/exp2_test.csv`, `report/tables/exp2_test.tex` | raw and declared configurations, CV, validation and test | `exp2_report.py`, `exp2_vault.py` |
| `results/exp2_test_predictions.csv`, `results/exp2_error_by_zone.csv` | predicted and true RUL per engine for each opening, and the error by zone | `exp2_vault.py` |
| `results/figures/*.png`, `report/figures/*.pdf` | sensor trajectories, feature importance, window sweep, ablation, engineered importance | `plots.py` |

`notebooks/ENGR418_RUL.ipynb` walks through both experiments, runs the training-side steps of Experiment 1 and the cheap checks of Experiment 2, and reads the rest from the saved results. To execute it again (about 1.5 minutes):

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=engr418-rul notebooks/ENGR418_RUL.ipynb
```

`python -m pytest` checks the pipeline, and checks the saved results against the reported numbers.

## Repository layout

| Path | Content |
|---|---|
| `src/main_rul.py` | entry point: the stages `exp1`, `exp2-cv`, `exp2-test` |
| `src/experiment1.py` | Experiment 1: fits, logging and result files |
| `src/experiment2.py` | Experiment 2: the cross-validation, step by step, and the repeat for determinism |
| `src/config.py`, `src/exp2_grid.py` | a configuration and its pipeline; which configurations are compared and the rules that choose |
| `src/cv.py` | cross-validation runs: fold metrics, the resumable runner, fold results by run |
| `src/exp2_declared.py`, `src/exp2_vault.py` | the declared configurations with their rule, and the openings of the test set |
| `src/exp2_report.py` | Experiment 2: tables, figures and the small fits that they need |
| `src/data.py`, `src/features.py` | loading, RUL labels, one row per test engine, raw and rolling features |
| `src/models.py`, `src/evaluate.py`, `src/metrics.py` | models, engine-level splits and CV, test scoring, RMSE and NASA score |
| `src/results_io.py`, `src/plots.py` | results log, generated tables, figures |
| `notebooks/` | one notebook for both experiments, executed |
| `tests/` | unit tests and acceptance tests: `python -m pytest` |
| `results/` | results log, per-engine predictions, tables, figures |
| `data/` | FD001 files and data documentation |
| `reference/` | third-party baseline, MIT licensed, not this project's code |
| `report/` | IEEE double-column report |

## Acknowledgements

Data: A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data
Repository, NASA Ames Research Center, Moffett Field, CA. Thanks to the repository and the data donors.
Baseline (SAA v1) and closest prior work on rolling-window features (SAA v2): Manil Doudou,
[xdmanflow/Aerolisa](https://github.com/xdmanflow/Aerolisa) (MIT).
