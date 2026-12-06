# Turbofan Remaining Useful Life Prediction (NASA C-MAPSS FD001)

ENGR 418 Applied Machine Learning for Engineers UBCO. Name: Yi-An Su, Student ID:11348224

> **Status:** Experiments 1 (baselines on raw features), 2 (rolling-window features, feature selection, PCA) and 3
> (comparison with bootstrap intervals and error analysis) are finished. The report follows.

## Objective

Predict how many operating cycles a turbofan engine has left from its sensor history. Reproduce three classical
baselines (Linear Regression, Random Forest, Gradient Boosting), then test whether rolling-window degradation features,
feature selection and PCA improve them.

## Key findings

### Main results

*Headline* is the configuration that cross-validation chose for each model before its test result was known: LR with
N = 100 and PCA 99%, RF and GB with N = 60 and the top 30 features. Experiment 3 says how "separated", "suggestive" and
"not separated" are defined. Not separated does not mean equal.

- **Engineered features have a lower error than raw features: separated for all three models**, on test RMSE, NASA score and
  RMSE for RUL < 50. Test RMSE: 21.88 to 17.18 (LR), 18.08 to 13.18 (RF), 18.37 to 13.24 (GB). Against the benchmark, raw RF
  at 18.08, the RF and GB headlines are separated on all three metrics, the LR headline on none.
- **Against the LSTM (15.41, score 423.3): no headline is separated in its favor.** GB is suggestive on RMSE (13.24) and
  score (277.2). RF (13.18) is not separated, and for RMSE the five bootstrap seeds disagree. LR (17.18) is not separated on
  RMSE and score, and on RUL < 50 the LSTM has the lower error, separated (6.14 against 14.71).
- **Against SAA v2's temporal models: RF (13.18 against 14.06) and GB (13.24 against 14.01) are not separated** on any
  metric. LR (17.18 against 21.04) is separated on all three. The features of v2 include `cycle` (its importance table lists
  it), the headlines do not use it.
- **Where this is unsure:** the intervals cover only which 100 test engines were drawn (30 of them with RUL < 50).
  Refitting, seeds and the choice of a configuration are not in them, and the LSTM and v2 are one saved training run each.
  The 98.33% level counts the three comparisons of a family, not the four families or the three metrics. The test results
  were known, and a pilot of the intervals had been run, when the verdict rule was written. 13.18 and 13.24 are not ranked:
  the difference is -0.06, with a 95% interval from -1.26 to +0.92.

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

For each of the 15 kept sensors, the mean, standard deviation and slope of the last N cycles (the current one included, only
earlier readings of the same engine) are added to the raw features: 63 features in all. N, statistics, `cycle`, feature
selection and PCA are compared by grouped 5-fold cross-validation over the training engines. Nine configurations were
declared in `src/exp2_declared.py` and pushed before any of them was opened on the test set. Each was fit on the 80 engines
that Experiment 1 fits on and opened once, at seed 42. Test metrics use the last cycle of each test engine:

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
- Adding `cycle` (engine age) lowers the CV RMSE of RF by 1.27 ± 0.33 and of GB by 1.54 ± 0.16, also on rows with a full
  window (-0.89 ± 0.33 and -1.27 ± 0.18). For LR it raises the error on full-window rows (+0.61 ± 0.08). On the test set the
  RMSE with it is lower for GB (13.55 to 12.24) and higher for LR (17.20 to 18.26) and RF (13.23 to 13.77), so only the GB
  gain is seen in both (intervals in Experiment 3: the one for RF includes 0). The LR pair also differs in the slope, so it
  is not a clean ablation.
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
- Differences of a few tenths of a cycle between test results, such as 13.18 against 13.24, are not findings. Experiment 3
  has the confidence intervals.

### Experiment 3: comparison with confidence intervals

The raw baselines, the headlines, the LSTM of SAA v1 and the models of SAA v2 are compared engine by engine, from saved
predictions: `python src/main_rul.py exp3` fits nothing and opens nothing. The saved predictions of every source give the
numbers it reported, to the printed digits. Test metrics of the 100 test engines, with 95% BCa bootstrap intervals (paired
by engine, 100,000 resamples shared by all models, each fitted model held fixed; for RUL < 50 the 30 engines are resampled):

| Source | Model | Test RMSE | NASA score | Test RMSE, RUL < 50 | Test RMSE, RUL capped at 125 |
|---|---|---|---|---|---|
| Raw | LR | 21.88 [19.3, 24.9] | 1307.6 [780, 3045] | 23.91 [19.1, 31.4] | 20.79 |
| Raw | RF | 18.08 [15.3, 21.4] | 912.6 [521, 1663] | 16.47 [10.7, 24.3] | 17.10 |
| Raw | GB | 18.37 [15.4, 21.9] | 1047.7 [569, 2033] | 16.49 [10.5, 25.0] | 17.39 |
| Headline | LR | 17.18 [15.2, 19.4] | 444.7 [344, 589] | 14.71 [12.0, 17.8] | 15.75 |
| Headline | RF | 13.18 [11.3, 15.7] | 308.1 [203, 556] | 4.56 [3.8, 5.4] | 12.23 |
| Headline | GB | 13.24 [11.5, 15.5] | 277.2 [201, 428] | 4.74 [3.7, 6.1] | 12.45 |
| SAA v1 | LSTM | 15.41 [13.1, 18.3] | 423.3 [273, 741] | 6.14 [4.5, 8.4] | 14.19 |
| SAA v2 | LR, temporal | 21.04 [18.6, 23.8] | 846.6 [613, 1204] | 20.10 [16.6, 24.9] | 19.84 |
| SAA v2 | RF, temporal | 14.06 [11.9, 17.8] | 299.0 [200, 618] | 5.76 [4.4, 8.1] | 12.72 |
| SAA v2 | Hist. GB, temporal | 14.01 [11.9, 17.1] | 292.2 [207, 486] | 5.69 [4.2, 8.7] | 12.75 |
| SAA v2 | Windowed MLP | 14.69 [12.5, 17.3] | 356.2 [241, 582] | 3.89 [3.1, 4.9] | 13.34 |

The comparisons and the rule were committed in `src/exp3_comparisons.py` before this code computed an interval, but not
blind: the test results and a pilot of the intervals were known. Differences are headline minus reference, so negative
means that the headline has the lower error. *Separated*: the percentile and the BCa interval at 98.33% (Bonferroni for the
three comparisons of a family) exclude 0. *Suggestive*: not separated, but both 95% intervals exclude 0. *Not separated*:
everything else. Each verdict is computed with five bootstrap seeds and the weakest counts. The table shows the 98.33% BCa
interval:

| Reference | Headline | Test RMSE | NASA score | Test RMSE, RUL < 50 |
|---|---|---|---|---|
| A: raw, same model | LR | -4.70 [-8.07, -2.27] separated | -863 [-3122, -303] separated | -9.20 [-17.68, -2.98] separated |
| A: raw, same model | RF | -4.91 [-8.84, -2.00] separated | -604 [-1523, -177] separated | -11.91 [-21.69, -4.78] separated |
| A: raw, same model | GB | -5.13 [-9.26, -2.11] separated | -771 [-2080, -242] separated | -11.75 [-22.90, -4.37] separated |
| B: raw RF | LR | -0.91 [-4.85, +2.17] not separated | -468 [-1433, -23] suggestive | -1.75 [-11.30, +6.26] not separated |
| B: raw RF | RF | -4.91 [-8.84, -2.00] separated | -604 [-1523, -177] separated | -11.91 [-21.69, -4.78] separated |
| B: raw RF | GB | -4.84 [-8.74, -1.99] separated | -635 [-1594, -200] separated | -11.73 [-22.04, -4.52] separated |
| C: LSTM | LR | +1.76 [-1.49, +4.57] not separated | +21 [-322, +222] not separated | +8.57 [+5.12, +12.15] separated (LSTM lower) |
| C: LSTM | RF | -2.23 [-5.18, +0.31] not separated | -115 [-333, +15] not separated | -1.59 [-4.09, +0.66] not separated |
| C: LSTM | GB | -2.17 [-4.62, +0.32] suggestive | -146 [-459, -13] suggestive | -1.40 [-4.46, +1.30] not separated |
| D: v2, same type | LR | -3.86 [-6.78, -1.39] separated | -402 [-825, -151] separated | -5.38 [-10.91, -0.42] separated |
| D: v2, same type | RF | -0.88 [-5.31, +2.58] not separated | +9 [-303, +250] not separated | -1.21 [-3.57, +0.19] not separated |
| D: v2, same type | GB | -0.77 [-4.19, +2.00] not separated | -15 [-232, +108] not separated | -0.95 [-5.05, +1.05] not separated |

- A: separated for every model and metric. B: separated for RF and GB on every metric, for LR on none (row B, RF is the same
  comparison as row A, RF, and was tested once). D: separated for LR on every metric, for RF and GB on none.
- C: nothing is separated in favor of a headline. In the RF row for RMSE, four bootstrap seeds say suggestive and one says
  not separated: the upper end of the 95% percentile interval is at 0.
- Exploratory comparisons (intervals only, no verdict, `results/exp3_differences.csv`): RF and GB headlines differ by -0.06
  in RMSE, 95% interval -1.26 to +0.92. `cycle` against all three statistics: the interval of the RMSE difference excludes 0
  for LR (+1.06, error higher with `cycle`) and for GB (-1.31, lower), and includes 0 for RF (+0.54).
- Where the gain over raw comes from (RF): engines with RUL < 50 carry 49% of the reduction in squared error, 50 to 125 carry
  38%, above 125 13%. For RUL < 50 the bias falls from +8.1 to +1.9 cycles, and the RMSE from 16.47 to 4.56.
- The gain is concentrated: the RF headline has a smaller absolute error than raw RF on 54 of 100 engines (LR 60, GB 51). The
  11 engines whose raw RF error is above 30 cycles carry 77% of the reduction. Errors above 30 fall from 11 to 4.
- The five worst engines carry 63% of the NASA score of raw RF, 49% of the RF headline, 37% of the GB headline and 52% of the
  LSTM. Engines 15 and 67 are among the five worst of 10 of the 17 models.
- Three steps lie between CV and test. For the RF headline: every cycle (11.29), one random cycle per engine
  (12.52), the test engines (12.23), and the uncapped target (13.18). The first and the last step raise the RMSE in all 12
  configurations, the middle one in 4 of them.
- The cap of 125 builds in an error: a perfect predictor of the capped RUL has RMSE 3.74 on the uncapped RUL. The 11 engines
  above the cap carry 19% of the squared error of the RF headline and 16% of the GB headline.
- The largest late error of RF (+41.8) and GB (+37.5) is engine 67 (true RUL 77, 71 cycles of history). The largest early
  error of every headline is engine 12 (true RUL 124, 217 cycles).
- 12 test engines have fewer than 60 cycles, so a partly filled window. Their RMSE is 13.57 (RF headline) and 12.17 (GB
  headline), against 13.12 and 13.38 for the other 88. This cannot be read as an effect of the window: their mean RUL is 116
  against 70, and their smallest is 98.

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

Exact versions of every package: `requirements.lock.txt`. Dataset source, checksums and column names:
[data/README.md](data/README.md).

## Reproducing each result

Everything below is regenerated by one command. It is split into stages:

```bash
python src/main_rul.py exp1        # baselines on raw features, about 5 minutes
python src/main_rul.py exp2-cv     # Experiment 2: cross-validation on the training engines, about 2.5 hours
python src/main_rul.py exp2-test   # Experiment 2: opens the test set for the nine declared configurations, about 10 minutes
python src/main_rul.py exp3        # Experiment 3: comparison from the saved predictions, about 10 seconds
python src/main_rul.py             # all of them, in this order
```

`exp2-cv` can be stopped and started again: a configuration that is already in `results/results_log.csv` is skipped
(`--force` repeats it, `--recheck` repeats one Random Forest and one Gradient Boosting configuration and compares the
numbers). Test openings are logged as they happen; running the stage again logs them again, and must give the logged numbers
or it stops. `exp3` logs the recomputed LSTM and SAA v2 metrics once.

Every run appends a row to `results/results_log.csv`. Running it again on the pinned package versions gives identical
numbers.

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
| `results/exp3_intervals.csv`, `report/tables/exp3_main.tex` | every metric of every saved set of predictions, with intervals | `experiment3.py`, `exp3_report.py` |
| `results/exp3_differences.csv`, `exp3_verdicts_by_seed.csv`, `report/tables/exp3_verdicts.tex` | the declared comparisons with intervals and verdicts, and the verdict of each bootstrap seed | `experiment3.py`, `exp3_report.py` |
| `results/exp3_gain_by_zone.csv`, `exp3_gain_by_engine.csv`, `exp3_worst_engines.csv`, `exp3_cv_to_test.csv`, `exp3_cap.csv`, `exp3_largest_errors.csv`, `exp3_partial_windows.csv`, `report/tables/exp3_zones.tex`, `exp3_bridge.tex` | error analysis: where the gain is, which engines, CV against test, the cap, the largest errors, partial windows | `exp3_errors.py`, `exp3_report.py` |
| `results/figures/*.png`, `report/figures/*.pdf` | sensor trajectories, feature importance, window sweep, ablation, engineered importance, RMSE differences with intervals, actual against predicted RUL | `plots.py` |

`notebooks/ENGR418_RUL.ipynb` walks through the three experiments, runs the training-side steps of Experiment 1, the cheap checks of Experiment 2 and one bootstrap interval of Experiment 3, and reads the rest from the saved results. To execute it again (about 1.5 minutes):

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=engr418-rul
notebooks/ENGR418_RUL.ipynb
```

`python -m pytest` checks the pipeline, and checks the saved results against the reported numbers.

## Repository layout

| Path | Content |
|---|---|
| `src/main_rul.py` | entry point: the stages `exp1`, `exp2-cv`, `exp2-test`, `exp3` |
| `src/experiment1.py` | Experiment 1: fits, logging and result files |
| `src/experiment2.py` | Experiment 2: the cross-validation, step by step, and the repeat for determinism |
| `src/config.py`, `src/exp2_grid.py` | a configuration and its pipeline; which configurations are compared and the rules that choose |
| `src/cv.py` | cross-validation runs: fold metrics, the resumable runner, fold results by run |
| `src/exp2_declared.py`, `src/exp2_vault.py` | the declared configurations with their rule, and the openings of the test set |
| `src/exp2_report.py` | Experiment 2: tables, figures and the small fits that they need |
| `src/exp3_predictions.py`, `src/exp3_comparisons.py` | Experiment 3: one table of all saved predictions; the declared comparisons and the verdict rule |
| `src/exp3_bootstrap.py`, `src/experiment3.py` | paired bootstrap by engine; intervals, verdicts and the stage that writes them |
| `src/exp3_errors.py`, `src/exp3_report.py` | error analysis; LaTeX tables and figures of Experiment 3 |
| `src/data.py`, `src/features.py` | loading, RUL labels, one row per test engine, raw and rolling features |
| `src/models.py`, `src/evaluate.py`, `src/metrics.py` | models, engine-level splits and CV, test scoring, RMSE and NASA score |
| `src/results_io.py`, `src/plots.py` | results log, generated tables, figures |
| `notebooks/` | one notebook for the three experiments, executed |
| `scripts/` | setup check, report check (`check_report.py`, which also runs `check_numbers.py`: every number in the report text has to be a saved result or a declared constant), table width measurement |
| `tests/` | unit tests and acceptance tests: `python -m pytest` |
| `results/` | results log, per-engine predictions, tables, figures |
| `data/` | FD001 files and data documentation |
| `reference/` | third-party baseline and the per-engine predictions of SAA v1 and v2, MIT licensed, not this project's code |
| `report/` | IEEE double-column report |

## Acknowledgements

Data: A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data
Repository, NASA Ames Research Center, Moffett Field, CA. Thanks to the repository and the data donors.
Baseline (SAA v1) and closest prior work on rolling-window features (SAA v2): Manil Doudou,
[xdmanflow/Aerolisa](https://github.com/xdmanflow/Aerolisa) (MIT).
