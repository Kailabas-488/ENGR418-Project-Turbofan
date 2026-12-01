# Turbofan Remaining Useful Life Prediction (NASA C-MAPSS FD001)

ENGR 418 Applied Machine Learning for Engineers, UBC Okanagan. Solo project by Ian Su.

> **Status:** workspace ready, experiments not run yet. Sections marked TODO are filled from `results/` as runs finish.

## Objective

Predict how many operating cycles a turbofan engine has left from its sensor history. Reproduce three classical
baselines (Linear Regression, Random Forest, Gradient Boosting), then test whether rolling-window degradation features,
feature selection and PCA improve them.

## Key findings

TODO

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

TODO: one command per table and figure.

## Repository layout

| Path | Content |
|---|---|
| `src/` | pipeline modules (metrics done, rest TODO) |
| `notebooks/` | end-to-end notebook (TODO) |
| `tests/` | unit tests: `python -m pytest` |
| `results/` | results log, tables, figures (TODO) |
| `data/` | FD001 files and data documentation |
| `reference/` | third-party baseline, MIT licensed, not this project's code |
| `report/` | IEEE double-column report |

## Acknowledgements

Data: A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data
Repository, NASA Ames Research Center, Moffett Field, CA. Thanks to the repository and the data donors.
Baseline (SAA v1) and closest prior work on rolling-window features (SAA v2): Manil Doudou,
[xdmanflow/Aerolisa](https://github.com/xdmanflow/Aerolisa) (MIT).
