"""Experiment 2: the configurations that may open the test set. Written and committed before the first opening.

Selection rule, the same for every model, applied to the cross-validation results of the training engines at seed 42
(GroupKFold(5) by engine, mean RMSE over the five folds, no test data involved):

  N           the smallest N whose mean paired difference from the best N (all three statistics, no cycle) is within
              one standard error of that difference
  headline    lowest CV RMSE among the configurations without `cycle`: raw, every combination of mean, std and slope at N,
              and every feature selection (f_regression or Random Forest importance, top 10/20/30) and PCA (90/95/99%)
  all         all three statistics at N, no selection, no PCA
  with_cycle  lowest CV RMSE among the configurations with `cycle`: raw, all three statistics, and the best combination
  reduced     the better of feature selection and PCA: lowest CV RMSE among the six selections and three PCAs

A configuration can fill more than one role. It is then opened once. That leaves three distinct configurations per
model, nine in all. `exp2_grid.declared_by_rule` is the same rule in code, and the test run stops if the two disagree.
The list is literal on purpose: changing it changes this file, and this file is in the history before the openings.
"""
from config import Config

STATISTICS = ("mean", "std", "slope")

# N chosen by the rule: 100 for Linear Regression (the end of the grid), 60 for Random Forest and Gradient Boosting
ALL = {"LR": Config("LR", 100, STATISTICS), "RF": Config("RF", 60, STATISTICS), "GB": Config("GB", 60, STATISTICS)}

_PCA_99 = Config("LR", 100, STATISTICS, scaler="standard", pca=0.99)
_RF_TOP_30 = Config("RF", 60, STATISTICS, selector="rf_importance", k=30)
_GB_TOP_30 = Config("GB", 60, STATISTICS, selector="rf_importance", k=30)

DECLARED = {
    "LR": {"headline": _PCA_99, "all": ALL["LR"], "with_cycle": Config("LR", 100, ("mean", "std"), cycle=True),
           "reduced": _PCA_99},
    "RF": {"headline": _RF_TOP_30, "all": ALL["RF"], "with_cycle": Config("RF", 60, STATISTICS, cycle=True),
           "reduced": _RF_TOP_30},
    "GB": {"headline": _GB_TOP_30, "all": ALL["GB"], "with_cycle": Config("GB", 60, STATISTICS, cycle=True),
           "reduced": _GB_TOP_30},
}
