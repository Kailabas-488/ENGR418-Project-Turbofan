"""Evaluation metrics for RUL prediction.

`nasa_score` is adapted from the published baseline by Manil Doudou (MIT License),
see reference/xdmanflow_saa_v1/src/04_baselines.py and reference/xdmanflow_saa_v1/LICENSE.
"""
import numpy as np

EARLY_SCALE = 13.0  # d < 0: predicted RUL too low, engine serviced sooner than needed
LATE_SCALE = 10.0   # d > 0: predicted RUL too high, failure may come before service


def nasa_penalties(*, y_true, y_pred):
    """The penalty of each engine. `nasa_score` is their sum, and explains the direction."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return np.where(d < 0, np.exp(-d / EARLY_SCALE), np.exp(d / LATE_SCALE)) - 1.0


def nasa_score(*, y_true, y_pred):
    """NASA/PHM08 asymmetric score, summed over engines. Lower is better, 0 is perfect.

    d = y_pred - y_true. Overestimating RUL (d > 0, a late prediction) costs more than
    underestimating it (d < 0, an early prediction) by the same amount.

    Arguments are keyword-only: swapping them would silently reverse the penalty.
    The constants follow the stated intent of Saxena et al. (2008) and the baseline code.
    Eq. 11 in that paper prints them the other way round.
    """
    return float(np.sum(nasa_penalties(y_true=y_true, y_pred=y_pred)))


def rmse(*, y_true, y_pred):
    """Root mean squared error, in cycles."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))
