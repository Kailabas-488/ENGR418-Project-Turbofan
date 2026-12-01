"""The direction of the NASA score is the easiest thing to get wrong, so it is pinned here."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from metrics import nasa_score, rmse

RESULTS = Path(__file__).resolve().parents[1] / "reference" / "xdmanflow_saa_v1" / "results"


def test_perfect_prediction_scores_zero():
    assert nasa_score(y_true=[50, 100], y_pred=[50, 100]) == 0


def test_scale_constants():
    assert nasa_score(y_true=[50], y_pred=[60]) == pytest.approx(math.e - 1)  # 10 late
    assert nasa_score(y_true=[50], y_pred=[37]) == pytest.approx(math.e - 1)  # 13 early


@pytest.mark.parametrize("error", [1, 5, 10, 30, 60])
def test_overestimating_rul_costs_more_than_underestimating(error):
    late = nasa_score(y_true=[100], y_pred=[100 + error])
    early = nasa_score(y_true=[100], y_pred=[100 - error])
    assert late > early > 0


def test_positional_arguments_are_rejected():
    with pytest.raises(TypeError):
        nasa_score([50], [60])


@pytest.mark.parametrize("file, column, expected_rmse, expected_score", [
    ("lstm_test_predictions.csv", "pred_LSTM", 15.41, 423.3),
    ("baseline_test_predictions.csv", "pred_RF", 18.08, 912.6),
    ("baseline_test_predictions.csv", "pred_GB", 18.37, 1047.7),
])
def test_reproduces_reported_numbers_from_saved_predictions(file, column, expected_rmse, expected_score):
    saved = pd.read_csv(RESULTS / file)
    assert len(saved) == 100 and np.isfinite(saved[column]).all()
    assert round(rmse(y_true=saved["RUL"], y_pred=saved[column]), 2) == expected_rmse
    assert round(nasa_score(y_true=saved["RUL"], y_pred=saved[column]), 1) == expected_score
