import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

import evaluate
from data import last_cycle_rows
from features import RAW_FEATURES


# --- no engine on both sides of a split ---

def test_baseline_split_is_80_20_with_no_shared_engine(train):
    fit_units, val_units = evaluate.split_engines(train["unit"])
    assert len(fit_units) == 80 and len(val_units) == 20
    assert not set(fit_units) & set(val_units)
    assert set(fit_units) | set(val_units) == set(range(1, 101))


def test_baseline_split_is_the_reported_draw(train):
    _, val_units = evaluate.split_engines(train["unit"])
    expected = np.random.RandomState(42).choice(np.arange(1, 101), 20, replace=False)
    assert sorted(val_units) == sorted(expected)


def test_baseline_split_ignores_row_order(train):
    shuffled = train.sample(frac=1, random_state=0)
    for a, b in zip(evaluate.split_engines(train["unit"]), evaluate.split_engines(shuffled["unit"])):
        assert a.tolist() == b.tolist()


def test_cv_folds_share_no_engine_and_hold_out_each_engine_once(train):
    held_out = []
    for fit_idx, val_idx in evaluate.grouped_cv_folds(train):
        fit_units = set(train["unit"].iloc[fit_idx])
        val_units = set(train["unit"].iloc[val_idx])
        assert not fit_units & val_units
        assert len(fit_idx) + len(val_idx) == len(train)
        held_out += sorted(val_units)
    assert sorted(held_out) == list(range(1, 101))


# --- what each fit is allowed to see ---

class Recorder(RegressorMixin, BaseEstimator):
    """Stands in for a model and remembers the range of the data it was fit on."""
    seen = []

    def fit(self, X, y):
        Recorder.seen.append((np.min(X), np.max(X), len(X)))
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_cv_refits_the_scaler_inside_each_fold(train):
    Recorder.seen = []
    poisoned = train.copy()
    poisoned["s11"] = poisoned["s11"].where(poisoned["unit"] != 1, poisoned["s11"] + 1e6)
    evaluate.grouped_cv_rmse(Recorder, poisoned, ["s11"], n_jobs=1)
    poisoned_fold_seen = []
    for (fit_idx, _), (low, high, n) in zip(evaluate.grouped_cv_folds(poisoned), Recorder.seen):
        assert n == len(fit_idx)
        # A scaler fit inside the fold always maps its fitting rows onto exactly [0, 1].
        assert low == pytest.approx(0) and high == pytest.approx(1)
        if 1 not in set(poisoned["unit"].iloc[fit_idx]):
            poisoned_fold_seen.append(n)
    assert len(poisoned_fold_seen) == 1  # engine 1 is held out exactly once


def test_baseline_scaler_is_fit_on_all_100_engines_and_the_model_on_80(train):
    Recorder.seen = []
    scaler, _, val_rows = evaluate.fit_baseline(Recorder(), train, RAW_FEATURES)
    assert scaler.data_max_.tolist() == train[RAW_FEATURES].max().tolist()
    assert scaler.data_min_.tolist() == train[RAW_FEATURES].min().tolist()
    assert Recorder.seen[0][2] == len(train) - len(val_rows)
    assert val_rows["unit"].nunique() == 20


def test_scaler_choice_cannot_change_linear_regression(train):
    """Fitting the scaler on all 100 engines leaks nothing here: least squares is unaffected by rescaling columns."""
    fit_units, val_units = evaluate.split_engines(train["unit"])
    fit_rows, val_rows = train[train["unit"].isin(fit_units)], train[train["unit"].isin(val_units)]
    predictions = []
    for scaler_rows in (train, fit_rows):
        scaler = MinMaxScaler().fit(scaler_rows[RAW_FEATURES])
        model = LinearRegression().fit(scaler.transform(fit_rows[RAW_FEATURES]), fit_rows["RUL_capped"])
        predictions.append(model.predict(scaler.transform(val_rows[RAW_FEATURES])))
    assert np.allclose(*predictions, atol=1e-6)


def test_predictions_are_never_negative():
    class Negative:
        def predict(self, X):
            return np.array([-5.0, 3.0])
    assert evaluate.predict(Negative(), None).tolist() == [0.0, 3.0]


# --- predictions joined to truth by engine id ---

def test_join_uses_engine_id_and_not_position():
    truth = pd.Series([10, 20, 30], index=[1, 2, 3])
    pred = pd.Series([31.0, 11.0, 21.0], index=[3, 1, 2])
    joined = evaluate.join_truth(pred, truth)
    assert (joined["pred"] - joined["RUL"]).tolist() == [1, 1, 1]


@pytest.mark.parametrize("bad_index", [[1, 2], [1, 2, 4], [1, 2, 2]])
def test_join_rejects_missing_wrong_or_repeated_engines(bad_index):
    truth = pd.Series([10, 20, 30], index=[1, 2, 3])
    with pytest.raises(ValueError):
        evaluate.join_truth(pd.Series(1.0, index=bad_index), truth)


def test_scores_do_not_depend_on_prediction_order(truth):
    pred = truth + pd.Series(np.random.RandomState(0).normal(0, 20, 100), index=truth.index)
    expected = evaluate.score_test(evaluate.join_truth(pred, truth))
    shuffled = evaluate.score_test(evaluate.join_truth(pred.sample(frac=1, random_state=1), truth))
    assert shuffled == expected


def test_scoring_requires_one_row_for_each_of_100_engines(truth):
    joined = evaluate.join_truth(truth.astype(float), truth)
    with pytest.raises(ValueError):
        evaluate.score_test(joined.iloc[:99])
    perfect = evaluate.score_test(joined)
    assert (perfect["test_rmse"], perfect["nasa_score"], perfect["low_rul_rmse"]) == (0, 0, 0)


def test_low_rul_and_capped_metrics_select_the_right_engines(truth):
    low_off = truth.astype(float).where(truth >= 50, truth + 10.0)
    scores = evaluate.score_test(evaluate.join_truth(low_off, truth))
    assert scores["low_rul_rmse"] == pytest.approx(10)
    assert scores["test_rmse"] == pytest.approx(10 * np.sqrt(30 / 100))
    capped = evaluate.score_test(evaluate.join_truth(truth.clip(upper=125).astype(float), truth))
    assert capped["test_rmse_capped"] == 0 and capped["test_rmse"] > 0


def test_zones_cover_every_engine_once(truth):
    zones = evaluate.error_by_zone(evaluate.join_truth(truth + 1.0, truth)).set_index("zone")
    assert zones["engines"].to_dict() == {"RUL < 50": 30, "50 <= RUL <= 125": 59, "RUL > 125": 11, "all": 100}
    assert (zones["late_engines"] == zones["engines"]).all() and np.allclose(zones["mean_error"], 1)


def test_one_prediction_row_per_test_engine(test_cycles, truth):
    last = last_cycle_rows(test_cycles)
    joined = evaluate.join_truth(pd.Series(0.0, index=last.index), truth)
    assert len(joined) == 100
