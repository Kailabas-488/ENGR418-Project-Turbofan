"""Acceptance of Experiment 1. Checks the saved results, so running the tests never opens the test set."""
import numpy as np
import pandas as pd
import pytest

import evaluate
import results_io as io

# model: val RMSE, test RMSE, NASA score, test RMSE for RUL < 50, test RMSE against RUL capped at 125
TARGETS = {
    "LR": ("20.21", "21.88", "1307.6", "23.91", "20.79"),
    "RF": ("17.01", "18.08", "912.6", "16.47", "17.10"),
    "GB": ("17.00", "18.37", "1047.7", "16.49", "17.39"),
}
NAMES = {"LR": "Linear Regression", "RF": "Random Forest", "GB": "Gradient Boosting"}


@pytest.fixture(scope="module")
def saved():
    return pd.read_csv(io.RESULTS / "exp1_test_predictions.csv").set_index("unit")


@pytest.fixture(scope="module")
def logged():
    return io.latest(io.read_log(), "exp1_baseline")


@pytest.mark.parametrize("key", TARGETS)
def test_saved_predictions_give_the_target_metrics(key, saved, truth):
    joined = evaluate.join_truth(saved[f"pred_{key}"].rename("pred"), truth)
    s = evaluate.score_test(joined)
    got = (f"{s['test_rmse']:.2f}", f"{s['nasa_score']:.1f}", f"{s['low_rul_rmse']:.2f}", f"{s['test_rmse_capped']:.2f}")
    assert got == TARGETS[key][1:]


@pytest.mark.parametrize("key", TARGETS)
def test_logged_run_gives_the_target_metrics(key, logged):
    row = logged[(logged["model"] == NAMES[key]) & logged["test_opened"]]
    assert len(row) == 1 and row["seed"].iloc[0] == 42 and row["sklearn_version"].iloc[0] == "1.8.0"
    row = row.iloc[0]
    got = (f"{row.val_rmse:.2f}", f"{row.test_rmse:.2f}", f"{row.nasa_score:.1f}", f"{row.low_rul_rmse:.2f}",
           f"{row.test_rmse_capped:.2f}")
    assert got == TARGETS[key]


def test_every_run_at_the_same_settings_gave_identical_numbers():
    log = io.read_log()
    log = log[log["experiment"] == "exp1_baseline"]
    metrics = ["cv_rmse", "cv_rmse_fold_sd", "val_rmse", "test_rmse", "nasa_score", "low_rul_rmse", "test_rmse_capped"]
    assert (log.groupby(["model", "seed"])[metrics].nunique() <= 1).all().all()


def test_only_the_baseline_seed_opened_the_test_set():
    log = io.read_log()
    log = log[log["experiment"] == "exp1_baseline"]
    assert (log["test_opened"] == (log["seed"] == 42)).all()


@pytest.mark.parametrize("key", ["RF", "GB"])
def test_predictions_equal_the_reference_engine_by_engine(key, saved):
    reference = pd.read_csv(io.REFERENCE / "baseline_test_predictions.csv").set_index("unit")[f"pred_{key}"]
    joined = evaluate.join_truth(saved[f"pred_{key}"], reference)
    assert np.allclose(joined["pred"], joined["RUL"], atol=1e-6)


def test_forest_importance_equals_the_reference_feature_by_feature():
    ours = pd.read_csv(io.RESULTS / "exp1_feature_importance.csv").set_index("feature")["impurity"]
    reference = pd.read_csv(io.REFERENCE / "rf_feature_importance.csv", index_col=0).iloc[:, 0]
    reference.index = reference.index.str.replace("sensor_", "s")
    assert set(ours.index) == set(reference.index) and len(ours) == 18
    assert np.allclose(ours, reference.reindex(ours.index), atol=1e-9)


@pytest.mark.parametrize("key", TARGETS)
def test_report_table_prints_the_target_numbers_for_the_right_model(key):
    blocks = (io.REPORT_TABLES / "exp1_comparison.tex").read_text().split(r"\midrule")[1].split(r"\\")
    position = list(TARGETS).index(key) * 2
    assert f"{key} & Reported" in blocks[position]
    cells = [c.strip() for c in blocks[position + 1].split("&")]
    val, rmse, score, low, capped = TARGETS[key]
    assert (cells[2], cells[4], cells[5], cells[6], cells[7]) == (val, rmse, score, low, capped)


def test_cv_summary_in_the_log_matches_the_saved_folds(logged):
    folds = pd.read_csv(io.RESULTS / "exp1_cv_folds.csv").groupby(["model", "seed"])["rmse"]
    for _, row in logged.iterrows():
        fold_rmse = folds.get_group((row["model"], row["seed"]))
        assert len(fold_rmse) == 5
        assert row["cv_rmse"] == pytest.approx(fold_rmse.mean())
        assert row["cv_rmse_fold_sd"] == pytest.approx(fold_rmse.std(ddof=1))
