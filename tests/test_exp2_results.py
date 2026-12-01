"""Acceptance of Experiment 2. Reads the saved results, so running the tests never opens the test set."""
import numpy as np
import pandas as pd
import pytest

import cv
import evaluate
import exp2_grid as grid
import exp2_report as report
import results_io as io
from config import SEED, Job
from exp2_declared import DECLARED
from models import MODEL_NAMES

# The reference numbers at N = 30, all three statistics, no cycle (raw CV RMSE of Experiment 1's grouped folds).
CROSS_CHECK = {"LR": 19.58, "RF": 14.27, "GB": 13.48}


@pytest.fixture(scope="module")
def log():
    return io.read_log()


@pytest.fixture(scope="module")
def results():
    return cv.Results()


@pytest.fixture(scope="module")
def opened(log):
    return log[(log["experiment"] == "exp2_test") & (log["test_opened"] == True)]  # noqa: E712


@pytest.mark.parametrize("key", CROSS_CHECK)
def test_the_pilot_configuration_repeats_the_pilot_numbers(key, results):
    assert results.mean(Job(grid.engineered(key, 30))) == pytest.approx(CROSS_CHECK[key], abs=0.02)


@pytest.mark.parametrize("key", MODEL_NAMES)
def test_raw_cross_validation_equals_experiment_1(key, log, results):
    row = log[(log["experiment"] == "exp1_baseline") & (log["model"] == MODEL_NAMES[key]) & (log["seed"] == 42)].iloc[-1]
    assert results.mean(Job(grid.raw(key))) == pytest.approx(row["cv_rmse"], rel=1e-12)


def test_every_run_has_five_folds_and_every_repeat_is_identical(log):
    folds = io.read_csv(io.RESULTS / "exp2_cv_folds.csv")
    repeated = folds.groupby([*io.IDENTITY, "fold"], dropna=False)
    assert (repeated["rmse"].nunique() == 1).all()          # a run that was repeated gave the same folds, to the last digit
    sizes = folds.groupby(io.IDENTITY, dropna=False)["fold"].nunique()
    assert (sizes == 5).all()
    cv_rows = log[log["experiment"] == cv.EXPERIMENT]
    assert (cv_rows.groupby(io.IDENTITY, dropna=False)[["cv_rmse", "cv_fit_rmse"]].nunique() <= 1).all().all()


def test_the_log_holds_exactly_the_declared_openings_and_each_configuration_was_opened_once(opened):
    declared = {c: m for m, roles in DECLARED.items() for c in roles.values()}
    assert len(opened) == len(declared) == 9
    for config in declared:
        assert (io.same_run(opened, Job(config).log_fields(), "exp2_test")).sum() == 1
    assert (opened["seed"] == SEED).all()


def test_no_test_set_row_contradicts_an_earlier_one(log):
    assert not log["experiment"].str.endswith("_mismatch").any()
    assert (log[log["test_opened"] == True].groupby(io.IDENTITY, dropna=False)["test_rmse"].nunique() == 1).all()  # noqa: E712


def test_saved_predictions_give_the_logged_test_metrics(opened):
    saved = pd.read_csv(io.RESULTS / "exp2_test_predictions.csv")
    truth = pd.read_csv(io.RESULTS / "exp1_test_predictions.csv").set_index("unit")["RUL"]
    rows = [r for m, roles in DECLARED.items() for c, name in report.roles_of(roles).items()
            for r in [(m, c, name)]]
    for m, config, roles in rows:
        logged = opened[io.same_run(opened, Job(config).log_fields(), "exp2_test")].iloc[-1]
        part = saved[(saved["model"] == MODEL_NAMES[m]) & (saved["configuration"] == config.label)]
        assert len(part) == 100 and part["roles"].iloc[0] == roles
        s = evaluate.score_test(evaluate.join_truth(part.set_index("unit")["pred"], truth))
        for metric in ("test_rmse", "nasa_score", "low_rul_rmse", "test_rmse_capped"):
            assert s[metric] == pytest.approx(logged[metric], rel=1e-12)


def test_the_result_tables_carry_the_logged_numbers(opened):
    table = report.test_table()
    for _, r in table[table["role"] != "raw"].iterrows():
        model_key = {v: k for k, v in MODEL_NAMES.items()}[r["model"]]
        config = [c for c in DECLARED[model_key].values() if report.describe_config(c) == r["configuration"]][0]
        logged = opened[io.same_run(opened, Job(config).log_fields(), "exp2_test")].iloc[-1]
        assert r["test_rmse"] == logged["test_rmse"] and r["nasa_score"] == logged["nasa_score"]
    saved = io.read_csv(io.RESULTS / "exp2_test.csv")
    assert np.allclose(saved["test_rmse"], table["test_rmse"])


@pytest.mark.parametrize("key", MODEL_NAMES)
def test_the_sweep_table_shows_the_logged_cross_validation(key):
    runs = report.Runs()
    table = report.sweep_table(runs)
    part = table[table["model"] == MODEL_NAMES[key]]
    for _, r in part.iterrows():
        config = grid.raw(key) if r["window_N"] == "" else grid.engineered(key, int(r["window_N"]))
        assert r["cv_rmse"] == pytest.approx(runs.results.mean(Job(config)))
