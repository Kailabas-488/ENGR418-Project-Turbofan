"""Acceptance of Experiment 2. Reads the saved results, so running the tests never opens the test set."""
import numpy as np
import pandas as pd
import pytest

import cv
import evaluate
import exp2_grid as grid
import exp2_report as report
import exp2_vault as vault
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


def test_the_log_holds_exactly_the_declared_openings(log, opened):
    """Not how many rows: running `exp2-test` again logs every opening again, as the README tells readers to do."""
    vault.check_openings(log)
    declared = {c for roles in DECLARED.values() for c in roles.values()}
    assert {cv.job_key(r) for r in opened.to_dict("records")} == {cv.job_key(Job(c).log_fields()) for c in declared}
    assert (opened["seed"] == SEED).all() and (opened["experiment"] == "exp2_test").all()


def test_no_test_set_row_contradicts_an_earlier_one(log):
    assert not log["experiment"].str.endswith("_mismatch").any()
    rows = log[log["test_opened"] == True]  # noqa: E712
    for metric in io.TEST_METRICS:
        values = rows.groupby(["experiment", *io.IDENTITY], dropna=False)[metric]
        assert np.allclose(values.max(), values.min(), rtol=1e-9, atol=0)


# --- the check itself, on copies of the log ---

@pytest.fixture
def copy_of_the_log(tmp_path):
    path = tmp_path / "results_log.csv"
    path.write_bytes(io.LOG.read_bytes())
    return path


def repeat_the_openings(path):
    """What a second run of `exp2-test` leaves behind: the latest opening of every configuration, logged once more."""
    log = io.read_log(path)
    again = io.latest(log[log["test_opened"] == True], "exp2_test")  # noqa: E712
    io.append_log(again.drop(columns=["timestamp", "sklearn_version"]).to_dict("records"), path)
    return len(again)


def test_opening_every_configuration_again_is_accepted(copy_of_the_log):
    before = len(io.read_log(copy_of_the_log))
    added = repeat_the_openings(copy_of_the_log)
    assert added == len({c for roles in DECLARED.values() for c in roles.values()})
    assert len(io.read_log(copy_of_the_log)) == before + added
    vault.check_openings(io.read_log(copy_of_the_log))


@pytest.mark.parametrize("metric", io.METRICS)
def test_one_changed_metric_in_a_repeated_opening_is_refused(copy_of_the_log, metric):
    repeat_the_openings(copy_of_the_log)
    log = io.read_log(copy_of_the_log)
    log.loc[log.index[-1], metric] *= 1 + 1e-6
    with pytest.raises(RuntimeError, match=f"disagree on {metric}"):
        vault.check_openings(log)


@pytest.mark.parametrize("change", [{"feature_set": "raw + mean"}, {"window_N": 30}, {"params": "{}"}, {"seed": 43},
                                    {"cv_split": "GroupKFold(5, shuffled, 1)"}, {"experiment": "exp2_test_mismatch"},
                                    {"experiment": "exp3_reference"}, {"model": "Linear Regression"}])
def test_an_undeclared_opening_is_refused(copy_of_the_log, change):
    log = io.read_log(copy_of_the_log)
    last = log[(log["experiment"] == "exp2_test") & (log["test_opened"] == True)].iloc[-1]  # noqa: E712
    io.append_log([{**last.drop(["timestamp", "sklearn_version"]).to_dict(), **change}], copy_of_the_log)
    with pytest.raises(RuntimeError, match="without a declaration"):
        vault.check_openings(io.read_log(copy_of_the_log))


def test_a_declared_configuration_that_was_not_opened_is_refused(copy_of_the_log):
    log = io.read_log(copy_of_the_log)
    missing = io.same_run(log, Job(DECLARED["RF"]["headline"]).log_fields(), "exp2_test")
    with pytest.raises(RuntimeError, match="not opened"):
        vault.check_openings(log[~missing])


def test_the_rows_of_the_log_that_open_nothing_are_not_openings(copy_of_the_log):
    log = io.read_log(copy_of_the_log)
    row = {"source": "test", "experiment": "exp3_reference", "model": "another model", "test_opened": False}
    io.append_log([row], copy_of_the_log)
    assert len(io.read_log(copy_of_the_log)) == len(log) + 1
    vault.check_openings(io.read_log(copy_of_the_log))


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
