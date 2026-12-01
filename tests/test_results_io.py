import csv
from io import StringIO as open_text

import pandas as pd
import pytest

import results_io as io


def row(model="Random Forest", seed=42, **extra):
    return {"source": "test", "experiment": "exp1_baseline", "model": model, "feature_set": "raw", "params": "{}",
            "seed": seed, "cv_rmse": 17.0, "test_opened": False, **extra}


def test_log_appends_and_never_rewrites(tmp_path):
    path = tmp_path / "log.csv"
    io.append_log([row()], path)
    first = path.read_text()
    io.append_log([row(seed=43)], path)
    assert path.read_text().startswith(first)
    log = io.read_log(path)
    assert log["seed"].tolist() == [42, 43] and list(log.columns) == io.LOG_COLUMNS


def test_log_rejects_unknown_columns(tmp_path):
    with pytest.raises(ValueError):
        io.append_log([row(test_rsme=1.0)], tmp_path / "log.csv")


def test_log_keeps_full_precision(tmp_path):
    path = tmp_path / "log.csv"
    io.append_log([row(test_rmse=1 / 3)], path)
    assert io.read_log(path)["test_rmse"].iloc[0] == 1 / 3


def test_latest_keeps_the_newest_row_per_model_and_seed(tmp_path):
    path = tmp_path / "log.csv"
    io.append_log([row(cv_rmse=1.0), row(seed=43, cv_rmse=2.0)], path)
    io.append_log([row(cv_rmse=3.0)], path)
    rows = io.latest(io.read_log(path), "exp1_baseline")
    assert dict(zip(rows["seed"], rows["cv_rmse"])) == {42: 3.0, 43: 2.0}


def test_comparison_refuses_a_model_without_exactly_one_test_opening(tmp_path):
    path = tmp_path / "log.csv"
    io.append_log([row(test_opened=True, test_rmse=18.0)], path)
    with pytest.raises(ValueError, match="Linear Regression"):
        io.baseline_comparison(io.read_log(path))


def test_tables_put_each_number_beside_its_own_model():
    table = pd.DataFrame([
        {"model": m, "val_rmse": v, "reported_val_rmse": v, "test_rmse": v, "reported_test_rmse": v,
         "nasa_score": v, "reported_nasa_score": v, "low_rul_rmse": v, "reported_low_rul_rmse": float("nan"),
         "test_rmse_capped": v, "cv_rmse": v, "cv_rmse_fold_sd": 1.0}
        for m, v in [("Linear Regression", 11.0), ("Random Forest", 22.0), ("Gradient Boosting", 33.0)]])
    body = io.baseline_comparison_tex(table).split(r"\midrule")[1]
    blocks = body.split(r"\\")
    for start, label, value in [(0, "LR", "11.00"), (2, "RF", "22.00"), (4, "GB", "33.00")]:
        assert label in blocks[start] and value in blocks[start]
        assert "This work" in blocks[start + 1] and value in blocks[start + 1]


# --- the log survives a new column ---

OLD_COLUMNS = ["timestamp", "source", "experiment", "model", "feature_set", "window_N", "params", "seed", "cv_rmse",
               "test_opened"]
OLD_LOG = (",".join(OLD_COLUMNS) + "\n"
           '2026-11-30T18:41:02,main_rul.py,exp1_baseline,Random Forest,"raw (3 settings, 15 sensors)",,'
           '"{""n_estimators"": 300}",42,18.490708785505472,True\n'
           "2026-11-30T18:42:08,main_rul.py,exp1_baseline,Linear Regression,raw,,{},42,0.1000000000000000055,False\n")


def test_append_refuses_a_log_with_other_columns_and_writes_nothing(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(OLD_LOG)
    with pytest.raises(ValueError, match="migrate_log"):
        io.append_log([row()], path)
    assert path.read_text() == OLD_LOG


def test_migration_changes_no_logged_character(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(OLD_LOG)
    added = io.migrate_log(path)
    assert added == [c for c in io.LOG_COLUMNS if c not in OLD_COLUMNS]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    with open_text(OLD_LOG) as f:
        before = list(csv.DictReader(f))
    assert len(rows) == len(before) == 2
    for new, old in zip(rows, before):
        assert {c: new[c] for c in OLD_COLUMNS} == old       # text, so 0.1000000000000000055 stays as written
        assert all(new[c] == "" for c in added)


def test_migrated_log_accepts_new_rows_and_stays_readable(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(OLD_LOG)
    io.migrate_log(path)
    io.append_log([row(cv_split="grouped 5-fold", n_features=63)], path)
    log = io.read_log(path)
    assert list(log.columns) == io.LOG_COLUMNS and len(log) == 3
    assert log["cv_rmse"].tolist() == [18.490708785505472, 0.1000000000000000055, 17.0]
    assert log["cv_split"].isna().tolist() == [True, True, False]


def test_migration_is_not_repeated(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(OLD_LOG)
    io.migrate_log(path)
    once = path.read_bytes()
    assert io.migrate_log(path) == [] and path.read_bytes() == once


@pytest.mark.parametrize("broken", [OLD_LOG.replace("cv_rmse", "some_other_metric", 1), OLD_LOG + "1,2,3\n"])
def test_migration_refuses_to_lose_a_column_or_to_guess(tmp_path, broken):
    path = tmp_path / "log.csv"
    path.write_text(broken)
    with pytest.raises(ValueError):
        io.migrate_log(path)
    assert path.read_text() == broken


def test_project_log_has_the_current_columns():
    assert io.log_header() == io.LOG_COLUMNS


# --- opening the test set again ---

OPENED = {"test_opened": True, "test_rmse": 18.084237537045777, "nasa_score": 912.5630240841733, "low_rul_rmse": 16.5,
          "test_rmse_capped": 17.1}


def test_reopening_with_the_same_numbers_is_logged(tmp_path):
    path = tmp_path / "log.csv"
    for _ in range(2):
        io.log_opening(row(**OPENED), path)
    assert len(io.read_log(path)) == 2


def test_reopening_with_other_numbers_stops_and_keeps_the_first_result(tmp_path):
    path = tmp_path / "log.csv"
    io.log_opening(row(**OPENED), path)
    with pytest.raises(RuntimeError, match="nasa_score"):
        io.log_opening(row(**{**OPENED, "nasa_score": 912.6}), path)
    log = io.read_log(path)
    assert log["experiment"].tolist() == ["exp1_baseline", "exp1_baseline_mismatch"]  # the opening itself is on record
    assert io.latest(log, "exp1_baseline")["nasa_score"].tolist() == [OPENED["nasa_score"]]


@pytest.mark.parametrize("change", [{"model": "Gradient Boosting"}, {"feature_set": "raw + cycle"}, {"window_N": 30},
                                    {"params": '{"k": 10}'}, {"seed": 43}, {"experiment": "exp2_test"}])
def test_another_configuration_is_not_a_reopening(tmp_path, change):
    path = tmp_path / "log.csv"
    io.log_opening(row(**OPENED), path)
    io.log_opening(row(**{**OPENED, "test_rmse": 12.0, **change}), path)
    assert len(io.read_log(path)) == 2


def test_rows_that_never_opened_the_test_set_do_not_count_as_openings(tmp_path):
    path = tmp_path / "log.csv"
    io.append_log([row(cv_rmse=1.0)], path)
    io.log_opening(row(**OPENED), path)
    assert io.read_log(path)["test_opened"].tolist() == [False, True]


@pytest.mark.parametrize("column", io.IDENTITY)
def test_latest_keeps_runs_that_differ_in_any_identity_field(tmp_path, column):
    path = tmp_path / "log.csv"
    base = row(window_N=30, cv_split="grouped 5-fold")
    other = {**base, column: {"seed": 43, "window_N": 40}.get(column, "another")}
    io.append_log([base, other], path)
    assert len(io.latest(io.read_log(path), "exp1_baseline")) == 2
