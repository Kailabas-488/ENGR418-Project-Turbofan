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
