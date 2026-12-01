"""The long table of saved predictions: every source gives the numbers it reported."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import data
import exp3_predictions as preds
import results_io as io

# RMSE, NASA score, RMSE for RUL < 50
REPORTED = {
    "LR_raw": ("21.88", "1307.6", "23.91"), "RF_raw": ("18.08", "912.6", "16.47"), "GB_raw": ("18.37", "1047.7", "16.49"),
    "LR_headline": ("17.18", "444.7", "14.71"), "RF_headline": ("13.18", "308.1", "4.56"),
    "GB_headline": ("13.24", "277.2", "4.74"), "LR_all": ("17.20", "441.0", "15.48"), "RF_all": ("13.23", "311.9", "4.76"),
    "GB_all": ("13.55", "288.0", "4.40"), "LR_cycle": ("18.26", "507.2", "16.45"), "RF_cycle": ("13.77", "320.3", "4.56"),
    "GB_cycle": ("12.24", "234.7", "4.42"), "LSTM": ("15.41", "423.3", "6.14"), "v2_LR": ("21.04", "846.6", "20.10"),
    "v2_RF": ("14.06", "299.0", "5.76"), "v2_HGB": ("14.01", "292.2", "5.69"), "v2_MLP": ("14.69", "356.2", "3.89"),
    "v2_LSTM": ("15.41", "423.3", "6.14"),
}
FOLDER = data.ROOT / "reference" / "xdmanflow_saa_v1"


@pytest.fixture(scope="module")
def table():
    return preds.load()


@pytest.fixture(scope="module")
def scores(table):
    return preds.metrics(table)


def test_18_entries_of_100_engines(table):
    assert list(table.columns) == ["source", "model", "key", "unit", "RUL", "pred"]
    assert table["key"].nunique() == 18 and len(table) == 1800 and table["pred"].notna().all()
    assert table.groupby("source", sort=False)["key"].nunique().to_dict() == {
        "Experiment 1": 3, "Experiment 2": 9, "SAA v1": 1, "SAA v2": 5}
    assert (table.groupby("key")["unit"].nunique() == 100).all()


@pytest.mark.parametrize("key", REPORTED)
def test_every_source_gives_its_reported_numbers(key, scores):
    s = scores.loc[key]
    assert (f"{s['test_rmse']:.2f}", f"{s['nasa_score']:.1f}", f"{s['low_rul_rmse']:.2f}") == REPORTED[key]


def test_the_reported_list_covers_every_entry(table):
    assert set(REPORTED) == set(table["key"])


@pytest.mark.parametrize("key", [k for k in preds.V2_COLUMNS])
def test_v2_predictions_give_every_printed_column_of_its_own_table(key, table):
    model, features = preds.V2_COLUMNS[key][1].split("|")
    printed = pd.read_csv(FOLDER / "v2_model_comparison.csv").set_index(["model", "features"]).loc[(model, features)]
    part = table[table["key"] == key]
    error = part["pred"] - part["RUL"]
    high = part["RUL"] >= 50
    assert round(error.abs().mean(), 2) == printed["test_mae"]
    assert round((error > 0).mean(), 2) == printed["test_late_share"]
    assert round(float(np.sqrt((error[high] ** 2).mean())), 2) == printed["test_rmse_noncritical"]
    s = preds.metrics(table).loc[key]
    assert [round(s[m], d) for m, d in (("test_rmse", 2), ("nasa_score", 1), ("low_rul_rmse", 2))] == [
        printed["test_rmse"], printed["test_nasa_score"], printed["test_rmse_critical"]]


def test_the_lstm_equals_its_reported_results(scores):
    reported = json.loads((FOLDER / "results" / "lstm_results.json").read_text())
    assert round(scores.loc["LSTM", "test_rmse"], 2) == reported["test_rmse"]
    assert round(scores.loc["LSTM", "nasa_score"], 1) == reported["test_nasa_score"]


def test_v2_copied_the_lstm_of_v1_unchanged(table):
    wide = preds.wide(table)
    assert (wide["v2_LSTM"] == wide["LSTM"]).all()


def test_our_own_entries_equal_the_log_to_the_last_digits(scores):
    log = io.read_log()
    rows = log[log["test_opened"] == True]  # noqa: E712
    for key in [k for k in REPORTED if not k.startswith(("v2", "LSTM"))]:
        match = np.isclose(rows["test_rmse"], scores.loc[key, "test_rmse"], rtol=1e-12, atol=0)
        assert match.any()
        assert np.isclose(rows.loc[match, "nasa_score"], scores.loc[key, "nasa_score"], rtol=1e-12, atol=0).all()


@pytest.fixture
def copied_files(tmp_path):
    for file in {e.file for e in preds.entries()}:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(data.ROOT / file, tmp_path / file)
    return tmp_path


def test_the_order_of_the_engines_in_a_file_does_not_matter(copied_files, table):
    for file in {e.file for e in preds.entries()}:
        shuffled = io.read_csv(copied_files / file).sample(frac=1, random_state=3)
        io.write_csv(copied_files / file, shuffled)
    pd.testing.assert_frame_equal(preds.load(copied_files), table)


@pytest.mark.parametrize("file, column", [(preds.EXP1, "RUL"), (preds.EXP2, "RUL"), (preds.SAA_V1, "RUL"),
                                          (preds.SAA_V2, "rul_true")])
def test_one_wrong_truth_value_in_any_file_is_noticed(copied_files, file, column):
    saved = io.read_csv(copied_files / file)
    saved.loc[7, column] += 1
    io.write_csv(copied_files / file, saved)
    with pytest.raises(ValueError, match="not the one in RUL_FD001"):
        preds.load(copied_files)


def test_a_missing_engine_is_noticed(copied_files):
    saved = io.read_csv(copied_files / preds.SAA_V2)
    io.write_csv(copied_files / preds.SAA_V2, saved.iloc[:-1])
    with pytest.raises(ValueError, match="different engines"):
        preds.load(copied_files)


def test_references_are_logged_once_and_open_nothing(table, tmp_path):
    path = tmp_path / "log.csv"
    io.append_log([{"source": "test", "experiment": "other", "model": "m", "test_opened": True}], path)
    assert preds.log_references(table, path) == 5
    first = path.read_bytes()
    assert preds.log_references(table, path) == 0 and path.read_bytes() == first
    rows = io.read_log(path).query("experiment == 'exp3_reference'")
    assert (rows["test_opened"] == False).all() and len(rows) == 5  # noqa: E712
    assert all((data.ROOT / json.loads(p)["file"]).exists() for p in rows["params"])
    assert rows["model"].tolist() == ["LSTM (SAA v1)", "Linear Regression, temporal (SAA v2)",
                                      "Random Forest, temporal (SAA v2)", "Hist. Gradient Boosting, temporal (SAA v2)",
                                      "Windowed MLP (SAA v2)"]


def test_other_numbers_for_a_logged_reference_stop_the_run(table, tmp_path):
    path = tmp_path / "log.csv"
    io.append_log([{"source": "test", "experiment": "other", "model": "m", "test_opened": False}], path)
    preds.log_references(table, path)
    changed = table.assign(pred=table["pred"] + (table["key"] == "v2_MLP"))
    with pytest.raises(RuntimeError, match="other numbers"):
        preds.log_references(changed, path)
