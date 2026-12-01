"""Experiment 1 end to end on made-up test engines and tiny models, in a temporary folder. The real test set stays shut."""
import pandas as pd
import pytest

import data
import experiment1
import results_io as io
from models import CLASSES, is_stochastic


@pytest.fixture
def sandbox(monkeypatch, tmp_path, train):
    """Training engines cut at random cycles play the test engines."""
    life = train.groupby("unit")["cycle"].transform("max")
    remaining = (10 + (train["unit"] * 7) % 140).clip(upper=life - 5)
    cut = train[train["cycle"] <= life - remaining]
    truth = train.loc[cut.groupby("unit")["cycle"].idxmax()].set_index("unit")["RUL"]
    monkeypatch.setattr(data, "load_test", lambda: cut.drop(columns=["RUL", "RUL_capped"]))
    monkeypatch.setattr(data, "load_test_truth", lambda: truth)
    small = {"LR": {}, "RF": {"n_estimators": 3, "max_depth": 4}, "GB": {"n_estimators": 3}}
    monkeypatch.setattr(experiment1, "make_model", lambda key, seed: CLASSES[key](
        **small[key], **({"random_state": seed} if is_stochastic(key) else {})))
    monkeypatch.setattr(experiment1, "CV_SEEDS", (42,))
    append, opening, read = io.append_log, io.log_opening, io.read_log
    log = tmp_path / "results_log.csv"
    monkeypatch.setattr(io, "append_log", lambda rows, path=log: append(rows, path))
    monkeypatch.setattr(io, "log_opening", lambda row, path=log: opening(row, path))
    monkeypatch.setattr(io, "read_log", lambda path=log: read(path))
    monkeypatch.setattr(io, "RESULTS", tmp_path)
    monkeypatch.setattr(io, "REPORT_TABLES", tmp_path / "tables")
    return tmp_path


def test_opening_again_must_give_the_logged_numbers(sandbox, monkeypatch):
    real_log = io.LOG.read_bytes()
    experiment1.run_experiment1("test", say=lambda *a: None)
    experiment1.run_experiment1("test", say=lambda *a: None)
    log = io.read_log()
    assert log["experiment"].tolist() == ["exp1_baseline"] * 6 and log["test_opened"].all()
    saved = (sandbox / "exp1_test_predictions.csv").read_bytes()

    shifted = data.load_test_truth() + 1
    monkeypatch.setattr(data, "load_test_truth", lambda: shifted)
    with pytest.raises(RuntimeError, match="with other numbers"):
        experiment1.run_experiment1("test", say=lambda *a: None)
    log = io.read_log()
    assert log["experiment"].tolist() == ["exp1_baseline"] * 6 + ["exp1_baseline_mismatch"]
    assert (sandbox / "exp1_test_predictions.csv").read_bytes() == saved      # results of the first run are untouched
    assert isinstance(experiment1.write_tables(), pd.DataFrame)
    assert io.LOG.read_bytes() == real_log
