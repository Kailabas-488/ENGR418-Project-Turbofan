"""The vault, on made-up test engines and in a temporary folder. The real test set stays shut."""
import numpy as np
import pandas as pd
import pytest

import cv
import data
import evaluate
import exp2_grid as grid
import exp2_vault as vault
import results_io as io
from config import Config, Job
from features import STATISTICS, add_rolling

QUIET = {"say": lambda *a, **k: None}


def made_up_results(model="LR", n=20):
    """Cross-validation results that make the rule choose known configurations."""
    best = {Config(model, n, ("slope",)): 12.0, grid.engineered(model, n): 14.0, grid.raw(model): 20.0,
            grid.selection_grid(model, n)[0]: 15.0, grid.cycle_grid(model, n, ("slope",))[0]: 13.0}
    configs = [grid.raw(model), *grid.sweep(model), *grid.ablation(model, n), *grid.selection_grid(model, n),
               *grid.pca_grid(model, n), *grid.cycle_grid(model, n, ("slope",))]
    rows = [{**Job(c).log_fields(), "key": cv.job_key(Job(c).log_fields()), "fold": i + 1, "rmse": best.get(c, 30.0)}
            for c in dict.fromkeys(configs) for i in range(5)]
    return cv.Results(pd.DataFrame(rows))


@pytest.fixture
def sandbox(monkeypatch, tmp_path, train):
    """Training engines cut at some cycle play the test engines. Only linear regression, so it runs in seconds."""
    life = train.groupby("unit")["cycle"].transform("max")
    remaining = (10 + (train["unit"] * 7) % 140).clip(upper=life - 40)
    cut = train[train["cycle"] <= life - remaining].reset_index(drop=True)
    truth = train.loc[train["cycle"] == life - remaining].set_index("unit")["RUL"]
    monkeypatch.setattr(data, "load_test", lambda: cut.drop(columns=["RUL", "RUL_capped"]))
    monkeypatch.setattr(data, "load_test_truth", lambda: truth)
    monkeypatch.setattr(grid, "MODELS", ("LR",))
    results = made_up_results()
    return {"declared": {"LR": grid.declared_by_rule(results, "LR")}, "results": results, "store": cv.Store(tmp_path),
            **QUIET}


def test_each_declared_configuration_is_opened_once_and_logged(sandbox):
    real_log = io.LOG.read_bytes()
    vault.run_test(**sandbox)
    log = io.read_log(sandbox["store"].log)
    assert len(log) == len(set(sandbox["declared"]["LR"].values())) == 4
    assert log["test_opened"].all() and (log["seed"] == 42).all() and (log["experiment"] == "exp2_test").all()
    assert len({cv.job_key(r) for r in log.to_dict("records")}) == 4
    assert io.LOG.read_bytes() == real_log


def test_saved_predictions_give_the_logged_metrics(sandbox, train):
    vault.run_test(**sandbox)
    log = io.read_log(sandbox["store"].log)
    saved = pd.read_csv(sandbox["store"].log.parent / "exp2_test_predictions.csv")
    assert saved.groupby("configuration")["unit"].nunique().tolist() == [100] * 4
    for (_, row), (_, part) in zip(log.iterrows(), saved.groupby("configuration", sort=False)):
        joined = evaluate.join_truth(part.set_index("unit")["pred"], data.load_test_truth())
        assert evaluate.score_test(joined)["nasa_score"] == pytest.approx(row["nasa_score"])


def test_second_opening_must_agree_with_the_first(sandbox, monkeypatch):
    vault.run_test(**sandbox)
    vault.run_test(**sandbox)
    assert len(io.read_log(sandbox["store"].log)) == 8
    shifted = data.load_test_truth() + 1
    monkeypatch.setattr(data, "load_test_truth", lambda: shifted)
    with pytest.raises(RuntimeError, match="with other numbers"):
        vault.run_test(**sandbox)


def test_a_list_that_the_rule_does_not_give_is_refused_before_opening(sandbox):
    changed = {**sandbox["declared"]["LR"], "headline": grid.engineered("LR", 100)}
    with pytest.raises(RuntimeError, match="selection rule"):
        vault.run_test(**{**sandbox, "declared": {"LR": changed}})
    assert not sandbox["store"].log.exists()


def test_a_configuration_with_two_roles_is_opened_once():
    c, d = Config("LR"), Config("LR", 5, ("mean",))
    assert vault.roles_of({"headline": c, "all": d, "reduced": c}) == {c: "headline, reduced", d: "all"}


def test_only_the_80_fitting_engines_reach_the_fit(train):
    config = Config("LR", 20, STATISTICS, scaler="standard")
    pipeline, val = vault.fit_on_80(config)
    fit_units, val_units = evaluate.split_engines(train["unit"])
    assert sorted(val["unit"].unique()) == list(val_units)
    inside = add_rolling(train, 20)
    inside = inside.loc[inside["unit"].isin(fit_units), config.columns]
    assert np.allclose(pipeline["scaler"].mean_, inside.mean()) and pipeline["scaler"].n_samples_seen_ == len(inside)


def test_test_rows_carry_the_whole_history(monkeypatch, test_cycles):
    """Only the test inputs are read here. No prediction is made and no truth is loaded."""
    monkeypatch.setattr(data, "load_test_truth", lambda: pytest.fail("the truth was loaded"))
    rows = vault.last_rows(Config("LR", 30, STATISTICS))
    assert len(rows) == 100
    for unit in (1, 49):
        history = test_cycles[test_cycles["unit"] == unit].sort_values("cycle")["s11"].to_numpy()
        assert rows.loc[unit, "s11_mean"] == pytest.approx(history[-30:].mean())
        assert rows.loc[unit, "s11_std"] == pytest.approx(history[-30:].std())
