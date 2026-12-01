import numpy as np
import pandas as pd
import pytest

import cv
import evaluate
import exp2_grid as grid
import results_io as io
from config import BASE_SPLIT, Config, Job, shuffled_split
from features import RAW_FEATURES, STATISTICS
from models import make_model

QUIET = {"say": lambda *a, **k: None, "n_jobs": 1}


def test_base_folds_and_numbers_are_those_of_experiment_1(train):
    expected = evaluate.grouped_cv_rmse(lambda: make_model("LR"), train, RAW_FEATURES, n_jobs=1)
    got = [cv.run_fold(Job(Config("LR")), fold)[2]["rmse"] for fold in range(5)]
    assert got == expected.tolist()


@pytest.mark.parametrize("split", [BASE_SPLIT, shuffled_split(1), shuffled_split(2), shuffled_split(3)])
def test_every_split_holds_out_each_engine_once_and_shares_none(train, split):
    held_out = []
    for fit_rows, val_rows in cv.split_rows(train, split):
        a, b = set(train["unit"].iloc[fit_rows]), set(train["unit"].iloc[val_rows])
        assert not a & b and len(b) == 20
        held_out += sorted(b)
    assert sorted(held_out) == list(range(1, 101))


def test_shuffled_splits_differ_from_each_other_and_repeat_exactly(train):
    first = {s: cv.split_rows(train, s)[0][1].tolist() for s in (BASE_SPLIT, *map(shuffled_split, (1, 2, 3)))}
    assert len({tuple(v) for v in first.values()}) == 4
    assert cv.split_rows(train, shuffled_split(2))[0][1].tolist() == first[shuffled_split(2)]


def test_testlike_rows_are_one_late_enough_cycle_per_engine(train):
    draws = cv.testlike_rows()
    assert len(draws) == 20 and len({tuple(d) for d in draws}) == 20
    for rows in draws:
        picked = train.iloc[rows]
        assert sorted(picked["unit"]) == list(range(1, 101)) and (picked["cycle"] >= 31).all()


def test_testlike_rmse_of_known_errors(train):
    true = train["RUL_capped"].to_numpy(dtype=float)
    assert cv.testlike_rmse(true) == 0 and cv.testlike_rmse(true + 3) == pytest.approx(3)


def test_fold_metrics_use_the_rows_they_name():
    held_out = pd.DataFrame({"cycle": [1, 2, 30, 31], "RUL": [60, 59, 40, 10], "RUL_capped": [60, 59, 40, 10]})
    m = cv.fold_metrics(pd.concat([held_out] + [held_out.assign(cycle=200, RUL=90, RUL_capped=90)]),
                        np.array([60, 59, 43, 14, 90, 90, 90, 90.0]))
    assert m["rmse"] == pytest.approx(np.sqrt(25 / 8))
    assert m["low_rmse"] == pytest.approx(np.sqrt(25 / 2)) and m["low_bias"] == pytest.approx(3.5)
    assert m["rmse_from_30"] == pytest.approx(np.sqrt(25 / 6)) and m["rmse_from_40"] == 0


def test_finished_runs_are_logged_skipped_and_repeated_with_force(tmp_path):
    store, jobs = cv.Store(tmp_path), [Job(Config("LR")), Job(Config("LR", 5, ("mean",)))]
    assert len(cv.run_jobs(jobs, "test", store=store, **QUIET)) == 2
    assert len(cv.run_jobs(jobs, "test", store=store, **QUIET)) == 0                   # resumed: nothing left to do
    assert len(io.read_log(store.log)) == 2
    before = store.load_folds()
    assert len(cv.run_jobs(jobs, "test", force=True, store=store, **QUIET)) == 2
    assert len(io.read_log(store.log)) == 4                                            # every run leaves a row
    after = store.load_folds()
    assert len(after) == len(before) == 10                                             # but counts once
    pd.testing.assert_frame_equal(after.reset_index(drop=True), before.reset_index(drop=True))


def test_a_run_interrupted_before_its_log_row_is_not_counted_and_runs_again(tmp_path):
    store, job = cv.Store(tmp_path), Job(Config("LR"))
    cv.run_jobs([job, Job(Config("LR", 5, ("mean",)))], "test", store=store, **QUIET)
    lines = store.log.read_text().splitlines(keepends=True)
    kept = [line for line in lines if "raw + mean" in line or line.startswith("timestamp")]
    store.log.write_text("".join(kept))          # as if the program had died between the fold file and the log
    assert len(store.load_folds()) == 5
    assert list(cv.run_jobs([job], "test", store=store, **QUIET)) == [job]
    assert len(store.load_folds()) == 10


def test_log_row_summarizes_the_saved_folds(tmp_path):
    store, job = cv.Store(tmp_path), Job(Config("LR", 5, STATISTICS))
    cv.run_jobs([job], "test", store=store, **QUIET)
    row, folds = io.read_log(store.log).iloc[0], store.load_folds()
    assert row["cv_rmse"] == folds["rmse"].mean() and row["cv_rmse_fold_sd"] == folds["rmse"].std(ddof=1)
    assert row["cv_full_window_rmse"] == folds["rmse_from_5"].mean() and row["n_features"] == 63
    assert row["cv_low_bias"] == folds["low_bias"].mean() and row["cv_fit_rmse"] == folds["fit_rmse"].mean()
    assert not row["test_opened"] and np.isnan(row["test_rmse"])
    oof = np.load(store.prediction_file(job.log_fields()))
    assert row["cv_testlike_rmse"] == cv.testlike_rmse(oof)
    frame = cv.training_frame(0)
    for i, (_, rows) in enumerate(cv.split_rows(frame, BASE_SPLIT)):
        error = oof[rows] - frame["RUL_capped"].to_numpy()[rows]
        assert np.sqrt((error ** 2).mean()) == pytest.approx(folds["rmse"].iloc[i])


def test_fold_file_with_other_columns_is_refused(tmp_path):
    store = cv.Store(tmp_path)
    store.folds.write_text("model,fold\nLR,1\n")
    with pytest.raises(ValueError, match="other columns"):
        cv.run_jobs([Job(Config("LR"))], "test", store=store, **QUIET)
    assert not store.log.exists()


# --- paired comparisons and the rules built on them, on made-up folds ---

def made_up(values):
    """Results from {config: five fold RMSEs}."""
    rows = [{**Job(c).log_fields(), "key": cv.job_key(Job(c).log_fields()), "fold": i + 1, "rmse": v}
            for c, folds in values.items() for i, v in enumerate(folds)]
    return cv.Results(pd.DataFrame(rows))


def test_paired_difference_removes_the_fold_to_fold_spread():
    a, b = Config("LR"), Config("LR", 5, ("mean",))
    results = made_up({a: [20, 15, 10, 25, 30], b: [19, 14, 9, 24, 29]})
    assert results.paired(Job(b), Job(a)) == (pytest.approx(-1), pytest.approx(0))
    mean, error = made_up({a: [1, 1, 1, 1, 1], b: [2, 3, 1, 2, 2]}).paired(Job(b), Job(a))
    assert mean == pytest.approx(1) and error == pytest.approx(np.std([1, 2, 0, 1, 1], ddof=1) / np.sqrt(5))


def test_incomplete_folds_are_refused():
    with pytest.raises(ValueError, match="incomplete"):
        made_up({Config("LR"): [1, 2, 3, 4]}).values(Job(Config("LR")))


def test_window_rule_takes_the_smallest_n_within_one_standard_error_of_the_best():
    def choose(differences):        # fold differences from the best N, which is 40
        base = np.array([20.0, 18, 16, 19, 17])
        table = {5: base + 3, 10: base + 2, 20: base + 1, 30: base + np.array(differences), 40: base}
        return grid.choose_window(made_up({grid.engineered("RF", n): v for n, v in table.items()}), "RF",
                                  windows=(5, 10, 20, 30, 40))
    assert choose([0.5, -0.4, 0.5, -0.4, 0.1]) == (30, 40)      # mean 0.06, error 0.20
    assert choose([0.3, 0.2, 0.3, 0.2, 0.25]) == (40, 40)       # mean 0.25, error 0.02: small but systematic


def test_declared_configurations_follow_the_written_rule():
    m, n = "RF", 30
    table = {grid.raw(m): 18.0, **{c: 25.0 for c in grid.sweep(m)}, grid.engineered(m, n): 14.0}
    table.update({c: 15.0 for c in grid.ablation(m, n) if c != grid.engineered(m, n)})
    table[Config(m, n, ("slope",))] = 13.0
    table.update({c: 16.0 for c in grid.selection_grid(m, n) + grid.pca_grid(m, n)})
    table[grid.selection_grid(m, n)[2]] = 15.5
    table.update({c: 12.5 for c in grid.cycle_grid(m, n, ("slope",))})
    table[grid.cycle_grid(m, n, ("slope",))[2]] = 12.0
    table[Config(m, n, ("identity",))] = 1.0                    # a diagnostic may not win, however good it looks
    table[grid.pca_control(m, n)] = 1.0
    declared = grid.declared_by_rule(made_up({c: [v] * 5 for c, v in table.items()}), m)
    assert declared == {"headline": Config(m, n, ("slope",)), "all": grid.engineered(m, n),
                        "with_cycle": Config(m, n, ("slope",), cycle=True), "reduced": grid.selection_grid(m, n)[2]}
    assert not declared["headline"].cycle and declared["with_cycle"].cycle
    assert grid.finalists(declared, m)[0] == grid.raw(m) and len(grid.finalists(declared, m)) == 5


def test_linear_regression_gets_one_seed_and_the_others_five():
    assert len(grid.seed_jobs([Config("LR")])) == 1 and len(grid.seed_jobs([Config("RF")])) == 5
    assert len(grid.repeat_jobs([Config("LR")])) == 4
