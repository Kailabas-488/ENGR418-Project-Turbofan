"""Tables and figures of Experiment 2, on made-up runs."""
import numpy as np
import pandas as pd
import pytest

import cv
import exp2_grid as grid
import exp2_report as report
import plots
import results_io as io
from config import Config, Job
from features import KEPT_SENSORS, RAW_FEATURES, STATISTICS, feature_columns


def skill(config, fold):
    """A made-up RMSE with a known structure: larger N is better up to 30, slope helps, cycle helps, reduction hurts."""
    base = {"LR": 21, "RF": 18, "GB": 19}[config.model] + fold
    gain = 0.1 * min(config.window, 30) + ("slope" in config.statistics) + 0.5 * config.cycle
    return base - gain + (0.3 if config.selector or config.pca else 0) + 0.01 * (fold % 2) * config.window / 30


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """A finished Experiment 2 with made-up numbers, stored exactly as the real one is."""
    store = cv.Store(tmp_path_factory.mktemp("runs"))
    n = 30
    configs = [c for m in grid.MODELS for c in [
        grid.raw(m), *grid.sweep(m), *grid.ablation(m, n), *grid.cycle_grid(m, n, STATISTICS), *grid.cycle_grid(m, n, ("slope",)),
        *grid.selection_grid(m, n), *grid.pca_grid(m, n), grid.pca_control(m, n), *grid.mechanism_grid(m)]]
    jobs = list(dict.fromkeys([Job(c) for c in configs] + grid.seed_jobs(configs) + grid.repeat_jobs(configs)))
    folds, rows = [], []
    for job in jobs:
        part = [{**job.log_fields(), "fold": i + 1, "rmse": skill(job.config, i), "fit_rmse": skill(job.config, i) - 2,
                 "low_rmse": 10.0, "low_bias": 1.0, "n_features": len(job.config.columns),
                 **{f"rmse_from_{k}": skill(job.config, i) + 0.5 for k in cv.ROW_STARTS}} for i in range(5)]
        folds += part
        rows.append({"source": "test", "experiment": cv.EXPERIMENT, **job.log_fields(), "test_opened": False,
                     "n_features": len(job.config.columns), "cv_rmse": np.mean([p["rmse"] for p in part]),
                     "cv_rmse_fold_sd": np.std([p["rmse"] for p in part], ddof=1), "cv_fit_rmse": 1.0,
                     "cv_low_rmse": 10 + part[0]["rmse"], "cv_low_bias": part[0]["rmse"], "cv_testlike_rmse": 15.0 - part[0]["rmse"]})
    pd.DataFrame(folds).to_csv(store.folds, index=False)
    io.append_log(rows, store.log)
    return report.Runs(store)


def test_the_chosen_window_is_marked_once_per_model(runs):
    table = report.sweep_table(runs)
    assert table.groupby("model")["chosen"].apply(lambda c: (c == True).sum()).tolist() == [1, 1, 1]  # noqa: E712
    assert runs.chosen == {m: 30 for m in grid.MODELS}
    lines = report.sweep_tex(table).splitlines()
    assert next(line for line in lines if line.startswith("30 &")).count(r"\textbf") == 3


def test_every_row_stands_beside_its_own_numbers(runs):
    table = report.ablation_table(runs)
    for _, r in table.iterrows():
        config = Config({v: k for k, v in report.MODEL_NAMES.items()}[r["model"]], int(r["window_N"] or 0),
                        tuple(r["features"].split(" + ")[1:]))
        assert r["cv_rmse"] == pytest.approx(np.mean([skill(config, i) for i in range(5)]))
        raw = np.array([skill(grid.raw(config.model), i) for i in range(5)])
        d = np.array([skill(config, i) for i in range(5)]) - raw
        assert r["vs_raw"] == pytest.approx(d.mean()) and r["vs_raw_se"] == pytest.approx(d.std(ddof=1) / np.sqrt(5))
        assert r["late_vs_raw"] == pytest.approx(d.mean())


def test_adding_cycle_is_compared_with_the_same_features_without_it(runs):
    table = report.cycle_table(runs)
    with_cycle = table[table["features"].str.endswith("cycle")]
    assert np.allclose(with_cycle["vs_without_cycle"], -0.5) and np.allclose(with_cycle["late_vs_without_cycle"], -0.5)


def test_selection_and_pca_are_compared_with_all_features(runs):
    table = report.reduction_table(runs)
    reduced = table[(table["selector"] != "") | (table["pca"] != "")]
    assert len(reduced) == 3 * 9 and np.allclose(reduced["vs_all"], 0.3)


@pytest.mark.parametrize("name", ["sweep", "ablation", "cycle", "reduction", "mechanism", "finalist"])
def test_latex_tables_have_the_same_number_of_cells_in_every_row(runs, name):
    tex = getattr(report, f"{name}_tex")(getattr(report, f"{name}_table")(runs))
    spec = tex.split(r"\begin{tabular}{@{}")[1].split("@{}}")[0]
    body = [line for line in tex.split(r"\midrule")[1].splitlines() if line.endswith(r"\\")]
    assert body and all(line.count("&") == len(spec) - 1 for line in body)


def test_metric_that_prefers_another_configuration_is_flagged(runs):
    table = report.ranking_table(runs)
    assert set(table["metric"]) == set(report.METRIC_NAMES.values())
    assert table[table["metric"] == "CV RMSE"]["same_best_as_cv_rmse"].all()


def test_window_figure_draws_each_model_at_its_own_numbers(runs):
    table = report.sweep_table(runs).replace({"window_N": {"": np.nan}})
    table["window_N"] = table["window_N"].astype(float)
    fig = plots.plot_window_sweep(table)
    lines = {t.get_text() for t in fig.axes[0].texts}
    assert lines == {"LR", "RF", "GB"}
    for name, container in zip(plots.MODEL_STYLE, fig.axes[0].containers):
        part = table[table["model"] == name]
        x, y = container.lines[0].get_data()
        assert list(x) == [0, *cv.WINDOWS] and np.allclose(sorted(y), sorted(part["cv_rmse"]))
    assert "cycles" in fig.axes[0].get_xlabel() and "cycles" in fig.axes[0].get_ylabel()


def test_ablation_figure_puts_each_difference_on_its_own_row(runs):
    table = report.ablation_table(runs).replace({"window_N": {"": np.nan}})
    fig = plots.plot_statistics_ablation(table)
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    for name, container in zip(plots.MODEL_STYLE, fig.axes[0].containers):
        part = table[table["model"] == name].set_index("features")
        for x, y in zip(*container.lines[0].get_data()):
            assert x == pytest.approx(part.loc["raw + " + labels[round(y)], "vs_raw"])


def test_importance_figure_puts_each_bar_beside_its_own_label():
    features = feature_columns(STATISTICS)
    table = pd.DataFrame({"model": "Random Forest", "feature": features, "impurity": np.linspace(0, 1, 63),
                          "permutation_mean": np.linspace(0, 2, 63) ** 2, "permutation_sd": 0.01})
    fig = plots.plot_engineered_importance(table)
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert len(labels) == plots.TOP_FEATURES and labels[-1] == plots.engineered_label(features[-1])
    for feature in features[-plots.TOP_FEATURES:]:
        position = labels.index(plots.engineered_label(feature))
        row = table.set_index("feature").loc[feature]
        assert fig.axes[0].patches[position].get_width() == row["impurity"]
        assert fig.axes[1].patches[position].get_width() == row["permutation_mean"]


def test_engineered_labels_name_sensor_symbol_and_statistic():
    assert plots.engineered_label("s11_mean") == "s11 (Ps30), mean" and plots.engineered_label("op1") == "op1"
    assert len({plots.engineered_label(f) for f in feature_columns(STATISTICS)}) == 63


def test_permutation_blocks_cover_every_feature_once():
    blocks = [RAW_FEATURES] + [[f"{s}_{b}" for s in KEPT_SENSORS] for b in STATISTICS]
    assert sorted(sum(blocks, [])) == sorted(feature_columns(STATISTICS))


def opened_log(tmp_path, skip=None):
    """A log with the raw openings of Experiment 1 and one opening of every declared configuration, made-up numbers."""
    from exp2_declared import DECLARED
    path, value = tmp_path / "log.csv", 1.0
    rows = []
    for m, roles in DECLARED.items():
        rows.append({"source": "t", "experiment": "exp1_baseline", "model": report.MODEL_NAMES[m], "feature_set": "raw",
                     "params": "x", "seed": 42, "test_opened": True, "cv_rmse": 20.0, **dict.fromkeys(report.TEST_METRICS, 10.0)})
        for c in report.roles_of(roles):
            if (m, c.cycle, bool(c.pca or c.selector)) != skip:
                value += 1
                rows.append({"source": "t", "experiment": "exp2_test", **Job(c).log_fields(), "test_opened": True,
                             "cv_rmse": value, **dict.fromkeys(report.TEST_METRICS, value)})
    io.append_log(rows, path)
    return path


def test_the_test_table_puts_each_logged_number_beside_its_configuration(tmp_path):
    table = report.test_table(opened_log(tmp_path))
    assert len(table) == 12 and table["role"].tolist().count("raw") == 3
    declared = [r for _, r in table.iterrows() if r["role"] != "raw"]
    assert [r["cv_rmse"] for r in declared] == [float(i) for i in range(2, 11)]
    for r in declared:
        assert r["vs_raw_test_rmse"] == pytest.approx(r["test_rmse"] - 10) and r["test_rmse"] == r["cv_rmse"]


def test_the_test_table_names_every_configuration_once(tmp_path):
    table = report.test_table(opened_log(tmp_path))
    assert table[table["role"] != "raw"].groupby("model")["configuration"].nunique().tolist() == [3, 3, 3]
    tex = report.test_tex(table)
    assert tex.count(r"\\") == 12 + 2 and tex.count(r"\addlinespace") == 2 and "PCA 99\\%" in tex


def test_a_configuration_that_was_not_opened_stops_the_test_table(tmp_path):
    with pytest.raises(ValueError, match="not been opened"):
        report.test_table(opened_log(tmp_path, skip=("RF", True, False)))
