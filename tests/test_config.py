from itertools import product

import numpy as np
import pytest

import cv
import exp2_grid as grid
import results_io as io
from config import Config, Job, shuffled_split
from features import DIAGNOSTICS, RAW_FEATURES, STATISTICS


def every_job():
    """Every configuration, seed and split that the grids can produce, for all chosen N."""
    configs = []
    for m, n in product(grid.MODELS, cv.WINDOWS):
        configs += [grid.raw(m), *grid.sweep(m), *grid.ablation(m, n), *grid.selection_grid(m, n), *grid.pca_grid(m, n),
                    grid.pca_control(m, n), *grid.mechanism_grid(m), *grid.cycle_grid(m, n, ("slope",))]
    configs = list(dict.fromkeys(configs))
    return list(dict.fromkeys(grid.seed_jobs(configs) + grid.repeat_jobs(configs)))


def test_no_two_settings_share_their_log_fields():
    """The log identifies a run by these fields only, so every choice has to be visible in them."""
    jobs = every_job()
    assert len(jobs) > 1000
    assert len({cv.job_key(j.log_fields()) for j in jobs}) == len(jobs)


@pytest.mark.parametrize("change", [
    {"model": "GB"}, {"window": 40}, {"statistics": ("mean",)}, {"cycle": True}, {"selector": "f_regression", "k": 10},
    {"selector": "f_regression", "k": 20}, {"selector": "rf_importance", "k": 10}, {"scaler": "standard"},
    {"scaler": "standard", "pca": 0.9}, {"scaler": "standard", "pca": 0.95}])
def test_each_single_choice_gives_its_own_row_after_a_round_trip_through_the_log(tmp_path, change):
    base = {"model": "RF", "window": 30, "statistics": STATISTICS}
    path = tmp_path / "log.csv"
    for c in (Config(**base), Config(**{**base, **change})):
        io.append_log([{"experiment": "exp2_cv", "test_opened": False, **Job(c).log_fields()}], path)
    rows = io.latest(io.read_log(path), "exp2_cv")
    assert len(rows) == 2
    assert [cv.job_key(r) for r in rows.to_dict("records")] == [
        cv.job_key(Job(Config(**base)).log_fields()), cv.job_key(Job(Config(**{**base, **change})).log_fields())]


@pytest.mark.parametrize("other", [{"seed": 43}, {"split": shuffled_split(1)}])
def test_seed_and_folds_are_part_of_the_identity(other):
    c = Config("RF")
    assert cv.job_key(Job(c).log_fields()) != cv.job_key(Job(c, **other).log_fields())


@pytest.mark.parametrize("bad", [
    {"model": "SVM"}, {"window": 30}, {"statistics": ("mean",)}, {"window": 30, "statistics": ("median",)},
    {"selector": "f_regression"}, {"k": 10}, {"selector": "lasso", "k": 10}, {"pca": 0.9}, {"scaler": "robust"},
    {"pca": 1.5, "scaler": "standard"}, {"window": 30, "statistics": ("mean", "mean")},
    {"window": 30, "statistics": STATISTICS, "selector": "f_regression", "k": 10, "pca": 0.9, "scaler": "standard"}])
def test_contradictory_settings_are_refused(bad):
    with pytest.raises(ValueError):
        Config(**{"model": "RF", **bad})


def test_statistics_in_any_order_are_the_same_configuration():
    assert Config("RF", 30, ("slope", "mean")) == Config("RF", 30, ("mean", "slope"))


def test_columns_follow_the_choices():
    assert Config("LR").columns == RAW_FEATURES
    assert len(Config("LR", 30, STATISTICS).columns) == 63
    assert Config("LR", 30, ("slope",), cycle=True).columns[-1] == "cycle"
    assert Config("LR", 30, ("level",)).uses_diagnostics and not Config("LR", 30, ("mean",)).uses_diagnostics


def test_pipeline_steps_match_the_configuration():
    def steps(**kw):
        return list(Config("GB", 30, STATISTICS, **kw).make_pipeline().named_steps)
    assert steps() == ["scaler", "model"]
    assert steps(selector="f_regression", k=10) == ["scaler", "selector", "model"]
    assert steps(scaler="standard", pca=0.9) == ["scaler", "pca", "model"]


@pytest.mark.parametrize("config", [
    Config("LR", 5, STATISTICS), Config("LR", 5, STATISTICS, selector="f_regression", k=10),
    Config("LR", 5, STATISTICS, scaler="standard", pca=0.95)])
def test_no_pipeline_step_sees_the_held_out_engines(config):
    frame = cv.training_frame(5)
    fit_rows, held_out = cv.split_rows(frame, Job(config).split)[0]
    poisoned = frame.copy()
    poisoned.iloc[held_out, [frame.columns.get_loc(c) for c in config.columns]] = 1e6
    X = frame[config.columns].iloc[:500]
    predictions = [config.make_pipeline().fit(f[config.columns].iloc[fit_rows], f["RUL_capped"].iloc[fit_rows]).predict(X)
                   for f in (frame, poisoned)]
    assert (predictions[0] == predictions[1]).all()


def test_selectors_keep_exactly_k_features():
    frame = cv.training_frame(5)
    rows = frame[frame["unit"] <= 10]
    for selector in ("f_regression", "rf_importance"):
        config = Config("LR", 5, STATISTICS, selector=selector, k=10)
        pipeline = config.make_pipeline()
        if selector == "rf_importance":
            pipeline.set_params(selector__estimator__n_estimators=5)
        pipeline.fit(rows[config.columns], rows["RUL_capped"])
        assert pipeline["selector"].get_support().sum() == 10 and pipeline["model"].n_features_in_ == 10


def test_pca_keeps_the_requested_variance_with_the_fewest_components():
    frame = cv.training_frame(5)
    for share in grid.PCA_SHARES:
        config = Config("LR", 5, STATISTICS, scaler="standard", pca=share)
        ratio = config.make_pipeline().fit(frame[config.columns], frame["RUL_capped"])["pca"].explained_variance_ratio_
        assert ratio.sum() >= share > ratio[:-1].sum()


def test_model_parameters_are_the_fixed_ones():
    model = Config("RF", 30, STATISTICS).make_pipeline(7)["model"]
    assert (model.n_estimators, model.max_depth, model.min_samples_leaf, model.random_state) == (300, 10, 5, 7)


def test_diagnostics_are_never_declared_candidates():
    for m in grid.MODELS:
        candidates = [grid.raw(m), *grid.ablation(m, 30), *grid.selection_grid(m, 30), *grid.pca_grid(m, 30),
                      *grid.cycle_grid(m, 30, ("slope",))]
        assert not any(c.uses_diagnostics for c in candidates) and not set(DIAGNOSTICS) & set(STATISTICS)
        assert grid.pca_control(m, 30) not in candidates


def test_ablation_is_all_seven_combinations():
    assert sorted(map(len, grid.SUBSETS)) == [1, 1, 1, 2, 2, 2, 3] and len(set(grid.SUBSETS)) == 7
    assert np.array([len(c.columns) for c in grid.ablation("LR", 30)]).tolist() == [33, 33, 33, 48, 48, 48, 63]
