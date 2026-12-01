"""Experiment 2: the test set. Opened once for each declared configuration (src/exp2_declared.py), at seed 42.

Every configuration is fit on the 80 engines that Experiment 1 fits on, so the only difference from the raw baseline is
the features. Every step of the pipeline, the scaler included, sees those 80 engines only.
"""
import pandas as pd

import cv
import data
import evaluate
import exp2_grid as grid
import experiment1
import results_io as io
from config import SEED, Job
from features import add_rolling
from metrics import rmse
from models import MODEL_NAMES

EXPERIMENT = "exp2_test"
SOURCE = "main_rul.py exp2-test"


def last_rows(config):
    """The last cycle of each test engine, taken after the rolling features have seen its whole history."""
    test = data.load_test()
    return data.last_cycle_rows(add_rolling(test, config.window) if config.window else test)


def fit_on_80(config, seed=SEED):
    """The pipeline fit on the baseline's 80 engines, and the rows of the other 20."""
    train = cv.training_frame(config.window)
    fit_units, _ = evaluate.split_engines(train["unit"])
    inside = train["unit"].isin(fit_units)
    pipeline = config.make_pipeline(seed).fit(train.loc[inside, config.columns], train.loc[inside, evaluate.TARGET])
    return pipeline, train[~inside]


def check_declared(declared, results):
    """The declared list has to be what the written rule gives on the logged cross-validation results."""
    for m in grid.MODELS:
        if declared[m] != grid.declared_by_rule(results, m):
            raise RuntimeError(f"{m}: the declared configurations are not the ones the selection rule gives")


def roles_of(declared):
    """{configuration: "headline, reduced"}: a configuration may fill more than one role, and is opened once."""
    names = {}
    for role, config in declared.items():
        names[config] = f"{names[config]}, {role}" if config in names else role
    return names


def check_openings(log, declared=None):
    """Stop unless the log holds exactly the openings it may hold: the three baselines and the declared configurations,
    each at least once, every one at seed 42, and every repeat with the numbers of the first.

    How often a configuration was opened does not matter. Running a stage again adds rows and must change nothing.
    """
    if declared is None:
        from exp2_declared import DECLARED as declared
    opened = log[log["test_opened"] == True]  # noqa: E712
    allowed = {f"{MODEL_NAMES[m]}, raw": ("exp1_baseline", {"model": MODEL_NAMES[m], "params": io.params_text(m),
                                                            "feature_set": experiment1.FEATURE_SET, "seed": SEED})
               for m in declared}
    allowed.update({c.label: (EXPERIMENT, Job(c).log_fields()) for roles in declared.values() for c in roles.values()})
    unexplained = pd.Series(True, index=opened.index)
    for label, (experiment, fields) in allowed.items():
        rows = opened[io.same_run(opened, fields, experiment)]
        if rows.empty:
            raise RuntimeError(f"{label}: declared, but not opened")
        if rows[io.TEST_METRICS].isna().any(axis=None):
            raise RuntimeError(f"{label}: an opening without its metrics")
        for _, row in rows.iloc[1:].iterrows():
            wrong = io.differing_metrics(rows.iloc[0], row)
            if wrong:
                raise RuntimeError(f"{label}: two openings disagree on {', '.join(wrong)}")
        unexplained[rows.index] = False
    if unexplained.any():
        row = opened[unexplained].iloc[0]
        raise RuntimeError(f"opened without a declaration: {row['experiment']}, {row['model']}, {row['feature_set']}, "
                           f"seed {row['seed']}")


def run_test(declared=None, store=None, results=None, say=print):
    """Open the test set for every declared configuration. Each opening is logged before the next fit starts."""
    if declared is None:
        from exp2_declared import DECLARED as declared
    store = store or cv.Store()
    results = results or cv.Results(store.load_folds())
    check_declared(declared, results)
    truth = data.load_test_truth()
    predictions, zones = [], []
    for m in grid.MODELS:
        for config, roles in roles_of(declared[m]).items():
            pipeline, val = fit_on_80(config)
            val_rmse = rmse(y_true=val[evaluate.TARGET], y_pred=evaluate.predict(pipeline, val[config.columns]))
            last = last_rows(config)
            pred = pd.Series(evaluate.predict(pipeline, last[config.columns]), index=last.index)
            joined = evaluate.join_truth(pred, truth)
            folds = results.values(Job(config))
            row = {"source": SOURCE, "experiment": EXPERIMENT, **Job(config).log_fields(), "cv_rmse": folds.mean(),
                   "cv_rmse_fold_sd": folds.std(ddof=1), "val_rmse": val_rmse, "test_opened": True,
                   "n_features": int(pipeline["model"].n_features_in_), **evaluate.score_test(joined)}
            io.log_opening(row, store.log)      # stops here if an earlier opening gave other numbers
            about = {"model": MODEL_NAMES[m], "roles": roles, "configuration": config.label}
            predictions.append(joined.reset_index().assign(**about)[[*about, "unit", "RUL", "pred"]])
            zones.append(evaluate.error_by_zone(joined).assign(**about))
            folder = store.log.parent
            io.write_csv(folder / "exp2_test_predictions.csv", pd.concat(predictions))
            io.write_csv(folder / "exp2_error_by_zone.csv", pd.concat(zones)[
                [*about, "zone", "engines", "rmse", "mean_error", "late_engines", "nasa_score"]])
            say(f"{config.label} ({roles}): val RMSE {val_rmse:.2f}, test RMSE {row['test_rmse']:.2f}, NASA score "
                f"{row['nasa_score']:.1f}, RUL<50 {row['low_rul_rmse']:.2f}, capped {row['test_rmse_capped']:.2f}",
                flush=True)
