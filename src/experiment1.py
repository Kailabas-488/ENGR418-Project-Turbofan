"""Experiment 1: reproduce the reported baselines on raw single-cycle features."""
import pandas as pd

import data
import evaluate
import results_io as io
from features import RAW_FEATURES
from metrics import rmse
from models import MODEL_NAMES, is_stochastic, make_model

EXPERIMENT = "exp1_baseline"
FEATURE_SET = "raw (3 settings + 15 sensors, single cycle)"
SEED = 42                             # the baseline's seed, the only one that opens the test set
CV_SEEDS = (42, 43, 44, 45, 46)       # spread of the stochastic models, on training engines only


def run_experiment1(source, say=print):
    """Fit the three baselines, open the test set once for each, log every run and write all result files."""
    train, truth = data.load_train(), data.load_test_truth()
    last = data.last_cycle_rows(data.load_test())
    X = RAW_FEATURES
    folds, predictions, zones, importance = [], [], [], None

    for key, name in MODEL_NAMES.items():
        for seed in CV_SEEDS if is_stochastic(key) else (SEED,):
            fold_rmse = evaluate.grouped_cv_rmse(lambda: make_model(key, seed), train, X)
            folds += [{"model": name, "seed": seed, "fold": i + 1, "rmse": r} for i, r in enumerate(fold_rmse)]
            row = {"source": source, "experiment": EXPERIMENT, "model": name, "feature_set": FEATURE_SET,
                   "window_N": "", "params": io.params_text(key), "seed": seed,
                   "cv_rmse": fold_rmse.mean(), "cv_rmse_fold_sd": fold_rmse.std(ddof=1), "test_opened": False}
            if seed == SEED:
                scaler, model, val = evaluate.fit_baseline(make_model(key, seed), train, X)
                X_val = scaler.transform(val[X])
                row["val_rmse"] = rmse(y_true=val[evaluate.TARGET], y_pred=evaluate.predict(model, X_val))
                pred = pd.Series(evaluate.predict(model, scaler.transform(last[X])), index=last.index)
                joined = evaluate.join_truth(pred, truth)
                row.update(evaluate.score_test(joined), test_opened=True)
                predictions.append(joined["pred"].rename(f"pred_{key}"))
                zones.append(evaluate.error_by_zone(joined).assign(model=name))
                if key == "RF":
                    importance = evaluate.importance_table(model, X_val, val[evaluate.TARGET], seed)
                say(f"{name}: val RMSE {row['val_rmse']:.2f}, test RMSE {row['test_rmse']:.2f}, "
                    f"NASA score {row['nasa_score']:.1f}, RUL<50 {row['low_rul_rmse']:.2f}, "
                    f"capped {row['test_rmse_capped']:.2f}")
            say(f"{name}, seed {seed}: 5-fold CV RMSE {row['cv_rmse']:.2f} +/- {row['cv_rmse_fold_sd']:.2f}")
            # at once, so that no test opening can go unlogged if a later step fails
            io.log_opening(row) if row["test_opened"] else io.append_log([row])

    pred_table = pd.concat([truth, *predictions], axis=1).reset_index()
    io.write_csv(io.RESULTS / "exp1_test_predictions.csv", pred_table)
    io.write_csv(io.RESULTS / "exp1_cv_folds.csv", pd.DataFrame(folds))
    zones = pd.concat(zones)[["model", "zone", "engines", "rmse", "mean_error", "late_engines", "nasa_score"]]
    io.write_csv(io.RESULTS / "exp1_error_by_zone.csv", zones)
    io.write_csv(io.RESULTS / "exp1_feature_importance.csv", importance)
    return write_tables()


def write_tables():
    """Rebuild every table from the log and the saved result files. Fits nothing and never touches the test set."""
    table = io.baseline_comparison(io.read_log())
    io.write_csv(io.RESULTS / "exp1_comparison.csv", table.round(4))
    io.write_text(io.REPORT_TABLES / "exp1_comparison.tex", io.baseline_comparison_tex(table))
    io.write_text(io.REPORT_TABLES / "exp1_error_by_zone.tex",
                  io.error_zones_tex(pd.read_csv(io.RESULTS / "exp1_error_by_zone.csv")))
    return table


def figures():
    """Draw the figures from the training data and the saved importance table."""
    import plots  # here, so that running the experiment does not need a plotting backend
    return plots.make_experiment1_figures(data.load_train(), pd.read_csv(io.RESULTS / "exp1_feature_importance.csv"))
