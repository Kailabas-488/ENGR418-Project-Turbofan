"""Experiment 3: where the error is. Tables from the saved predictions and the log, nothing is fit.

`error` is predicted minus true RUL, so a positive error is late. History length is the number of cycles that the test
file has of an engine.
"""
import numpy as np
import pandas as pd

import cv
import data
import evaluate
import exp2_grid as grid
import exp3_predictions as preds
import results_io as io
from config import Job
from exp2_declared import DECLARED
from metrics import nasa_penalties, nasa_score, rmse
from models import MODEL_NAMES

WORST = 5                       # engines per list
LARGE_ERROR = 30                # cycles, what counts as a large error in the gain table
ZONES = ("RUL < 50", "50 to 125", "RUL > 125")
MODELS = tuple(MODEL_NAMES)


def zone_of(true):
    """The zone of each engine, with the borders of evaluate.error_by_zone."""
    return np.select([true < evaluate.LOW_RUL, true <= data.RUL_CAP], ZONES[:2], ZONES[2])


def errors(predictions):
    """Engines x keys: predicted minus true."""
    return preds.wide(predictions).sub(preds.truth_of(predictions), axis=0)


def history_length():
    """Cycles in the test file per engine. Reads the test inputs only."""
    return data.load_test().groupby("unit")["cycle"].max()


# --- a. where the gain over raw comes from ---

def gain_by_zone(predictions):
    """Squared error of raw and headline by zone of true RUL, and the zone's share of the whole reduction."""
    true, error = preds.truth_of(predictions), errors(predictions)
    zones, rows = pd.Series(zone_of(true), index=true.index), []
    for m in MODELS:
        before, after = error[f"{m}_raw"], error[f"{m}_headline"]
        whole = (before ** 2).sum() - (after ** 2).sum()
        for zone in (*ZONES, "all"):
            inside = (zones == zone) | (zone == "all")
            b, a = before[inside], after[inside]
            reduction = (b ** 2).sum() - (a ** 2).sum()
            rows.append({"model": MODEL_NAMES[m], "zone": zone, "engines": int(inside.sum()),
                         "raw_rmse": np.sqrt((b ** 2).mean()), "headline_rmse": np.sqrt((a ** 2).mean()),
                         "raw_bias": b.mean(), "headline_bias": a.mean(),
                         "raw_late": int((b > 0).sum()), "headline_late": int((a > 0).sum()),
                         "squared_error_reduction": reduction, "share_of_reduction": reduction / whole})
    return pd.DataFrame(rows)


def gain_by_engine(predictions):
    """Is the gain spread over the engines, or is it a few large errors that are gone?"""
    error, rows = errors(predictions), []
    for m in MODELS:
        before, after = error[f"{m}_raw"].abs(), error[f"{m}_headline"].abs()
        gain = (before ** 2 - after ** 2).sort_values(ascending=False, kind="stable")
        rows.append({
            "model": MODEL_NAMES[m], "engines_with_smaller_error": int((after < before).sum()),
            "engines_with_larger_error": int((after > before).sum()),
            "raw_median_abs_error": before.median(), "headline_median_abs_error": after.median(),
            f"raw_errors_over_{LARGE_ERROR}": int((before > LARGE_ERROR).sum()),
            f"headline_errors_over_{LARGE_ERROR}": int((after > LARGE_ERROR).sum()),
            "squared_error_reduction": gain.sum(),
            f"share_from_raw_errors_over_{LARGE_ERROR}": gain[before[gain.index] > LARGE_ERROR].sum() / gain.sum(),
            **{f"share_of_top_{k}": gain.head(k).sum() / gain.sum() for k in (5, 10, 20)},
            "engines_that_make_up_the_whole_gain": int((gain.cumsum() < gain.sum()).sum() + 1),
            "median_gain_abs_error": (before - after).median(),
            "top_10_gains_with_rul_below_50": int((preds.truth_of(predictions)[
                gain.head(10).index] < evaluate.LOW_RUL).sum())})
    return pd.DataFrame(rows)


# --- b. how concentrated the NASA score is ---

def worst_engines(predictions, count=WORST):
    """The engines that add most to each model's score, with their share of it."""
    true, wide, rows = preds.truth_of(predictions), preds.wide(predictions), []
    for key in wide:
        penalty = pd.Series(nasa_penalties(y_true=true, y_pred=wide[key]), index=true.index)
        top = penalty.sort_values(ascending=False, kind="stable").head(count)
        for rank, unit in enumerate(top.index, 1):
            rows.append({"key": key, "rank": rank, "unit": unit, "RUL": true[unit], "pred": wide.loc[unit, key],
                         "error": wide.loc[unit, key] - true[unit], "penalty": penalty[unit],
                         "share_of_score": penalty[unit] / penalty.sum()})
    return pd.DataFrame(rows)


# --- c. why cross-validation and test differ ---

def cv_to_test(predictions, log_path=io.LOG):
    """From the CV RMSE to the test RMSE, one change per step.

    cv_rmse             every cycle of the held-out training engines, mean over five folds, capped target
    cv_testlike_rmse    the same predictions, but one random cycle per engine (31 or later), mean over 20 draws
    test_rmse_capped    the test engines at the cycle where each was cut off, one model fit on 80 engines, capped target
    test_rmse           the same predictions, uncapped target
    """
    log, scores, rows = io.latest(io.read_log(log_path), cv.EXPERIMENT), preds.metrics(predictions), []
    for m in MODELS:
        for role, config in (("raw", grid.raw(m)), ("headline", DECLARED[m]["headline"]), ("all", DECLARED[m]["all"]),
                             ("cycle", DECLARED[m]["with_cycle"])):
            logged = log[io.same_run(log, Job(config).log_fields(), cv.EXPERIMENT)]
            if len(logged) != 1:
                raise ValueError(f"{config.label}: expected one cross-validation row, found {len(logged)}")
            row = {"key": f"{m}_{role}", "model": MODEL_NAMES[m], "role": role,
                   **logged.iloc[0][["cv_rmse", "cv_testlike_rmse"]],
                   **scores.loc[f"{m}_{role}", ["test_rmse_capped", "test_rmse"]]}
            row["step_one_random_cycle"] = row["cv_testlike_rmse"] - row["cv_rmse"]
            row["step_test_engines"] = row["test_rmse_capped"] - row["cv_testlike_rmse"]
            row["step_uncapped_target"] = row["test_rmse"] - row["test_rmse_capped"]
            rows.append(row)
    return pd.DataFrame(rows)


# --- d. what the cap builds in ---

def cap_table(predictions):
    """The error of a predictor that is right about the capped target, and what the engines above the cap add."""
    true, wide = preds.truth_of(predictions), preds.wide(predictions)
    above = true > data.RUL_CAP
    candidates = {"perfect capped predictor": true.clip(upper=data.RUL_CAP), **{k: wide[k] for k in wide if k != "v2_LSTM"}}
    rows = []
    for key, pred in candidates.items():
        squared = (pred - true) ** 2
        rows.append({"key": key, "test_rmse": rmse(y_true=true, y_pred=pred),
                     "test_rmse_capped": rmse(y_true=true.clip(upper=data.RUL_CAP), y_pred=pred),
                     "nasa_score": nasa_score(y_true=true, y_pred=pred), "engines_above_cap": int(above.sum()),
                     "rmse_above_cap": rmse(y_true=true[above], y_pred=pred[above]),
                     "rmse_up_to_cap": rmse(y_true=true[~above], y_pred=pred[~above]),
                     "share_of_squared_error_above_cap": squared[above].sum() / squared.sum()})
    return pd.DataFrame(rows)


# --- e. the largest errors, f. partial windows ---

def largest_errors(predictions, count=WORST):
    """The most late and the most early predictions of each headline."""
    true, error, seen, rows = preds.truth_of(predictions), errors(predictions), history_length(), []
    for m in MODELS:
        ordered = error[f"{m}_headline"].sort_values(ascending=False, kind="stable")
        for side, part in (("late", ordered.head(count)), ("early", ordered.tail(count)[::-1])):
            for rank, (unit, value) in enumerate(part.items(), 1):
                rows.append({"model": MODEL_NAMES[m], "side": side, "rank": rank, "unit": unit, "RUL": true[unit],
                             "pred": true[unit] + value, "error": value, "history_cycles": int(seen[unit])})
    return pd.DataFrame(rows)


def partial_windows(predictions):
    """Error of the engines with fewer cycles than the headline's N, beside the others and beside the raw model.

    The two groups differ in true RUL, so a difference between them is not the effect of the window.
    """
    true, error, seen, rows = preds.truth_of(predictions), errors(predictions), history_length(), []
    for m in MODELS:
        n = DECLARED[m]["headline"].window
        for group, inside in ((f"fewer than {n} cycles", seen < n), (f"{n} cycles or more", seen >= n)):
            for role in ("raw", "headline"):
                e = error.loc[inside, f"{m}_{role}"]
                rows.append({"model": MODEL_NAMES[m], "window_N": n, "history": group, "role": role,
                             "engines": int(inside.sum()), "mean_RUL": true[inside].mean(),
                             "min_RUL": int(true[inside].min()), "rmse": np.sqrt((e ** 2).mean()),
                             "bias": e.mean(), "late": int((e > 0).sum())})
    return pd.DataFrame(rows)


TABLES = {"gain_by_zone": gain_by_zone, "gain_by_engine": gain_by_engine, "worst_engines": worst_engines,
          "cv_to_test": cv_to_test, "cap": cap_table, "largest_errors": largest_errors,
          "partial_windows": partial_windows}
