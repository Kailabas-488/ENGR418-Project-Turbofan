"""Append-only results log, and the tables generated from it."""
import csv
import io
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from data import ROOT
from models import MODEL_NAMES, PARAMS

RESULTS = ROOT / "results"
RESULTS_FIGURES = RESULTS / "figures"
REPORT_TABLES = ROOT / "report" / "tables"
REPORT_FIGURES = ROOT / "report" / "figures"
LOG = RESULTS / "results_log.csv"
REFERENCE = ROOT / "reference" / "xdmanflow_saa_v1" / "results"

LOG_COLUMNS = ["timestamp", "source", "experiment", "model", "feature_set", "window_N", "params", "seed",
               "cv_rmse", "cv_rmse_fold_sd", "val_rmse", "test_opened", "test_rmse", "nasa_score", "low_rul_rmse",
               "test_rmse_capped", "sklearn_version",
               "cv_split", "n_features", "cv_fit_rmse", "cv_low_rmse", "cv_low_bias", "cv_full_window_rmse",
               "cv_testlike_rmse"]
# A run is identified by these. Every choice (statistics, cycle, scaler, selector, k, PCA) is written into
# feature_set, window_N or params, and the fold assignment into cv_split (empty in Experiment 1).
IDENTITY = ["model", "feature_set", "window_N", "params", "seed", "cv_split"]
TEST_METRICS = ["test_rmse", "nasa_score", "low_rul_rmse", "test_rmse_capped"]
METRICS = ["cv_rmse", "cv_rmse_fold_sd", "val_rmse", *TEST_METRICS]


def log_header(path=LOG):
    with open(path, newline="") as f:
        return next(csv.reader(f), [])


def append_log(rows, path=LOG):
    """Add rows to the log, stamped with time and library version. Existing rows are never touched.

    A log written with other columns is refused, and nothing is written: see `migrate_log`.
    """
    frame = pd.DataFrame(rows)
    unknown = set(frame.columns) - set(LOG_COLUMNS)
    if unknown:
        raise ValueError(f"columns not in the log: {sorted(unknown)}")
    path = Path(path)
    if path.exists() and log_header(path) != LOG_COLUMNS:
        raise ValueError(f"{path.name} has other columns than LOG_COLUMNS: call results_io.migrate_log first")
    frame = frame.assign(timestamp=datetime.now().isoformat(timespec="seconds"), sklearn_version=sklearn.__version__)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = frame.reindex(columns=LOG_COLUMNS).to_csv(header=not path.exists(), index=False)
    with open(path, "a", newline="") as f:
        f.write(text)  # one write, so an interrupted run cannot leave half a row


def migrate_log(path=LOG):
    """Add the columns that LOG_COLUMNS gained since the log was written, empty for the old rows.

    Works on the text of each field, so no logged value is parsed, rounded or reformatted. Columns are only ever added:
    a log with a column that LOG_COLUMNS lacks is refused. Returns the added columns.
    """
    path = Path(path)
    with open(path, newline="") as f:
        header, *rows = list(csv.reader(f))
    if set(header) - set(LOG_COLUMNS):
        raise ValueError(f"would drop columns: {sorted(set(header) - set(LOG_COLUMNS))}")
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"{path.name} has rows that do not match its header")
    if header == LOG_COLUMNS:
        return []
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(LOG_COLUMNS)
    for row in rows:
        fields = dict(zip(header, row))
        writer.writerow([fields.get(column, "") for column in LOG_COLUMNS])
    temporary = path.with_suffix(".migrating")
    temporary.write_text(text.getvalue())
    os.replace(temporary, path)  # all or nothing
    return [column for column in LOG_COLUMNS if column not in header]


def read_csv(path):
    """Read exactly what was written. The default parser of pandas can change the last digit of a number."""
    return pd.read_csv(path, float_precision="round_trip")


def read_log(path=LOG):
    return read_csv(path)


def same_run(log, row, experiment):
    """Mask of the log rows with the identity of `row`. An empty field matches only an empty field."""
    mask = log["experiment"] == experiment
    for column in IDENTITY:
        value = row.get(column, "")
        if value is None or value == "" or pd.isna(value):
            mask &= log[column].isna()
        else:
            mask &= log[column] == value
    return mask


def latest(log, experiment):
    """The most recent row of each run (see IDENTITY) of an experiment. The log is in time order."""
    rows = log[log["experiment"] == experiment]
    return rows.drop_duplicates(IDENTITY, keep="last")


def differing_metrics(old, new):
    """The metrics in which two openings of one configuration disagree. Nine digits have to agree."""
    return [m for m in METRICS if not pd.isna(old[m]) and not pd.isna(new.get(m, np.nan))
            and not np.isclose(new[m], old[m], rtol=1e-9, atol=0)]


def log_opening(row, path=LOG):
    """Log one opening of the test set, and stop if it contradicts an earlier opening of the same configuration.

    Every opening is logged, also a contradicting one. That one is filed under `<experiment>_mismatch`, so it can never
    replace the first result in a table.
    """
    path = Path(path)
    if path.exists():
        log = read_log(path)
        earlier = log[same_run(log, row, row["experiment"]) & (log["test_opened"] == True)]  # noqa: E712
        for _, old in earlier.iterrows():
            wrong = differing_metrics(old, row)
            if wrong:
                append_log([{**row, "experiment": row["experiment"] + "_mismatch"}], path)
                found = ", ".join(f"{m} {row[m]!r} (logged {old[m]!r})" for m in wrong)
                raise RuntimeError(f"{row['model']}, {row['feature_set']}: this configuration was opened on "
                                   f"{old['timestamp']} with other numbers: {found}")
    append_log([row], path)


def params_text(key):
    return json.dumps(PARAMS[key])


def baseline_comparison(log, experiment="exp1_baseline", seed=42):
    """Our logged numbers beside the reported ones, one row per model."""
    reported = json.loads((REFERENCE / "baseline_results.json").read_text())
    zones = pd.read_csv(REFERENCE / "error_by_zone.csv").set_index("zone").loc["Critical (RUL < 50)"]
    rows = latest(log, experiment)
    out = []
    for key, name in MODEL_NAMES.items():
        mine = rows[(rows["model"] == name) & rows["test_opened"]]
        if len(mine) != 1 or int(mine["seed"].iloc[0]) != seed:
            raise ValueError(f"expected one test-opening row at seed {seed} for {name}, found {len(mine)}")
        mine = mine.iloc[0]
        seeds = rows.loc[rows["model"] == name, "cv_rmse"]
        out.append({
            "model": name,
            "val_rmse": mine["val_rmse"], "reported_val_rmse": reported[name]["val_rmse"],
            "test_rmse": mine["test_rmse"], "reported_test_rmse": reported[name]["test_rmse"],
            "nasa_score": mine["nasa_score"], "reported_nasa_score": reported[name]["test_nasa_score"],
            "low_rul_rmse": mine["low_rul_rmse"], "reported_low_rul_rmse": zones.get(f"{key}_rmse"),
            "test_rmse_capped": mine["test_rmse_capped"],
            "cv_rmse": mine["cv_rmse"], "cv_rmse_fold_sd": mine["cv_rmse_fold_sd"],
            "cv_seeds": len(seeds), "cv_rmse_seed_mean": seeds.mean(),
            "cv_rmse_seed_sd": seeds.std(ddof=1) if len(seeds) > 1 else float("nan"),
        })
    return pd.DataFrame(out)


def _cell(value, digits):
    return "--" if pd.isna(value) else f"{value:.{digits}f}"


def baseline_comparison_tex(table):
    """LaTeX tabular: reported row above reproduced row for each model. Best value per column is not marked,
    because the point of the table is agreement."""
    lines = [r"% Generated by src/main_rul.py from results/results_log.csv. Do not edit by hand.",
             r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Training engines} & \multicolumn{4}{c}{Test engines (last cycle)} \\",
             r"\cmidrule(lr){3-4} \cmidrule(l){5-8}",
             r"Model & Source & Val. & CV & RMSE & Score & $<$50 & Capped \\", r"\midrule"]
    for _, r in table.iterrows():
        short = "".join(word[0] for word in r["model"].split())
        lines.append(f"{short} & Reported & {_cell(r.reported_val_rmse, 2)} & -- & {_cell(r.reported_test_rmse, 2)} & "
                     f"{_cell(r.reported_nasa_score, 1)} & {_cell(r.reported_low_rul_rmse, 2)} & -- " + r"\\")
        lines.append(f" & This work & {_cell(r.val_rmse, 2)} & ${_cell(r.cv_rmse, 2)} {{\\pm}}{_cell(r.cv_rmse_fold_sd, 2)}$ & "
                     f"{_cell(r.test_rmse, 2)} & {_cell(r.nasa_score, 1)} & {_cell(r.low_rul_rmse, 2)} & "
                     f"{_cell(r.test_rmse_capped, 2)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def error_zones_tex(zones):
    """LaTeX tabular of the test error by range of true RUL."""
    names = {"RUL < 50": r"RUL $<$ 50", "50 <= RUL <= 125": r"50 to 125", "RUL > 125": r"RUL $>$ 125", "all": "All"}
    lines = [r"% Generated by src/main_rul.py. Do not edit by hand.",
             r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Model & True RUL & RMSE & Mean error & Late & Score \\", r"\midrule"]
    for i, (model, part) in enumerate(zones.groupby("model", sort=False)):
        if i:
            lines.append(r"\addlinespace")
        for j, (_, r) in enumerate(part.iterrows()):
            short = "".join(word[0] for word in model.split()) if j == 0 else ""
            lines.append(f"{short} & {names[r.zone]} & {r.rmse:.2f} & ${r.mean_error:+.2f}$ & "
                         f"{r.late_engines}/{r.engines} & {r.nasa_score:.1f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_csv(path, frame):
    """Full precision, so two runs can be compared bit for bit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
