"""Experiment 3: every saved test prediction in one long table. Reads files, fits nothing and opens nothing.

Each entry has one row per test engine. Predictions are matched to the truth by engine id, and the truth that each file
carries has to equal data/raw/RUL_FD001.txt.
"""
import json
from dataclasses import dataclass

import pandas as pd

import data
import evaluate
import results_io as io
from exp2_declared import DECLARED
from models import MODEL_NAMES

EXPERIMENT = "exp3_reference"
SOURCE = "main_rul.py exp3"
COLUMNS = ["source", "model", "key", "unit", "RUL", "pred"]

EXP1 = "results/exp1_test_predictions.csv"
EXP2 = "results/exp2_test_predictions.csv"
SAA_V1 = "reference/xdmanflow_saa_v1/results/lstm_test_predictions.csv"
SAA_V2 = "reference/xdmanflow_saa_v1/v2_test_predictions.csv"
V2_COLUMNS = {"v2_LR": ("Linear Regression, temporal", "Linear Regression|temporal"),
              "v2_RF": ("Random Forest, temporal", "Random Forest|temporal"),
              "v2_HGB": ("Hist. Gradient Boosting, temporal", "Hist. Gradient Boosting|temporal"),
              "v2_MLP": ("Windowed MLP", "Windowed MLP|window 30"),
              "v2_LSTM": ("LSTM, as copied by v2", "LSTM (SAA v1)|window 30")}


@dataclass(frozen=True)
class Entry:
    """One set of 100 predictions: where it is stored, and which rows and column of that file it is."""
    key: str
    source: str
    model: str
    file: str
    column: str = "pred"
    truth: str = "RUL"
    configuration: str = ""     # Experiment 2 only: the file holds all configurations below each other


def entries():
    """The 18 entries, in a fixed order."""
    out = [Entry(f"{m}_raw", "Experiment 1", f"{name}, raw", EXP1, f"pred_{m}") for m, name in MODEL_NAMES.items()]
    for role, short, text in (("headline", "headline", "headline"), ("all", "all", "all three statistics"),
                              ("with_cycle", "cycle", "with cycle")):
        out += [Entry(f"{m}_{short}", "Experiment 2", f"{name}, {text}", EXP2,
                      configuration=DECLARED[m][role].label) for m, name in MODEL_NAMES.items()]
    out.append(Entry("LSTM", "SAA v1", "LSTM", SAA_V1, "pred_LSTM"))
    out += [Entry(key, "SAA v2", name, SAA_V2, column, "rul_true") for key, (name, column) in V2_COLUMNS.items()]
    return out


def read_entry(entry, truth, root=data.ROOT):
    """Predictions and truth of one entry, in the order of the truth. Any missing or repeated engine stops here."""
    saved = io.read_csv(root / entry.file)
    if entry.configuration:
        saved = saved[saved["configuration"] == entry.configuration]
    saved = saved.set_index("unit")
    joined = evaluate.join_truth(saved[entry.column], truth)
    if not joined["RUL"].eq(saved[entry.truth].reindex(joined.index)).all():
        raise ValueError(f"{entry.key}: the truth in {entry.file} is not the one in RUL_FD001.txt")
    if joined["pred"].isna().any():
        raise ValueError(f"{entry.key}: an engine has no prediction")
    return joined


def load(root=data.ROOT):
    """The long table: source, model, key, unit, RUL, pred."""
    truth, parts = data.load_test_truth(), []
    for entry in entries():
        joined = read_entry(entry, truth, root).reset_index()
        parts.append(joined.assign(source=entry.source, model=entry.model, key=entry.key)[COLUMNS])
    table = pd.concat(parts, ignore_index=True)
    if not (wide(table)["v2_LSTM"] == wide(table)["LSTM"]).all():
        raise ValueError("the LSTM column of v2 is not the LSTM file of v1")
    return table


def wide(table):
    """One row per engine, one column per key, in the order of the entries."""
    return table.pivot(index="unit", columns="key", values="pred")[list(dict.fromkeys(table["key"]))]


def truth_of(table):
    return table.drop_duplicates("unit").set_index("unit")["RUL"].sort_index()


def metrics(table):
    """The four test metrics of every entry, indexed by key."""
    rows = {key: evaluate.score_test(part.set_index("unit")) for key, part in table.groupby("key", sort=False)}
    return pd.DataFrame(rows).T[io.TEST_METRICS]


def reference_rows(table):
    """Log rows of the models that are not ours, recomputed here from their saved predictions."""
    scores = metrics(table)
    rows = []
    for entry in entries():
        if entry.source.startswith("SAA") and entry.key != "v2_LSTM":     # v2_LSTM is the LSTM file once more
            rows.append({"source": SOURCE, "experiment": EXPERIMENT, "model": f"{entry.model} ({entry.source})",
                         "feature_set": "saved predictions", "window_N": "", "seed": "", "cv_split": "",
                         "params": json.dumps({"file": entry.file, "column": entry.column}),
                         "test_opened": False, **scores.loc[entry.key]})
    return rows


def log_references(table, path=io.LOG):
    """Log the recomputed reference metrics, once. Other numbers for a row that is already logged stop the run."""
    log, new = io.read_log(path), []
    for row in reference_rows(table):
        earlier = log[io.same_run(log, row, EXPERIMENT)]
        for _, old in earlier.iterrows():
            wrong = io.differing_metrics(old, row)
            if wrong:
                raise RuntimeError(f"{row['model']}: logged on {old['timestamp']} with other numbers: {', '.join(wrong)}")
        if earlier.empty:
            new.append(row)
    if new:
        io.append_log(new, path)
    return len(new)
