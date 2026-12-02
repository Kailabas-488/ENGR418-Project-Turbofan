"""Experiment 3: the comparison. Intervals, verdicts and error analysis from the saved predictions.

Nothing is fit and the test set is not opened: every number comes from files that earlier stages or other people wrote.
"""
import pandas as pd

import exp3_comparisons as comp
import exp3_errors
import exp3_predictions as preds
import exp3_report
import results_io as io
from exp3_bootstrap import Bootstrap

DIGITS = 10         # of an interval end: the last bits of a matrix product are not promised to repeat


def interval_columns(found):
    return {f"{method}_{level}_{end}": round(value, DIGITS)
            for (method, level), interval in found.items() for end, value in zip(("low", "high"), interval)}


def model_table(boot, predictions):
    """Every metric of every entry with its intervals, at the first bootstrap seed."""
    scores = preds.metrics(predictions)
    about = predictions.drop_duplicates("key").set_index("key")[["source", "model"]]
    rows = []
    for key in scores.index:
        for metric in comp.METRICS:
            _, found = boot.intervals(metric, key)
            rows.append({"key": key, **about.loc[key], "metric": metric, "value": scores.loc[key, metric],
                         **interval_columns(found)})
    return pd.DataFrame(rows)


def seed_table(boots):
    """The verdict of every listed comparison and verdict metric, once per bootstrap seed."""
    rows = []
    for a, b in dict.fromkeys(pair for _, listed in comp.FAMILIES.values() for pair in listed):
        for metric in comp.VERDICT_METRICS:
            for seed, boot in boots.items():
                _, found = boot.intervals(metric, a, b)
                rows.append({"A": a, "B": b, "metric": metric, "seed": seed, "verdict": comp.verdict(found),
                             **interval_columns(found)})
    return pd.DataFrame(rows)


def difference_table(boot, scores, seeds):
    """Every listed comparison. Families carry a verdict, the weakest over the bootstrap seeds. The others carry none."""
    verdicts = seeds.groupby(["A", "B", "metric"])["verdict"].agg(list)
    listed = [(letter, title, pair) for letter, (title, part) in comp.FAMILIES.items() for pair in part]
    listed += [("exploratory", title, pair) for title, part in comp.EXPLORATORY for pair in part]
    rows = []
    for family, title, (a, b) in listed:
        for metric in comp.METRICS:
            observed, found = boot.intervals(metric, a, b)
            row = {"family": family, "comparison": title, "A": a, "B": b, "metric": metric,
                   "value_A": scores.loc[a, metric], "value_B": scores.loc[b, metric],
                   "difference": scores.loc[a, metric] - scores.loc[b, metric], **interval_columns(found)}
            if abs(observed - row["difference"]) > 1e-9 * max(1, abs(observed)):
                raise ValueError(f"{a} minus {b}, {metric}: the bootstrap and the metric disagree")
            if family in comp.FAMILIES and metric in comp.VERDICT_METRICS:
                by_seed = verdicts[a, b, metric]
                row["verdict"] = comp.weakest(by_seed)
                row["seeds_agree"] = len(set(by_seed)) == 1
            rows.append(row)
    return pd.DataFrame(rows)


def compute(resamples=comp.RESAMPLES, say=print):
    """Every table of the comparison and of the error analysis, as a dictionary of data frames. Takes ten seconds."""
    predictions = preds.load()
    truth, wide = preds.truth_of(predictions), preds.wide(predictions)
    boots = {}
    for seed in comp.BOOTSTRAP_SEEDS:
        boots[seed] = Bootstrap(truth, wide, seed, resamples)
        say(f"bootstrap seed {seed}: {resamples:,} resamples of {len(truth)} engines", flush=True)
    first = boots[comp.BOOTSTRAP_SEEDS[0]]
    seeds = seed_table(boots)
    return {"intervals": model_table(first, predictions), "verdicts_by_seed": seeds,
            "differences": difference_table(first, preds.metrics(predictions), seeds),
            **{name: build(predictions) for name, build in exp3_errors.TABLES.items()}}


def write_tables():
    """Rebuild the LaTeX tables from the saved result files. Resamples nothing, fits nothing, writes nothing in results/."""
    tables = {name: io.read_csv(io.RESULTS / f"exp3_{name}.csv")
              for name in ("intervals", "differences", "gain_by_zone", "cv_to_test")}
    exp3_report.write_tex(tables)
    return tables


def run(say=print):
    """Write every table and figure of Experiment 3, and log the recomputed reference metrics if they are not yet."""
    predictions = preds.load()
    added = preds.log_references(predictions)
    say(f"{predictions['key'].nunique()} sets of saved predictions, {added} reference rows added to the log")
    tables = compute(say=say)
    for name, table in tables.items():
        io.write_csv(io.RESULTS / f"exp3_{name}.csv", table)
    exp3_report.write_tex(tables)
    exp3_report.figures(tables, predictions)
    return tables
