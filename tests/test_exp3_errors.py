"""The error analysis, its LaTeX and its figures, on made-up engines where the answer is known."""
import re

import numpy as np
import pandas as pd
import pytest

import data
import exp3_comparisons as comp
import exp3_errors as errors
import exp3_predictions as preds
import exp3_report as report
import plots

KEYS = [e.key for e in preds.entries()]


def made_up(error_of, rul=None):
    """The long table, with every key's prediction = truth + error_of(key) (a number or one value per engine)."""
    rul = np.array([20] * 30 + [80] * 59 + [130] * 11) if rul is None else rul
    parts = [pd.DataFrame({"source": "made up", "model": key, "key": key, "unit": range(1, 101), "RUL": rul,
                           "pred": rul + error_of(key)}) for key in KEYS]
    return pd.concat(parts, ignore_index=True)


def test_zones_have_the_borders_of_the_other_experiments():
    assert list(errors.zone_of(pd.Series([7, 49, 50, 125, 126, 145]))) == [
        "RUL < 50", "RUL < 50", "50 to 125", "50 to 125", "RUL > 125", "RUL > 125"]


def test_the_shares_of_the_gain_are_those_of_the_squared_error():
    table = made_up(lambda key: np.array([10.0] * 30 + [4.0] * 59 + [-2.0] * 11) if key.endswith("_raw") else 1.0)
    gain = errors.gain_by_zone(table)
    rf = gain[gain["model"] == "Random Forest"].set_index("zone")
    assert rf["engines"].to_dict() == {"RUL < 50": 30, "50 to 125": 59, "RUL > 125": 11, "all": 100}
    whole = 30 * 99 + 59 * 15 + 11 * 3
    assert rf["share_of_reduction"].tolist() == pytest.approx([30 * 99 / whole, 59 * 15 / whole, 11 * 3 / whole, 1])
    assert rf["raw_bias"].tolist()[:3] == pytest.approx([10, 4, -2]) and rf["raw_late"].tolist() == [30, 59, 0, 89]
    assert rf["headline_rmse"].tolist() == pytest.approx([1] * 4)


def test_one_large_error_removed_is_seen_as_such():
    spike = np.zeros(100)
    spike[4] = 60.0
    table = made_up(lambda key: spike + 1 if key.endswith("_raw") else 2.0)
    row = errors.gain_by_engine(table).iloc[1]
    assert (row["engines_with_smaller_error"], row["engines_with_larger_error"]) == (1, 99)
    assert row["raw_errors_over_30"] == 1 and row["headline_errors_over_30"] == 0
    assert row["engines_that_make_up_the_whole_gain"] == 1 and row["top_10_gains_with_rul_below_50"] == 10
    assert row["share_from_raw_errors_over_30"] == pytest.approx((61 ** 2 - 4) / (61 ** 2 - 4 - 99 * 3))


def test_the_worst_engines_are_named_with_their_share():
    late = np.zeros(100)
    late[[9, 19]] = [20.0, 10.0]
    worst = errors.worst_engines(made_up(lambda key: late))
    part = worst[worst["key"] == "LSTM"]
    assert part["rank"].tolist() == [1, 2, 3, 4, 5] and part["unit"].tolist()[:2] == [10, 20]
    penalties = [np.exp(2) - 1, np.exp(1) - 1]
    assert part["share_of_score"].tolist()[:2] == pytest.approx([p / sum(penalties) for p in penalties])


def test_the_cap_builds_in_exactly_the_part_above_it():
    table = errors.cap_table(made_up(lambda key: 2.0)).set_index("key")
    perfect = table.loc["perfect capped predictor"]
    assert perfect["test_rmse"] == pytest.approx(np.sqrt(11 * 25 / 100)) and perfect["test_rmse_capped"] == 0
    assert perfect["share_of_squared_error_above_cap"] == 1 and perfect["engines_above_cap"] == 11
    assert table.loc["LSTM", "rmse_up_to_cap"] == pytest.approx(2)
    assert "v2_LSTM" not in table.index and table.loc["LSTM", "test_rmse"] == pytest.approx(2)


def test_the_largest_errors_are_on_their_own_side_and_carry_their_history():
    table = errors.largest_errors(made_up(lambda key: np.arange(100) - 50.0))
    late, early = (table[(table["model"] == "Random Forest") & (table["side"] == side)] for side in ("late", "early"))
    assert late["unit"].tolist() == [100, 99, 98, 97, 96] and early["unit"].tolist() == [1, 2, 3, 4, 5]
    assert late["error"].tolist() == [49, 48, 47, 46, 45] and early["error"].tolist() == [-50, -49, -48, -47, -46]
    seen = data.load_test().groupby("unit").size()
    assert table["history_cycles"].tolist() == seen[table["unit"]].tolist()


def test_partial_windows_split_the_engines_by_their_history():
    table = errors.partial_windows(made_up(lambda key: 3.0))
    seen = data.load_test().groupby("unit").size()
    for _, r in table.iterrows():
        group = seen < r["window_N"] if r["history"].startswith("fewer") else seen >= r["window_N"]
        assert r["engines"] == group.sum() and r["late"] == r["engines"] and r["rmse"] == pytest.approx(3)
    assert table.groupby("model", sort=False)["window_N"].first().tolist() == [100, 60, 60]


# --- LaTeX and figures ---

def made_up_differences():
    rows = []
    for family, (title, listed) in comp.FAMILIES.items():
        for i, (a, b) in enumerate(listed):
            for metric in comp.METRICS:
                d = -(3.0 + i + ord(family) - ord("A"))
                ends = {f"{m}_{level}_{end}": d + s * w for m in ("percentile", "bca") for level, w in (("95", 1), ("98.33", 1.5))
                        for end, s in (("low", -1), ("high", 1))}
                rows.append({"family": family, "comparison": title, "A": a, "B": b, "metric": metric, "difference": d, **ends,
                             "verdict": "separated" if metric in comp.VERDICT_METRICS else None, "seeds_agree": True})
    return pd.DataFrame(rows)


def body_rows(tex):
    tabular = re.search(r"\\begin\{tabular\}.*?\n(.*)\\end\{tabular\}", tex, re.S).group(1)
    return [line for line in tabular.splitlines() if line.endswith(r"\\") and "multicolumn" not in line]


def test_the_verdict_table_marks_a_reference_with_the_lower_error_and_disagreeing_seeds():
    table = made_up_differences()
    tex = report.verdict_tex(table)
    assert r"\dagger" not in tex and r"\ddagger" not in tex and r"\S" not in tex and tex.count("$^{*}$") == 2
    at = (table["family"] == "C") & (table["A"] == "LR_headline") & (table["metric"] == "low_rul_rmse")
    table.loc[at, "difference"] = 4.0
    table.loc[(table["family"] == "D") & (table["metric"] == "nasa_score"), "seeds_agree"] = False
    tex = report.verdict_tex(table)
    assert tex.count(r"$^{\dagger}$") == 1 + 1 and tex.count(r"$^{\ddagger}$") == 3 + 1      # cells, and the note
    assert {line.count("&") for line in body_rows(tex)} == {10}


def test_the_verdict_table_explains_an_interval_that_looks_stronger_than_its_verdict():
    table = made_up_differences()
    at = (table["family"] == "B") & (table["A"] == "LR_headline") & (table["metric"] == "nasa_score")
    table.loc[at, "percentile_98.33_high"] = 0.5
    table.loc[at, "verdict"] = "suggestive"
    assert report.verdict_tex(table).count(r"$^{\S}$") == 1 + 1


def test_an_interval_end_is_never_printed_as_zero():
    row = made_up_differences().iloc[0].copy()
    row["bca_98.33_high"] = -0.04
    assert "-0.04" in report._verdict_cell(row, (2, 1))


def test_the_forest_plot_shows_each_difference_at_its_own_label():
    table = made_up_differences()
    ax = plots.plot_differences(table).axes[0]
    shown = [(line.get_xdata()[0], line.get_ydata()[0]) for line in ax.lines if len(line.get_xdata()) == 1]
    part = table[table["metric"] == "test_rmse"]
    assert [x for x, _ in shown] == part["difference"].tolist()
    assert [t.get_text() for t in ax.get_yticklabels()] == [a.split("_")[0] for a in part["A"]]
    assert list(ax.get_yticks()) == [y for _, y in shown]
    bars = [tuple(line.get_xdata()) for line in ax.lines if len(line.get_xdata()) == 2 and line.get_ydata()[0] < 0]
    assert bars[0::2] == list(zip(part["bca_98.33_low"], part["bca_98.33_high"]))
    assert bars[1::2] == list(zip(part["bca_95_low"], part["bca_95_high"]))
    texts = " ".join(t.get_text() for t in ax.texts).replace("\n", " ")
    assert "headline has lower error" in texts and "reference has lower error" in texts


def test_the_scatter_highlights_exactly_the_engines_below_50_and_matches_by_engine():
    truth = pd.Series([20, 49, 50, 130], index=[1, 2, 3, 4])
    pred = pd.Series([120.0, 55, 49, 22], index=[4, 3, 2, 1])        # other order on purpose
    fig = plots.plot_scatter(truth, {"first": pred, "second": pred})
    for ax in fig.axes:
        points = {line.get_label(): (list(line.get_xdata()), list(line.get_ydata())) for line in ax.lines
                  if line.get_label().startswith("RUL")}
        assert points["RUL < 50"] == ([20, 49], [22, 49]) and points["RUL $\\geq$ 50"] == ([50, 130], [55, 120])
        assert ax.lines[0].get_xdata().tolist() == ax.lines[0].get_ydata().tolist()      # the diagonal
        assert {"late", "early"} <= {t.get_text() for t in ax.texts}
    assert any(list(line.get_ydata()) == [data.RUL_CAP] * 2 for line in fig.axes[0].lines)
    assert fig.axes[2].get_xlim()[1] < 60 and fig.axes[0].get_xlabel() == "" and "true" in fig.axes[2].get_xlabel()
