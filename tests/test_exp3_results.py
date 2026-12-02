"""Acceptance of Experiment 3: the saved tables are what the code computes, and they say what the pilot said."""
import json
import re
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

import data
import exp2_vault as vault
import exp3_comparisons as comp
import exp3_errors
import exp3_predictions as preds
import experiment3
import results_io as io

sys.path.insert(0, str(data.ROOT / "scripts"))
import measure_tables  # noqa: E402

TABLES = ["intervals", "verdicts_by_seed", "differences", *exp3_errors.TABLES]


def saved(name):
    return io.read_csv(io.RESULTS / f"exp3_{name}.csv")


@pytest.fixture(scope="module")
def computed():
    return experiment3.compute(say=lambda *a, **k: None)


@pytest.fixture(scope="module")
def differences():
    return saved("differences").set_index(["family", "A", "B", "metric"]).sort_index()


@pytest.mark.parametrize("name", TABLES)
def test_the_saved_table_is_what_the_code_computes(name, computed):
    fresh = computed[name].reset_index(drop=True)
    pd.testing.assert_frame_equal(saved(name), fresh, check_dtype=False, check_index_type=False, rtol=1e-9, atol=1e-9)


def test_every_table_on_disk_is_checked_above():
    assert {p.stem.removeprefix("exp3_") for p in io.RESULTS.glob("exp3_*.csv")} == set(TABLES)


# --- against the independent pilot: percentile 95%, 100,000 resamples, another generator ---

@pytest.mark.parametrize("key, value, low, high", [
    ("RF_headline", 13.18, 11.0, 15.3), ("GB_headline", 13.24, 11.2, 15.3), ("LR_headline", 17.18, 15.0, 19.2),
    ("LSTM", 15.41, 12.8, 17.9)])       # the pilot printed 12.7 for the LSTM. 200,000 other resamples gave 12.81
def test_model_intervals_agree_with_the_pilot(key, value, low, high):
    r = saved("intervals").set_index(["key", "metric"]).loc[(key, "test_rmse")]
    assert round(r["value"], 2) == value
    assert (r["percentile_95_low"], r["percentile_95_high"]) == pytest.approx((low, high), abs=0.1)


@pytest.mark.parametrize("family, a, b, metric, value, interval, tolerance", [
    ("A", "RF_headline", "RF_raw", "test_rmse", -4.91, (-7.70, -2.22), 0.1),
    ("B", "LR_headline", "RF_raw", "test_rmse", -0.91, (-3.76, 1.87), 0.1),
    ("C", "RF_headline", "LSTM", "test_rmse", -2.23, (-4.48, -0.00), 0.1),
    ("C", "RF_headline", "LSTM", "nasa_score", -115, (-261, 10), 3),
    ("C", "GB_headline", "LSTM", "test_rmse", -2.17, (-4.14, -0.09), 0.1),
    ("D", "RF_headline", "v2_RF", "test_rmse", -0.88, (-4.12, 2.27), 0.1),
    ("exploratory", "RF_headline", "GB_headline", "test_rmse", -0.06, (-1.20, 0.96), 0.1)])
def test_difference_intervals_agree_with_the_pilot(differences, family, a, b, metric, value, interval, tolerance):
    r = differences.loc[(family, a, b, metric)]
    assert r["difference"] == pytest.approx(value, abs=0.5 if metric == "nasa_score" else 0.005)
    assert (r["percentile_95_low"], r["percentile_95_high"]) == pytest.approx(interval, abs=tolerance)


def test_the_bca_interval_of_the_score_agrees_with_the_pilot(differences):
    r = differences.loc[("C", "RF_headline", "LSTM", "nasa_score")]
    assert (r["bca_95_low"], r["bca_95_high"]) == pytest.approx((-286, -5), abs=3)


# --- differences and verdicts ---

def test_every_declared_comparison_is_reported_and_nothing_else(differences):
    expected = {(f, a, b, m) for f, (_, listed) in comp.FAMILIES.items() for a, b in listed for m in comp.METRICS}
    expected |= {("exploratory", a, b, m) for _, listed in comp.EXPLORATORY for a, b in listed for m in comp.METRICS}
    assert set(differences.index) == expected and differences.index.is_unique


def test_differences_are_a_minus_b_of_the_project_metrics(differences):
    scores = preds.metrics(preds.load())
    for (_, a, b, metric), r in differences.iterrows():
        assert r["value_A"] == pytest.approx(scores.loc[a, metric], rel=1e-12)
        assert r["value_B"] == pytest.approx(scores.loc[b, metric], rel=1e-12)
        assert r["difference"] == pytest.approx(r["value_A"] - r["value_B"], rel=1e-9, abs=1e-9)


def test_only_the_families_carry_a_verdict_and_only_for_three_metrics(differences):
    for (family, _, _, metric), r in differences.iterrows():
        assert pd.notna(r["verdict"]) == (family != "exploratory" and metric != "test_rmse_capped")


def test_each_verdict_is_the_weakest_of_the_five_seeds_by_the_declared_rule(differences):
    by_seed = saved("verdicts_by_seed")
    for (a, b, metric), part in by_seed.groupby(["A", "B", "metric"]):
        assert part["seed"].tolist() == list(comp.BOOTSTRAP_SEEDS)
        verdicts = []
        for _, r in part.iterrows():
            verdicts.append(comp.verdict({(m, level): (r[f"{m}_{level}_low"], r[f"{m}_{level}_high"])
                                          for m in ("percentile", "bca") for level in comp.LEVELS}))
        assert verdicts == part["verdict"].tolist()
        for family, (_, listed) in comp.FAMILIES.items():
            if (a, b) in listed:
                row = differences.loc[(family, a, b, metric)]
                assert row["verdict"] == comp.weakest(verdicts)
                assert bool(row["seeds_agree"]) == (len(set(verdicts)) == 1)
                first = part[part["seed"] == comp.BOOTSTRAP_SEEDS[0]].iloc[0]
                assert row["bca_98.33_low"] == first["bca_98.33_low"]


def test_rf_headline_against_raw_rf_is_the_same_result_in_both_families(differences):
    for metric in comp.METRICS:
        a, b = (differences.loc[(f, "RF_headline", "RF_raw", metric)].drop("comparison") for f in "AB")
        pd.testing.assert_series_equal(a, b, check_names=False)


# --- the log ---

def test_the_references_are_logged_once_with_the_numbers_of_the_table():
    log = io.read_log()
    rows = log[log["experiment"] == preds.EXPERIMENT]
    assert not rows.duplicated(io.IDENTITY).any() and (rows["test_opened"] == False).all()  # noqa: E712
    scores = preds.metrics(preds.load())
    expected = [e.key for e in preds.entries() if e.source.startswith("SAA") and e.key != "v2_LSTM"]
    assert len(rows) == len(expected)
    for (_, row), key in zip(rows.iterrows(), expected):
        assert json.loads(row["params"])["file"].startswith("reference/")
        assert row[io.TEST_METRICS].astype(float).to_numpy() == pytest.approx(scores.loc[key].to_numpy(), rel=1e-12)


def test_experiment_3_opened_nothing():
    log = io.read_log()
    vault.check_openings(log)
    assert not (log["experiment"].str.startswith("exp3") & (log["test_opened"] == True)).any()  # noqa: E712


# --- error analysis: the pilot's numbers, and that each table adds up ---

def test_the_gain_shares_add_up_and_agree_with_the_saved_zones_of_experiment_1_and_2():
    gain = saved("gain_by_zone")
    for model, part in gain.groupby("model"):
        assert part.iloc[:3]["share_of_reduction"].sum() == pytest.approx(1)
        one = pd.read_csv(io.RESULTS / "exp1_error_by_zone.csv").query("model == @model")
        two = pd.read_csv(io.RESULTS / "exp2_error_by_zone.csv").query("model == @model and roles == 'headline, reduced'")
        for role, zones in (("raw", one), ("headline", two)):
            assert part[f"{role}_rmse"].to_numpy() == pytest.approx(zones["rmse"].to_numpy())
            assert part[f"{role}_bias"].to_numpy() == pytest.approx(zones["mean_error"].to_numpy())
            assert part[f"{role}_late"].tolist() == zones["late_engines"].tolist()


def test_rf_headline_has_the_smaller_error_on_54_engines():
    r = saved("gain_by_engine").set_index("model").loc["Random Forest"]
    assert (r["engines_with_smaller_error"], r["engines_with_larger_error"]) == (54, 46)


def test_the_score_concentration_agrees_with_the_pilot():
    share = saved("worst_engines").groupby("key")["share_of_score"].sum()
    assert f"{share['RF_raw']:.0%}" == "63%" and f"{share['RF_headline']:.0%}" == "49%"


def test_the_bridge_agrees_with_the_pilot_and_its_steps_add_up():
    bridge = saved("cv_to_test").set_index("key")
    steps = ["cv_rmse", "cv_testlike_rmse", "test_rmse_capped", "test_rmse"]
    assert [f"{v:.2f}" for v in bridge.loc["RF_headline", steps]] == ["11.29", "12.52", "12.23", "13.18"]
    added = bridge[[c for c in bridge if c.startswith("step_")]].sum(axis=1)
    assert np.allclose(bridge["cv_rmse"] + added, bridge["test_rmse"])
    assert len(bridge) == 12


def test_a_perfect_capped_predictor_has_rmse_3_74():
    cap = saved("cap").set_index("key")
    assert f"{cap.loc['perfect capped predictor', 'test_rmse']:.2f}" == "3.74"


def test_twelve_engines_have_fewer_than_60_cycles_and_a_mean_rul_of_116():
    part = saved("partial_windows").query("model == 'Random Forest' and role == 'headline'").set_index("history")
    assert part["engines"].tolist() == [12, 88]
    assert [f"{v:.0f}" for v in part["mean_RUL"]] == ["116", "70"]


# --- the report's tables ---

def tabular_rows(name):
    text = (io.REPORT_TABLES / f"exp3_{name}.tex").read_text()
    body = re.search(r"\\begin\{tabular\}.*\\end\{tabular\}", text, re.S).group(0)
    return [line.rstrip("\\ ").split(" & ") for line in body.splitlines() if line.endswith(r"\\")]


@pytest.mark.parametrize("position, key", list(enumerate([
    "LR_raw", "RF_raw", "GB_raw", "LR_headline", "RF_headline", "GB_headline", "LSTM", "v2_LR", "v2_RF", "v2_HGB", "v2_MLP"])))
def test_the_main_table_prints_the_saved_numbers_of_the_right_model(position, key):
    row = tabular_rows("main")[2:][position]
    table = saved("intervals").set_index(["key", "metric"])
    expected = []
    for metric, digits, ends in (("test_rmse", 2, 1), ("nasa_score", 1, 0), ("low_rul_rmse", 2, 1)):
        r = table.loc[(key, metric)]
        expected += [f"{r['value']:.{digits}f}", f"[{r['bca_95_low']:.{ends}f}, {r['bca_95_high']:.{ends}f}]"]
    expected.append(f"{table.loc[(key, 'test_rmse_capped'), 'value']:.2f}")
    assert [c.strip() for c in row[2:]] == expected
    label = row[1].replace("Hist. GB", "HGB").replace("Windowed MLP", "MLP")
    assert label.startswith(key.split("_")[1] if key.startswith("v2") else key.split("_")[0])


@pytest.mark.parametrize("name", ["exp3_main", "exp3_verdicts"])
def test_the_comparison_tables_are_bare_so_that_main_tex_holds_every_float_and_caption(name):
    text = (io.REPORT_TABLES / f"{name}.tex").read_text()
    assert r"\begin{table" not in text and r"\caption" not in text and r"\label" not in text


def test_the_verdict_table_prints_the_saved_verdicts(differences):
    words = {"separated": r"\textbf{sep.}", "suggestive": "sugg.", "not separated": "not sep."}
    listed = [(f, a, b) for f, (_, part) in comp.FAMILIES.items() for a, b in part]
    rows = tabular_rows("verdicts")[2:]
    assert len(rows) == 12
    for row, (family, a, b) in zip(rows, listed):
        first_of_family = (a, b) == comp.FAMILIES[family][1][0]
        assert row[0].strip().startswith(f"{family}:" if first_of_family else "") and bool(row[0].strip()) == first_of_family
        assert row[1].split("$")[0] == a.split("_")[0]
        for i, (metric, digits) in enumerate((("test_rmse", 2), ("nasa_score", 0), ("low_rul_rmse", 2))):
            r = differences.loc[(family, a, b, metric)]
            assert row[2 + 3 * i] == f"${r['difference']:+.{digits}f}$"
            assert row[4 + 3 * i].strip().split("$")[0] == words[r["verdict"]]


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
def test_every_table_fits_the_width_it_is_meant_for():
    intended = {"exp3_main": measure_tables.TEXT, "exp3_verdicts": measure_tables.TEXT,
                "exp3_zones": measure_tables.COLUMN, "exp3_bridge": measure_tables.COLUMN}
    assert {p.stem for p in io.REPORT_TABLES.glob("exp3_*.tex")} == set(intended)
    found = measure_tables.widths([io.REPORT_TABLES / f"{name}.tex" for name in intended])
    assert all(found[name] <= width for name, width in intended.items()), found


@pytest.mark.parametrize("name", ["exp3_differences", "exp3_scatter"])
def test_both_formats_of_each_figure_exist(name):
    assert (io.RESULTS_FIGURES / f"{name}.png").exists() and (io.REPORT_FIGURES / f"{name}.pdf").exists()
