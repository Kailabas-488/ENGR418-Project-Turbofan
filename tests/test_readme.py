"""The README quotes results, so it is checked against the saved table and cannot go stale unnoticed."""
from pathlib import Path

import pandas as pd

import data
import results_io as io

README = (Path(__file__).resolve().parents[1] / "README.md").read_text()


def test_readme_table_matches_the_saved_comparison():
    table = pd.read_csv(io.RESULTS / "exp1_comparison.csv").set_index("model")
    for model, r in table.iterrows():
        expected = (f"| {model} | {r.val_rmse:.2f} | {r.cv_rmse:.2f} ± {r.cv_rmse_fold_sd:.2f} | {r.test_rmse:.2f} | "
                    f"{r.nasa_score:.1f} | {r.low_rul_rmse:.2f} | {r.test_rmse_capped:.2f} |")
        assert expected in README


def test_readme_statements_match_the_results():
    zones = pd.read_csv(io.RESULTS / "exp1_error_by_zone.csv")
    low = zones[zones["zone"] == "RUL < 50"].set_index("model")["mean_error"]
    assert "+{:.1f}, +{:.1f} and +{:.1f} cycles".format(*low) in README
    importance = pd.read_csv(io.RESULTS / "exp1_feature_importance.csv").set_index("feature")
    assert importance["impurity"].idxmax() == "s11" and f"{importance['impurity'].max():.0%} of the total" in README
    assert importance["permutation_mean"].idxmax() == "s9"
    table = pd.read_csv(io.RESULTS / "exp1_comparison.csv").set_index("model")
    gap = table.loc["Gradient Boosting", "cv_rmse"] - table.loc["Random Forest", "cv_rmse"]
    assert f"their CV difference ({gap:.2f})" in README
    assert (table["val_rmse"] < table["cv_rmse"]).all()
    assert table.loc["Random Forest", "cv_rmse_seed_sd"] < 0.01
    train = data.load_train()
    rises = sum(g["s9"].corr(g["RUL_capped"]) < 0 for _, g in train.groupby("unit"))
    assert f"rises towards failure in {rises} of the 100 engines and falls in the other {100 - rises}" in README


# --- Experiment 2 ---

def exp2_csv(name):
    return io.read_csv(io.RESULTS / f"exp2_{name}.csv")


def test_readme_carries_the_test_table_of_experiment_2():
    role = {"raw": "raw", "headline, reduced": "headline (also the better reduction)", "all": "all three statistics",
            "with_cycle": "with cycle"}
    table = exp2_csv("test")
    for _, r in table.iterrows():
        conf = "" if r["role"] == "raw" else f" ({r['configuration']})"
        assert (f"| {r['model']} | {role[r['role']]}{conf} | {r.cv_rmse:.2f} | {r.test_rmse:.2f} | {r.nasa_score:.1f} | "
                f"{r.low_rul_rmse:.2f} | {r.test_rmse_capped:.2f} |") in README
    t = table.set_index(["model", "role"])["test_rmse"]
    nasa = table.set_index(["model", "role"])["nasa_score"]
    raw, head = "raw", "headline, reduced"
    rf, gb, lr = "Random Forest", "Gradient Boosting", "Linear Regression"
    assert f"test RMSE falls from {t[rf, raw]:.2f} to {t[rf, head]:.2f} (RF),\n  {t[gb, raw]:.2f} to {t[gb, head]:.2f} (GB) and {t[lr, raw]:.2f} to {t[lr, head]:.2f} (LR)" in README
    assert f"NASA score from {nasa[rf, raw]:.1f} to {nasa[rf, head]:.1f}, {nasa[gb, raw]:.1f} to {nasa[gb, head]:.1f} and {nasa[lr, raw]:.1f} to {nasa[lr, head]:.1f}" in README.replace("\n  ", " ")
    low = table.set_index(["model", "role"])["low_rul_rmse"]
    assert f"RMSE falls from {low[rf, raw]:.2f} to {low[rf, head]:.2f} (RF)" in README.replace("\n  ", " ")
    cycle_text = (f"the RMSE with it is lower for GB ({t[gb, 'all']:.2f} to {t[gb, 'with_cycle']:.2f}) and higher for LR "
                  f"({t[lr, 'all']:.2f} to {t[lr, 'with_cycle']:.2f}) and RF ({t[rf, 'all']:.2f} to "
                  f"{t[rf, 'with_cycle']:.2f})")
    assert cycle_text in README.replace("\n  ", " ")


def test_readme_statements_of_experiment_2_match_the_results():
    flat = README.replace("\n  ", " ")
    reduction = exp2_csv("reduction")
    ab = exp2_csv("ablation").set_index(["model", "features"])
    rf, gb, lr = "Random Forest", "Gradient Boosting", "Linear Regression"
    slope = "raw + slope"
    assert f"slope alone reaches a CV RMSE of {ab.loc[(rf, slope), 'cv_rmse']:.2f} (RF) and {ab.loc[(gb, slope), 'cv_rmse']:.2f} (GB)" in flat
    everything = "raw + mean + std + slope"
    assert f"{ab.loc[(rf, everything), 'cv_rmse']:.2f} and {ab.loc[(gb, everything), 'cv_rmse']:.2f} for all three" in flat
    lr_slope = ab.loc[(lr, slope)]
    assert f"({lr_slope['vs_raw']:.2f} ± {lr_slope['vs_raw_se']:.2f})" in flat and lr_slope["vs_raw"] > -0.2
    sweep = exp2_csv("sweep")
    chosen = sweep[sweep["chosen"] == True].set_index("model")["window_N"]  # noqa: E712
    assert chosen[rf] == chosen[gb] == 60 and chosen[lr] == 100
    red = exp2_csv("reduction").set_index(["model", "selector", "k"])
    top30 = red[(red.index.get_level_values("selector") == "rf_importance") & (red.index.get_level_values("k") == 30)]
    assert f"{top30.loc[rf]['vs_all'].iloc[0]:.2f} ± {top30.loc[rf]['vs_all_se'].iloc[0]:.2f} (RF)" in flat
    assert f"{top30.loc[gb]['vs_all'].iloc[0]:.2f} ± {top30.loc[gb]['vs_all_se'].iloc[0]:.2f} (GB)" in flat
    reduction = exp2_csv("reduction")
    pca = reduction[(reduction["pca"] == 0.99) & (reduction["model"] == lr)].iloc[0]
    assert f"changes it by {pca['vs_all']:.2f} ± {pca['vs_all_se']:.2f}" in flat
    cyc = exp2_csv("cycle").set_index(["model", "features"])
    base = "raw + mean + std + slope + cycle"
    assert (f"CV RMSE of RF by {-cyc.loc[(rf, base), 'vs_without_cycle']:.2f} ± {cyc.loc[(rf, base), 'vs_without_cycle_se']:.2f} "
            f"and of GB by {-cyc.loc[(gb, base), 'vs_without_cycle']:.2f} ± {cyc.loc[(gb, base), 'vs_without_cycle_se']:.2f}") in flat
    late = lambda m: (cyc.loc[(m, base), 'late_vs_without_cycle'], cyc.loc[(m, base), 'late_vs_without_cycle_se'])  # noqa: E731
    assert f"({late(rf)[0]:.2f} ± {late(rf)[1]:.2f} and {late(gb)[0]:.2f} ± {late(gb)[1]:.2f})" in flat
    assert f"(+{cyc.loc[(lr, base), 'late_vs_without_cycle']:.2f} ± {cyc.loc[(lr, base), 'late_vs_without_cycle_se']:.2f})" in flat
    mech = exp2_csv("mechanism").set_index(["model", "features"])
    mean = mech.loc[(rf, "raw + mean")]
    assert f"rises by {mean['vs_raw']:.2f} ± {mean['vs_raw_se']:.2f}" in flat and mean["fit_vs_raw"] < 0
    fin = exp2_csv("finalists")
    assert fin["cv_rmse_seed_sd"].max() < 0.03
    headline = fin[fin["role"] == "with_cycle"].set_index("model")[[f"vs_headline_{k}" for k in ("base", "repeat_1", "repeat_2", "repeat_3")]]
    assert (headline.loc[[rf, gb]] < 0).all().all() and headline.loc[lr].min() < 0 < headline.loc[lr].max()
    assert (fin[fin["role"] == "all"].set_index("model").loc[[rf, gb], [f"vs_headline_repeat_{i}" for i in (1, 2, 3)]] > 0).all().all()
    others = exp2_csv("ranking").query("metric != 'CV RMSE'")
    assert f"in {(~others['same_best_as_cv_rmse']).sum()} of {len(others)} comparisons" in flat
    worse = reduction[reduction["model"] != lr]
    f_test, pca_rows = worse[worse["selector"] == "f_regression"]["vs_all"], worse[worse["pca"] > 0]["vs_all"]
    assert f"F-test ({f_test.min():.1f} to {f_test.max():.1f} cycles)" in flat
    assert f"PCA ({pca_rows.min():.1f} to {pca_rows.max():.1f} cycles)" in flat
    lives = data.load_test().groupby("unit")["cycle"].max()
    assert f"{(lives >= 60).sum()} of the 100 test engines have 60 cycles, and {(lives >= 100).sum()} have 100" in flat
    assert (fin[fin["role"] != "raw"][[f"vs_raw_repeat_{i}" for i in (1, 2, 3)]] < 0).all().all()
    life = data.load_train().groupby("unit")["cycle"].transform("max")
    assert f"only {(data.load_train()['cycle'] >= 120).mean():.0%} of the training rows" in flat and life.max() > 0


# --- Experiment 3 ---

def exp3_csv(name):
    return io.read_csv(io.RESULTS / f"exp3_{name}.csv")


def families():
    """The comparisons that carry a verdict, by family, headline and metric."""
    return exp3_csv("differences").query("family != 'exploratory'").set_index(["family", "A", "metric"]).sort_index()


MAIN_ROWS = {"LR_raw": "| Raw | LR |", "RF_raw": "| Raw | RF |", "GB_raw": "| Raw | GB |",
             "LR_headline": "| Headline | LR |", "RF_headline": "| Headline | RF |", "GB_headline": "| Headline | GB |",
             "LSTM": "| SAA v1 | LSTM |", "v2_LR": "| SAA v2 | LR, temporal |", "v2_RF": "| SAA v2 | RF, temporal |",
             "v2_HGB": "| SAA v2 | Hist. GB, temporal |", "v2_MLP": "| SAA v2 | Windowed MLP |"}
FAMILY_ROWS = {"A": "A: raw, same model", "B": "B: raw RF", "C": "C: LSTM", "D": "D: v2, same type"}


def test_readme_carries_the_table_of_experiment_3():
    table = exp3_csv("intervals").set_index(["key", "metric"])
    for key, start in MAIN_ROWS.items():
        cells = []
        for metric, digits, ends in (("test_rmse", 2, 1), ("nasa_score", 1, 0), ("low_rul_rmse", 2, 1)):
            r = table.loc[(key, metric)]
            cells.append(f"{r['value']:.{digits}f} [{r['bca_95_low']:.{ends}f}, {r['bca_95_high']:.{ends}f}]")
        assert f"{start} {' | '.join(cells)} | {table.loc[(key, 'test_rmse_capped'), 'value']:.2f} |" in README


def test_readme_carries_every_verdict_with_its_difference_and_interval():
    table = families()
    for family, name in FAMILY_ROWS.items():
        for model in ("LR", "RF", "GB"):
            cells = []
            for metric, digits in (("test_rmse", 2), ("nasa_score", 0), ("low_rul_rmse", 2)):
                r = table.loc[(family, f"{model}_headline", metric)]
                lower = " (LSTM lower)" if r["verdict"] != "not separated" and r["difference"] > 0 else ""
                cells.append(f"{r['difference']:+.{digits}f} [{r['bca_98.33_low']:+.{digits}f}, "
                             f"{r['bca_98.33_high']:+.{digits}f}] {r['verdict']}{lower}")
            assert f"| {name} | {model} | {' | '.join(cells)} |" in README


def test_readme_main_results_match_the_verdicts():
    flat = README.replace("\n  ", " ").replace("\n", " ")
    d = families()
    verdict = {k: r["verdict"] for k, r in d.iterrows() if isinstance(r["verdict"], str)}
    metrics = ("test_rmse", "nasa_score", "low_rul_rmse")
    v = exp3_csv("intervals").set_index(["key", "metric"])["value"]
    assert all(verdict[("A", f"{m}_headline", k)] == "separated" for m in ("LR", "RF", "GB") for k in metrics)
    assert all(d.loc[("A", f"{m}_headline", k), "difference"] < 0 for m in ("LR", "RF", "GB") for k in metrics)
    assert "Engineered features have a lower error than raw features: separated for all three models" in flat
    for m in ("LR", "RF", "GB"):
        assert f"{v[f'{m}_raw', 'test_rmse']:.2f} to {v[f'{m}_headline', 'test_rmse']:.2f} ({m})" in flat
    assert all(verdict[("B", f"{m}_headline", k)] == "separated" for m in ("RF", "GB") for k in metrics)
    assert all(verdict[("B", "LR_headline", k)] != "separated" for k in metrics)
    in_favour = [(m, k) for m in ("LR", "RF", "GB") for k in metrics
                 if verdict[("C", f"{m}_headline", k)] == "separated" and d.loc[("C", f"{m}_headline", k), "difference"] < 0]
    assert in_favour == [] and "no headline is separated in its favor" in flat
    assert [verdict[("C", "GB_headline", k)] for k in metrics] == ["suggestive", "suggestive", "not separated"]
    assert {verdict[("C", "RF_headline", k)] for k in metrics} == {"not separated"}
    assert [verdict[("C", "LR_headline", k)] for k in metrics] == ["not separated", "not separated", "separated"]
    assert d.loc[("C", "LR_headline", "low_rul_rmse"), "difference"] > 0
    assert f"separated ({v['LSTM', 'low_rul_rmse']:.2f} against {v['LR_headline', 'low_rul_rmse']:.2f})" in flat
    assert {verdict[("D", f"{m}_headline", k)] for m in ("RF", "GB") for k in metrics} == {"not separated"}
    assert {verdict[("D", "LR_headline", k)] for k in metrics} == {"separated"}
    for m, ref in (("RF", "v2_RF"), ("GB", "v2_HGB"), ("LR", "v2_LR")):
        pair = f"({v[f'{m}_headline', 'test_rmse']:.2f} against {v[ref, 'test_rmse']:.2f})"
        assert pair in flat
    by_seed = exp3_csv("verdicts_by_seed")
    part = by_seed[(by_seed["A"] == "RF_headline") & (by_seed["B"] == "LSTM") & (by_seed["metric"] == "test_rmse")]
    assert part["verdict"].value_counts().to_dict() == {"suggestive": 4, "not separated": 1}
    assert abs(part["percentile_95_high"]).max() < 0.02
    mixed = by_seed.groupby(["A", "B", "metric"])["verdict"].nunique()
    assert mixed[mixed > 1].index.tolist() == [("RF_headline", "LSTM", "test_rmse")]


def test_readme_statements_of_experiment_3_match_the_tables():
    flat = README.replace("\n  ", " ").replace("\n", " ")
    d = exp3_csv("differences").set_index(["family", "A", "B", "metric"])
    pair = d.loc[("exploratory", "RF_headline", "GB_headline", "test_rmse")]
    assert flat.count(f"{pair['difference']:.2f}") and f"from {pair['bca_95_low']:.2f} to {pair['bca_95_high']:+.2f}" in flat
    assert f"95% interval {pair['bca_95_low']:.2f} to {pair['bca_95_high']:+.2f}" in flat
    excludes = {m: not (d.loc[("exploratory", f"{m}_cycle", f"{m}_all", "test_rmse"), "bca_95_low"] < 0
                        < d.loc[("exploratory", f"{m}_cycle", f"{m}_all", "test_rmse"), "bca_95_high"]) for m in ("LR", "RF", "GB")}
    assert excludes == {"LR": True, "RF": False, "GB": True}
    for m, text in (("LR", "LR ({:+.2f}, error higher"), ("GB", "GB ({:+.2f}, lower"), ("RF", "RF ({:+.2f})")):
        assert text.format(d.loc[("exploratory", f"{m}_cycle", f"{m}_all", "test_rmse"), "difference"]) in flat

    gain = exp3_csv("gain_by_zone").query("model == 'Random Forest'").set_index("zone")
    share = gain["share_of_reduction"]
    assert (f"RUL < 50 carry {share['RUL < 50']:.0%} of the reduction in squared error, 50 to 125 carry "
            f"{share['50 to 125']:.0%}, above 125 {share['RUL > 125']:.0%}") in flat
    low = gain.loc["RUL < 50"]
    assert (f"bias falls from {low['raw_bias']:+.1f} to {low['headline_bias']:+.1f} cycles, and the RMSE from "
            f"{low['raw_rmse']:.2f} to {low['headline_rmse']:.2f}") in flat
    by_engine = exp3_csv("gain_by_engine").set_index("model")
    rf = by_engine.loc["Random Forest"]
    assert (f"raw RF on {rf['engines_with_smaller_error']:.0f} of 100 engines (LR "
            f"{by_engine.loc['Linear Regression', 'engines_with_smaller_error']:.0f}, GB "
            f"{by_engine.loc['Gradient Boosting', 'engines_with_smaller_error']:.0f})") in flat
    assert (f"The {rf['raw_errors_over_30']:.0f} engines whose raw RF error is above 30 cycles carry "
            f"{rf['share_from_raw_errors_over_30']:.0%} of the reduction. Errors above 30 fall from "
            f"{rf['raw_errors_over_30']:.0f} to {rf['headline_errors_over_30']:.0f}.") in flat

    worst = exp3_csv("worst_engines")
    share = worst.groupby("key")["share_of_score"].sum()
    assert (f"{share['RF_raw']:.0%} of the NASA score of raw RF, {share['RF_headline']:.0%} of the RF headline, "
            f"{share['GB_headline']:.0%} of the GB headline and {share['LSTM']:.0%} of the LSTM") in flat
    counts = worst[worst["key"] != "v2_LSTM"].groupby("unit")["key"].nunique()
    assert counts[counts == counts.max()].index.tolist() == [15, 67]
    assert f"five worst of {counts.max()} of the {worst['key'].nunique() - 1} models" in flat

    bridge = exp3_csv("cv_to_test").set_index("key")
    rf = bridge.loc["RF_headline"]
    assert (f"every cycle ({rf['cv_rmse']:.2f}), one random cycle per engine ({rf['cv_testlike_rmse']:.2f}), the test engines "
            f"({rf['test_rmse_capped']:.2f}), and the uncapped target ({rf['test_rmse']:.2f})") in flat
    raised = (bridge[[c for c in bridge if c.startswith("step_")]] > 0).sum().tolist()
    assert raised == [12, 4, 12] and "raise the RMSE in all 12 configurations, the middle one in 4 of them" in flat

    cap = exp3_csv("cap").set_index("key")
    assert f"has RMSE {cap.loc['perfect capped predictor', 'test_rmse']:.2f} on the uncapped RUL" in flat
    above = cap["share_of_squared_error_above_cap"]
    assert (f"carry {above['RF_headline']:.0%} of the squared error of the RF headline and {above['GB_headline']:.0%} of the "
            "GB headline") in flat

    largest = exp3_csv("largest_errors").query("rank == 1").set_index(["model", "side"])
    rf, gb = (largest.loc[(m, "late")] for m in ("Random Forest", "Gradient Boosting"))
    assert rf["unit"] == gb["unit"] == 67
    assert (f"RF ({rf['error']:+.1f}) and GB ({gb['error']:+.1f}) is engine 67 (true RUL {rf['RUL']:.0f}, "
            f"{rf['history_cycles']:.0f} cycles of history)") in flat
    early = largest.xs("early", level="side")
    assert early["unit"].tolist() == [12] * 3
    assert f"engine 12 (true RUL {early['RUL'].iloc[0]}, {early['history_cycles'].iloc[0]} cycles)" in flat

    part = exp3_csv("partial_windows").query("role == 'headline' and window_N == 60").set_index(["model", "history"])
    few, many = ((part.xs(h, level="history")) for h in ("fewer than 60 cycles", "60 cycles or more"))
    rf, gb = "Random Forest", "Gradient Boosting"
    assert (f"{few.loc[rf, 'engines']} test engines have fewer than 60 cycles, so a partly filled window. Their RMSE is "
            f"{few.loc[rf, 'rmse']:.2f} (RF headline) and {few.loc[gb, 'rmse']:.2f} (GB headline), against "
            f"{many.loc[rf, 'rmse']:.2f} and {many.loc[gb, 'rmse']:.2f} for the other {many.loc[rf, 'engines']}") in flat
    assert (f"mean RUL is {few.loc[rf, 'mean_RUL']:.0f} against {many.loc[rf, 'mean_RUL']:.0f}, and their smallest is "
            f"{few.loc[rf, 'min_RUL']}") in flat


def test_readme_claims_no_superiority_without_a_verdict_of_separated():
    """Words that rank models stay out of the main results and of Experiment 3."""
    part = README[README.index("### Main results"):README.index("### Experiment 1")]
    part += README[README.index("### Experiment 3"):README.index("## Metrics")]
    for word in ("beats", "beat ", "beaten", "outperform", "better", "best ", "state-of-the-art", "12.24"):
        assert word not in part
