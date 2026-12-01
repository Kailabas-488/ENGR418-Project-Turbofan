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
    cycle_text = (f"helped GB ({t[gb, 'all']:.2f} to {t[gb, 'with_cycle']:.2f}) and hurt LR ({t[lr, 'all']:.2f} to "
                  f"{t[lr, 'with_cycle']:.2f}) and RF ({t[rf, 'all']:.2f} to {t[rf, 'with_cycle']:.2f})")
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
