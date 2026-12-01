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
