"""The paired bootstrap, on made-up engines where the answer is known."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import evaluate
import exp3_bootstrap as boot
import exp3_comparisons as comp
from metrics import nasa_penalties, nasa_score


@pytest.fixture(scope="module")
def engines():
    """100 engines, three models: noisy, noisier, and a copy of the first."""
    random = np.random.default_rng(0)
    truth = pd.Series(random.integers(7, 146, 100), index=pd.RangeIndex(1, 101, name="unit"), name="RUL")
    first = truth + random.normal(2, 12, 100)
    return truth, pd.DataFrame({"a": first, "b": truth + random.normal(2, 20, 100), "copy": first})


@pytest.fixture(scope="module")
def result(engines):
    return boot.Bootstrap(*engines, seed=42, resamples=20_000)


def every_interval(result, a, b=None):
    return {(m, *k): v for m in comp.METRICS for k, v in result.intervals(m, a, b)[1].items()}


def test_the_observed_values_are_the_project_metrics(engines, result):
    truth, predictions = engines
    for key in predictions:
        expected = evaluate.score_test(evaluate.join_truth(predictions[key], truth))
        for metric in comp.METRICS:
            assert result.intervals(metric, key)[0] == pytest.approx(expected[metric], rel=1e-12)


def test_penalties_add_up_to_the_score():
    true, pred = np.array([10.0, 60, 130]), np.array([20.0, 50, 130])
    assert nasa_penalties(y_true=true, y_pred=pred) == pytest.approx([np.e - 1, np.exp(10 / 13) - 1, 0])
    assert nasa_score(y_true=true, y_pred=pred) == pytest.approx(nasa_penalties(y_true=true, y_pred=pred).sum())


def test_identical_predictions_give_exactly_zero(result):
    for metric in comp.METRICS:
        observed, found = result.intervals(metric, "a", "copy")
        assert observed == 0 and all(interval == (0.0, 0.0) for interval in found.values())


def test_the_order_of_the_engines_does_not_matter(engines, result):
    truth, predictions = engines
    order = np.random.default_rng(1).permutation(truth.index)
    other = boot.Bootstrap(truth.loc[order], predictions.loc[order[::-1]], seed=42, resamples=20_000)
    assert every_interval(other, "a", "b") == every_interval(result, "a", "b")


def test_missing_or_repeated_engines_are_refused(engines):
    truth, predictions = engines
    with pytest.raises(ValueError, match="same engines"):
        boot.Bootstrap(truth, predictions.iloc[:-1], seed=1, resamples=10)
    twice = pd.concat([truth, truth.iloc[:1]])
    with pytest.raises(ValueError, match="same engines"):
        boot.Bootstrap(twice, pd.concat([predictions, predictions.iloc[:1]]), seed=1, resamples=10)


def test_a_constant_shift_is_found_exactly(engines):
    truth, _ = engines
    result = boot.Bootstrap(truth, pd.DataFrame({"five": truth + 5.0, "two": truth + 2.0}), seed=42, resamples=2_000)
    observed, found = result.intervals("test_rmse", "five", "two")
    assert observed == pytest.approx(3) and all(i == pytest.approx((3, 3)) for i in found.values())
    observed, found = result.intervals("nasa_score", "five", "two")
    assert observed == pytest.approx(100 * (np.exp(0.5) - np.exp(0.2)))
    assert found["percentile", "95"] == pytest.approx((observed, observed))


def test_a_known_difference_in_noise_is_inside_the_interval_and_zero_is_not():
    random = np.random.default_rng(5)
    truth = pd.Series(random.integers(7, 146, 2_000).astype(float), name="RUL")
    predictions = pd.DataFrame({"a": truth + random.normal(0, 12, 2_000), "b": truth + random.normal(0, 18, 2_000)})
    _, found = boot.Bootstrap(truth, predictions, seed=42, resamples=4_000, metrics=["test_rmse"]).intervals(
        "test_rmse", "a", "b")
    for low, high in found.values():
        assert low < -6 < high < 0


def test_swapping_a_and_b_mirrors_the_interval(result):
    forward, backward = every_interval(result, "a", "b"), every_interval(result, "b", "a")
    for key, (low, high) in forward.items():
        assert backward[key] == pytest.approx((-high, -low), abs=1e-9)
        if key[1] == "percentile":
            assert low < high


def test_the_strict_interval_contains_the_wide_one(result):
    found = every_interval(result, "a", "b")
    for metric in comp.METRICS:
        for method in ("percentile", "bca"):
            wide, strict = found[metric, method, "95"], found[metric, method, "98.33"]
            assert strict[0] < wide[0] < wide[1] < strict[1]


def test_low_rul_resamples_the_30_engines_strictly_below_50():
    truth = pd.Series([49] * 30 + [50] * 3 + [90] * 67, index=pd.RangeIndex(1, 101, name="unit"))
    pred = truth + np.where(truth < 50, 3.0, 1000.0)
    result = boot.Bootstrap(truth, pd.DataFrame({"a": pred}), seed=42, resamples=500)
    observed, found = result.intervals("low_rul_rmse", "a")
    assert observed == pytest.approx(3) and found["percentile", "95"] == pytest.approx((3, 3))
    assert result.jackknife["low_rul_rmse"].shape == (30, 1) and result.jackknife["test_rmse"].shape == (100, 1)


def test_every_resample_draws_as_many_engines_as_there_are():
    counts = np.concatenate(list(boot.resample_counts(30, 25_000, seed=42)))
    assert counts.shape == (25_000, 30) and (counts.sum(axis=1) == 30).all()
    assert counts.mean() == pytest.approx(1, abs=0.01) and counts.var() == pytest.approx(29 / 30, abs=0.02)


def test_same_seed_same_intervals_other_seed_other_resamples(engines, result):
    again = boot.Bootstrap(*engines, seed=42, resamples=20_000)
    assert every_interval(again, "a", "b") == every_interval(result, "a", "b")
    other = boot.Bootstrap(*engines, seed=43, resamples=20_000)
    assert every_interval(other, "a", "b") != every_interval(result, "a", "b")


# --- against scipy ---

def rmse_difference(true, a, b, axis=-1):
    return np.sqrt(np.mean((a - true) ** 2, axis=axis)) - np.sqrt(np.mean((b - true) ** 2, axis=axis))


def scipy_bootstrap(engines, level, resamples):
    truth, predictions = engines
    data = (truth.to_numpy(float), predictions["a"].to_numpy(), predictions["b"].to_numpy())
    return stats.bootstrap(data, rmse_difference, paired=True, vectorized=True, n_resamples=resamples, batch=1_000,
                           confidence_level=level, method="BCa", rng=np.random.default_rng(9))


@pytest.mark.parametrize("level", comp.LEVELS.values())
def test_bca_equals_scipy_on_the_same_resamples(engines, result, level):
    theirs = scipy_bootstrap(engines, level, 5_000)
    observed, _, jackknife = result._columns("test_rmse", "a", "b")
    ours = boot.bca_interval(theirs.bootstrap_distribution, observed[0], jackknife, level)
    assert ours == pytest.approx(tuple(theirs.confidence_interval), abs=1e-9)


def test_bca_agrees_with_scipy_on_its_own_resamples(engines, result):
    theirs = scipy_bootstrap(engines, 0.95, 20_000)
    ours = result.intervals("test_rmse", "a", "b")[1]["bca", "95"]
    assert ours == pytest.approx(tuple(theirs.confidence_interval), abs=0.1)
