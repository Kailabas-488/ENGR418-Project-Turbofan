import pytest

from models import MODEL_NAMES, make_model


def test_three_baselines_with_reported_parameters():
    assert list(MODEL_NAMES) == ["LR", "RF", "GB"]
    rf, gb = make_model("RF").get_params(), make_model("GB").get_params()
    assert (rf["n_estimators"], rf["max_depth"], rf["min_samples_leaf"], rf["random_state"]) == (300, 10, 5, 42)
    assert (gb["n_estimators"], gb["max_depth"], gb["learning_rate"], gb["random_state"]) == (300, 3, 0.05, 42)


@pytest.mark.parametrize("key", ["RF", "GB"])
def test_seed_reaches_the_model(key):
    assert make_model(key, seed=7).get_params()["random_state"] == 7
