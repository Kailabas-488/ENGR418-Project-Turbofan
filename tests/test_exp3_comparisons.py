"""The declared comparisons and the verdict rule."""
import pytest

import exp3_comparisons as comp
import exp3_predictions as preds


def intervals(p95=(-2, -1), b95=(-2, -1), p98=(-3, -0.5), b98=(-3, -0.5)):
    return {("percentile", "95"): p95, ("bca", "95"): b95, ("percentile", "98.33"): p98, ("bca", "98.33"): b98}


ACROSS = (-1.0, 0.5)


def test_the_families_have_three_comparisons_and_the_level_is_bonferroni_for_three():
    assert list(comp.FAMILIES) == ["A", "B", "C", "D"]
    for _, listed in comp.FAMILIES.values():
        assert [a for a, _ in listed] == ["LR_headline", "RF_headline", "GB_headline"]
    assert comp.LEVELS["98.33"] == pytest.approx(0.98333, abs=1e-5) and comp.LEVELS["95"] == pytest.approx(0.95)


def test_every_key_exists_and_no_comparison_is_listed_twice_except_rf_in_a_and_b():
    keys = {e.key for e in preds.entries()}
    listed = [p for _, part in comp.FAMILIES.values() for p in part] + [p for _, part in comp.EXPLORATORY for p in part]
    assert {k for pair in listed for k in pair} <= keys
    assert [p for p in set(listed) if listed.count(p) > 1] == [("RF_headline", "RF_raw")]
    assert len(listed) == 12 + 19 and len(comp.pairs()) == 30
    assert not any((b, a) in listed for a, b in listed) and "v2_LSTM" not in {k for pair in listed for k in pair}


def test_each_comparison_of_a_family_is_of_the_stated_kind():
    raw, rf, lstm, v2 = (part for _, part in comp.FAMILIES.values())
    assert all(a.split("_")[0] == b.split("_")[0] and b.endswith("_raw") for a, b in raw)
    assert {b for _, b in rf} == {"RF_raw"} and {b for _, b in lstm} == {"LSTM"}
    assert [b for _, b in v2] == ["v2_LR", "v2_RF", "v2_HGB"]


def test_both_methods_at_the_strict_level_are_needed_to_be_separated():
    assert comp.verdict(intervals()) == "separated"
    assert comp.verdict(intervals(p98=(0.5, 3), b98=(0.1, 3), p95=(1, 2), b95=(1, 2))) == "separated"
    assert comp.verdict(intervals(p98=ACROSS)) == "suggestive"
    assert comp.verdict(intervals(b98=ACROSS)) == "suggestive"


def test_both_methods_at_95_are_needed_to_be_suggestive():
    assert comp.verdict(intervals(p98=ACROSS, b98=ACROSS)) == "suggestive"
    assert comp.verdict(intervals(p98=ACROSS, b95=ACROSS)) == "not separated"
    assert comp.verdict(intervals(b98=ACROSS, p95=ACROSS)) == "not separated"
    assert comp.verdict(intervals(*[ACROSS] * 4)) == "not separated"


def test_an_end_at_zero_does_not_exclude_zero():
    assert comp.verdict(intervals(p98=(-1, 0.0))) == "suggestive"
    assert comp.verdict(intervals(*[(0.0, 1)] * 4)) == "not separated"


def test_the_weakest_verdict_counts():
    assert comp.weakest(["separated", "suggestive", "separated"]) == "suggestive"
    assert comp.weakest(["suggestive", "not separated"]) == "not separated"
    assert comp.weakest(["separated"] * 5) == "separated"
