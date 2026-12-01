"""Rolling features: correct values, and nothing from the future, from another engine or from the test truth."""
import numpy as np
import pandas as pd
import pytest

from data import last_cycle_rows
from features import KEPT_SENSORS, OP_SETTINGS, RAW_FEATURES, STATISTICS, add_rolling, feature_columns

ROLLED = feature_columns(STATISTICS)[len(RAW_FEATURES):]
DIAGNOSTIC = feature_columns(("level", "drift"))[len(RAW_FEATURES):]


@pytest.fixture(scope="module")
def few(train):
    return train[train["unit"].isin([1, 2, 39])].reset_index(drop=True)


def brute_force(engine, n):
    """One cycle and one sensor at a time, with numpy's own mean, std and straight-line fit."""
    out = []
    for i in range(len(engine)):
        window = engine.iloc[max(0, i - n + 1):i + 1]
        row = {}
        for s in KEPT_SENSORS:
            x, y = window["cycle"].to_numpy(float), window[s].to_numpy(float)
            row[f"{s}_mean"] = y.mean()
            row[f"{s}_std"] = np.sqrt(((y - y.mean()) ** 2).mean())
            row[f"{s}_slope"] = np.polyfit(x - x.mean(), y - y.mean(), 1)[0] if len(x) > 1 else 0.0
        out.append(row)
    return pd.DataFrame(out, index=engine.index)


@pytest.mark.parametrize("n", [1, 2, 5, 30, 100])
def test_values_match_a_brute_force_calculation(few, n):
    engine = few[few["unit"] == 39]
    expected, got = brute_force(engine, n), add_rolling(engine, n)
    for column in ROLLED:
        assert np.allclose(got[column], expected[column], rtol=1e-9, atol=1e-9), column


def test_hand_calculated_window():
    frame = pd.DataFrame({"unit": 1, "cycle": [1, 2, 3, 4], **{s: [1.0, 3.0, 2.0, 6.0] for s in KEPT_SENSORS}})
    got = add_rolling(frame, 3)
    assert got["s2_mean"].tolist() == pytest.approx([1, 2, 2, 11 / 3])
    assert got["s2_std"].tolist() == pytest.approx([0, 1, np.sqrt(2 / 3), np.sqrt(26 / 9)])
    assert got["s2_slope"].tolist() == pytest.approx([0, 2, 0.5, 1.5])


def test_one_cycle_gives_zero_std_and_slope_and_the_reading_itself(few):
    first = add_rolling(few, 30)
    first = first[first["cycle"] == 1]
    assert len(first) == 3
    assert (first[[c for c in ROLLED if not c.endswith("_mean")]] == 0).all().all()
    for s in KEPT_SENSORS:
        assert (first[f"{s}_mean"] == first[s]).all()


def test_a_constant_reading_gives_exactly_zero_std_and_slope():
    """Rounding noise here would differ with the window length, and so reveal the engine's age."""
    frame = pd.DataFrame({"unit": 1, "cycle": range(1, 61), **{s: 21.61 for s in KEPT_SENSORS}})
    got = add_rolling(frame, 30)
    assert (got["s6_std"] == 0).all() and (got["s6_slope"] == 0).all() and (got["s6_mean"] == 21.61).all()


@pytest.mark.parametrize("n", [5, 30])
def test_later_cycles_never_change_earlier_rows(few, n):
    full = add_rolling(few, n, diagnostics=True)
    for stop in (1, 2, n, n + 1, 100):
        cut = add_rolling(few[few["cycle"] <= stop], n, diagnostics=True)
        pd.testing.assert_frame_equal(cut, full[full["cycle"] <= stop], check_exact=True)


def test_nothing_crosses_engines(few):
    together = add_rolling(few, 30)
    poisoned = few.copy()
    poisoned.loc[poisoned["unit"] != 2, KEPT_SENSORS] += 1e6
    for other in (add_rolling(few[few["unit"] == 2], 30), add_rolling(poisoned, 30)):
        pd.testing.assert_frame_equal(other[other["unit"] == 2], together[together["unit"] == 2], check_exact=True)


def test_row_order_does_not_matter(few):
    ordered = add_rolling(few, 30, diagnostics=True)
    shuffled = few.sample(frac=1, random_state=0)
    got = add_rolling(shuffled, 30, diagnostics=True)
    assert got.index.equals(shuffled.index)     # returned in the order it came in
    pd.testing.assert_frame_equal(got.sort_index(), ordered, check_exact=True)


def test_test_row_equals_the_one_from_the_full_history(test_cycles):
    """The last row of each engine carries its whole history, and cutting the history first would change it."""
    last = last_cycle_rows(add_rolling(test_cycles, 30))
    assert len(last) == 100
    for unit in (1, 49, 100):
        alone = add_rolling(test_cycles[test_cycles["unit"] == unit], 30).iloc[-1]
        assert alone[ROLLED].tolist() == last.loc[unit, ROLLED].tolist()
    too_early = add_rolling(last_cycle_rows(test_cycles).reset_index(), 30)
    assert (too_early["s11_std"] == 0).all() and (last["s11_std"] > 0).all()


def test_input_is_not_modified_and_raw_columns_are_kept(few):
    before = few.copy()
    out = add_rolling(few, 30)
    pd.testing.assert_frame_equal(few, before)
    pd.testing.assert_frame_equal(out[list(few.columns)], before)


def test_column_order_is_raw_then_means_then_stds_then_slopes(few):
    columns = feature_columns(STATISTICS)
    assert columns == (OP_SETTINGS + KEPT_SENSORS + [f"{s}_mean" for s in KEPT_SENSORS]
                       + [f"{s}_std" for s in KEPT_SENSORS] + [f"{s}_slope" for s in KEPT_SENSORS])
    assert len(columns) == 63 and columns[:18] == RAW_FEATURES
    assert feature_columns(("slope", "mean")) == feature_columns(("mean", "slope"))     # order of asking is irrelevant
    assert feature_columns(STATISTICS, cycle=True) == columns + ["cycle"]
    assert feature_columns() == RAW_FEATURES
    assert set(columns) <= set(add_rolling(few, 5).columns)


def test_no_feature_is_an_id_a_label_or_the_age_unless_asked():
    assert not {"unit", "cycle", "RUL", "RUL_capped"} & set(feature_columns(STATISTICS))


def test_rolling_statistics_never_see_the_label(few):
    relabelled = few.assign(RUL=0, RUL_capped=0)
    assert add_rolling(few, 30)[ROLLED].equals(add_rolling(relabelled, 30)[ROLLED])


@pytest.mark.parametrize("bad", [lambda f: pd.concat([f, f.iloc[:1]]), lambda f: f.drop(index=5)])
def test_duplicate_or_missing_cycles_are_refused(few, bad):
    with pytest.raises(ValueError):
        add_rolling(bad(few), 5)


def test_bad_requests_are_refused(few):
    with pytest.raises(ValueError):
        add_rolling(few, 0)
    with pytest.raises(ValueError):
        feature_columns(("median",))


# --- the diagnostic blocks ---

def test_level_and_drift_add_up_to_the_mean(few):
    out = add_rolling(few, 30, diagnostics=True)
    for s in KEPT_SENSORS:
        assert np.allclose(out[f"{s}_level"] + out[f"{s}_drift"], out[f"{s}_mean"], atol=1e-9)


def test_level_is_constant_once_the_first_window_is_full(few):
    out = add_rolling(few, 30, diagnostics=True)
    later = out[out["cycle"] >= 30].groupby("unit")[[c for c in DIAGNOSTIC if c.endswith("_level")]]
    assert (later.nunique() == 1).all().all()
    first30 = few[(few["unit"] == 39) & (few["cycle"] <= 30)]["s11"].mean()
    assert out.loc[(out["unit"] == 39) & (out["cycle"] == 100), "s11_level"].iloc[0] == pytest.approx(first30)


def test_identity_is_constant_within_an_engine_and_differs_between_engines(few):
    out = add_rolling(few, 30, diagnostics=True).groupby("unit")["s11_identity"]
    assert (out.nunique() == 1).all() and out.first().nunique() == 3
