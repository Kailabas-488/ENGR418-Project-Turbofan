import numpy as np

import data
from features import CONSTANT_SENSORS, RAW_FEATURES


# --- RUL labels ---

def test_rul_counts_down_to_zero_per_engine_even_when_rows_are_shuffled(toy):
    labelled = data.add_train_rul(toy)
    assert labelled["RUL"].tolist() == [0, 0, 2, 1, 1]


def test_rul_cap_changes_only_values_above_the_cap(toy):
    labelled = data.add_train_rul(toy, cap=1)
    assert labelled["RUL_capped"].tolist() == [0, 0, 1, 1, 1]


def test_labels_do_not_modify_the_input(toy):
    data.add_train_rul(toy)
    assert list(toy.columns) == ["unit", "cycle"]


def test_real_training_labels(train):
    assert train["unit"].nunique() == 100 and len(train) == 20631
    by_engine = train.sort_values(["unit", "cycle"]).groupby("unit")
    life = by_engine["cycle"].max()
    assert (by_engine["RUL"].last() == 0).all()
    assert (by_engine["RUL"].first() == life - 1).all()
    assert (by_engine["RUL"].diff().dropna() == -1).all()
    assert train["RUL_capped"].max() == 125
    below = train["RUL"] <= 125
    assert (train.loc[below, "RUL_capped"] == train.loc[below, "RUL"]).all()
    assert (train.loc[~below, "RUL_capped"] == 125).all()


# --- feature list ---

def test_feature_list_is_the_baseline_list():
    assert RAW_FEATURES == ["op1", "op2", "op3", "s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11", "s12",
                            "s13", "s14", "s15", "s17", "s20", "s21"]


def test_features_contain_no_id_age_or_label():
    assert not {"unit", "cycle", "RUL", "RUL_capped"} & set(RAW_FEATURES)


def test_dropped_sensors_are_exactly_the_constant_ones(train):
    constant = [s for s in data.SENSORS if train[s].nunique() == 1]
    assert constant == CONSTANT_SENSORS


# --- one test row per engine, truth attached by id ---

def test_last_cycle_rows_keeps_the_highest_cycle_even_when_rows_are_shuffled(toy):
    last = data.last_cycle_rows(toy)
    assert last["cycle"].to_dict() == {1: 3, 2: 2}


def test_one_row_per_real_test_engine(test_cycles):
    last = data.last_cycle_rows(test_cycles)
    assert last.index.is_unique and set(last.index) == set(range(1, 101))
    assert (last["cycle"] == test_cycles.groupby("unit")["cycle"].max()).all()


def test_last_cycle_rows_do_not_depend_on_row_order(test_cycles):
    shuffled = test_cycles.sample(frac=1, random_state=0)
    assert data.last_cycle_rows(shuffled).sort_index().equals(data.last_cycle_rows(test_cycles).sort_index())


def test_truth_is_indexed_by_engine_id(truth):
    assert truth.index.tolist() == list(range(1, 101))
    raw = np.loadtxt(data.RAW / "RUL_FD001.txt")
    assert truth.loc[1] == raw[0] and truth.loc[100] == raw[-1]
    assert (truth < 50).sum() == 30 and (truth > 125).sum() == 11


def test_test_cycles_carry_no_truth(test_cycles):
    assert "RUL" not in test_cycles.columns
