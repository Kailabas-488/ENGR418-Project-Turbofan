import pandas as pd

import plots
from features import RAW_FEATURES


def test_importance_bars_sit_beside_their_own_labels():
    table = pd.DataFrame({"feature": RAW_FEATURES, "impurity": range(18), "permutation_mean": range(18, 0, -1),
                          "permutation_sd": 0.1})
    fig = plots.plot_importance(table)
    left, right = fig.axes
    labels = [t.get_text() for t in left.get_yticklabels()]
    for feature, impurity, permutation in zip(table["feature"], table["impurity"], table["permutation_mean"]):
        position = labels.index(plots.feature_label(feature))
        assert left.patches[position].get_width() == impurity
        assert right.patches[position].get_width() == permutation


def test_trajectories_plot_the_named_engine_and_sensor(train):
    fig = plots.plot_trajectories(train)
    engines = list(plots.pick_engines(train).values())
    for ax, sensor in zip(fig.axes, plots.TRAJECTORY_SENSORS):
        assert ax.get_title(loc="left").startswith(f"{sensor} ")
        lines = [line for line in ax.lines if line.get_label().startswith("engine")]
        assert [line.get_label().split()[1] for line in lines] == [str(e) for e in engines]
        for line, engine in zip(lines, engines):
            part = train[train["unit"] == engine].sort_values("cycle")
            assert line.get_ydata().tolist() == part[sensor].tolist()


def test_example_engines_are_chosen_by_life(train):
    life = train.groupby("unit")["cycle"].max()
    chosen = plots.pick_engines(train)
    assert life[chosen["shortest life"]] == life.min() and life[chosen["longest life"]] == life.max()


def test_every_sensor_has_a_symbol_and_unit():
    from data import SENSORS
    assert set(plots.SENSOR_INFO) == set(SENSORS)
