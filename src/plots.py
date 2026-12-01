"""Figures. Each one is drawn from data or result files, saved as PNG (results/) and PDF (report/)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import evaluate
from data import RUL_CAP, SENSORS
from results_io import REPORT_FIGURES, RESULTS_FIGURES

# Symbol and unit of each sensor, Saxena et al. (2008), Table 2.
SENSOR_INFO = {
    "s1": ("T2", "°R"), "s2": ("T24", "°R"), "s3": ("T30", "°R"), "s4": ("T50", "°R"), "s5": ("P2", "psia"),
    "s6": ("P15", "psia"), "s7": ("P30", "psia"), "s8": ("Nf", "rpm"), "s9": ("Nc", "rpm"), "s10": ("epr", "-"),
    "s11": ("Ps30", "psia"), "s12": ("phi", "pps/psi"), "s13": ("NRf", "rpm"), "s14": ("NRc", "rpm"),
    "s15": ("BPR", "-"), "s16": ("farB", "-"), "s17": ("htBleed", "-"), "s18": ("Nf_dmd", "rpm"),
    "s19": ("PCNfR_dmd", "rpm"), "s20": ("W31", "lbm/s"), "s21": ("W32", "lbm/s"),
}
TRAJECTORY_SENSORS = ("s11", "s4", "s9", "s12")

INK, MUTED, GRID = "#191919", "#666666", "#e2e2e2"
# Colour-blind safe in this order. Line style repeats the identity, so colour is never the only cue.
SERIES = [("#257de0", "-"), ("#f47230", "--"), ("#00b894", "-.")]
COLUMN_WIDTH = 3.5  # inches, one IEEE column
STYLE = {
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42,
}


def save(fig, name):
    """Write both formats without timestamps, so identical runs give identical files."""
    for folder, suffix, options in ((RESULTS_FIGURES, ".png", {"dpi": 200}),
                                    (REPORT_FIGURES, ".pdf", {"metadata": {"CreationDate": None}})):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / (name + suffix), bbox_inches="tight", pad_inches=0.02, **options)


def feature_label(feature):
    return f"{feature} ({SENSOR_INFO[feature][0]})" if feature in SENSORS else feature


def axis_label(sensor):
    symbol, unit = SENSOR_INFO[sensor]
    return symbol if unit == "-" else f"{symbol} ({unit})"


def pick_engines(train):
    """Shortest, median and longest life, so the examples are chosen by rule. Ties go to the lower id."""
    life = train.groupby("unit")["cycle"].max().sort_values(kind="stable")
    middle = (life - life.median()).abs().sort_values(kind="stable").index[0]
    return {"shortest life": life.index[0], "median life": middle, "longest life": life.index[-1]}


def plot_trajectories(train, sensors=TRAJECTORY_SENSORS):
    """Raw sensor readings against RUL for three training engines. Time runs left to right, towards failure."""
    life = train.groupby("unit")["cycle"].max()
    engines = pick_engines(train)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(COLUMN_WIDTH, 3.1), sharex=True, layout="constrained")
        for ax, sensor in zip(axes.flat, sensors):
            for (colour, dash), (label, unit) in zip(SERIES, engines.items()):
                part = train[train["unit"] == unit].sort_values("cycle")
                ax.plot(part["RUL"], part[sensor], color=colour, linestyle=dash, linewidth=0.8,
                        label=f"engine {unit} ({label}, {life[unit]} cycles)")
            ax.axvline(RUL_CAP, color=MUTED, linewidth=0.8)
            ax.set_ylabel(axis_label(sensor))
            ax.set_title(feature_label(sensor), loc="left")
        axes.flat[0].invert_xaxis()
        axes.flat[0].set_xticks([300, 200, 100, 0])
        axes.flat[0].text(RUL_CAP + 4, 0.97, f"RUL cap = {RUL_CAP}", fontsize=6.5, color=MUTED, ha="right", va="top",
                          transform=axes.flat[0].get_xaxis_transform())
        for ax in axes[1]:
            ax.set_xlabel("RUL (cycles)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", frameon=False, handlelength=2.6, borderaxespad=0.1)
    return fig


def plot_importance(table):
    """Impurity and permutation importance of the same forest, in one shared feature order."""
    ordered = table.sort_values("impurity", ascending=True, kind="stable")
    y = range(len(ordered))
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 3.4), sharey=True, layout="constrained")
        left.barh(y, ordered["impurity"], height=0.62, color=SERIES[0][0])
        right.barh(y, ordered["permutation_mean"], height=0.62, color=SERIES[0][0],
                   xerr=ordered["permutation_sd"], error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": MUTED})
        for ax, values, errors in ((left, ordered["impurity"], 0 * ordered["permutation_sd"]),
                                   (right, ordered["permutation_mean"], ordered["permutation_sd"])):
            for pos, (value, err) in enumerate(zip(values, errors)):
                if value > 0.12 * values.max():
                    ax.text(value + err + 0.02 * values.max(), pos, f"{value:.2f}", va="center", fontsize=6.5)
            ax.set_xlim(0, values.max() * 1.3)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
        left.set_yticks(list(y), [feature_label(f) for f in ordered["feature"]])
        left.set_title("Impurity", loc="left")
        right.set_title("Permutation", loc="left")
        left.set_xlabel("share of total\n(80 fitting engines)")
        right.set_xlabel("RMSE increase (cycles)\n(20 validation engines)")
    return fig


def make_experiment1_figures(train, importance):
    """Draw and save both figures. `importance` is results/exp1_feature_importance.csv."""
    figures = {"exp1_sensor_trajectories": plot_trajectories(train),
               "exp1_feature_importance": plot_importance(importance)}
    for name, fig in figures.items():
        save(fig, name)
    return figures
