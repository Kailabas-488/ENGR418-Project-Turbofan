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


# --- Experiment 2 ---

# A model keeps its colour, line style and marker in every figure.
MODEL_STYLE = {"Linear Regression": ("LR", *SERIES[0], "o"), "Random Forest": ("RF", *SERIES[1], "s"),
               "Gradient Boosting": ("GB", *SERIES[2], "^")}
TOP_FEATURES = 15


def engineered_label(feature):
    """`s11_mean` becomes `s11 (Ps30), mean`. Raw readings and settings keep their label."""
    sensor, _, statistic = feature.partition("_")
    return f"{feature_label(sensor)}, {statistic}" if statistic else feature_label(feature)


def spread(values, gap):
    """Label heights: the given ones, pushed apart until neighbours stand at least `gap` from each other."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = list(values)
    for lower, upper in zip(order, order[1:]):
        out[upper] = max(out[upper], out[lower] + gap)
    return out


def plot_window_sweep(table):
    """CV RMSE against N, one line per model. The raw features stand at the left end of each line."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.6), layout="constrained")
        ends = []
        for name, (short, colour, dash, marker) in MODEL_STYLE.items():
            part = table[table["model"] == name].assign(N=lambda t: t["window_N"].fillna(0)).sort_values("N")
            ax.errorbar(part["N"], part["cv_rmse"], yerr=part["vs_best_n_se"], color=colour, linestyle=dash,
                        marker=marker, markersize=3.5, linewidth=1.2, elinewidth=0.8, capsize=1.5, label=short)
            chosen = part[part["chosen"] == True]  # noqa: E712  (empty for the raw row)
            ax.plot(chosen["N"], chosen["cv_rmse"], linestyle="none", marker="o", markersize=9, markerfacecolor="none",
                    markeredgecolor=INK, markeredgewidth=0.9)
            ends.append((short, part["N"].iloc[-1], part["cv_rmse"].iloc[-1]))
        for (short, x, _), y in zip(ends, spread([e[2] for e in ends], 0.7)):
            ax.annotate(short, (x, y), xytext=(7, 0), textcoords="offset points", va="center")
        ax.plot([], [], linestyle="none", marker="o", markersize=7, markerfacecolor="none", markeredgecolor=INK,
                label="chosen N")
        ax.set_xticks([0, 10, 20, 30, 40, 60, 80, 100], ["raw", "10", "20", "30", "40", "60", "80", "100"])
        ax.set_xlim(-4, 110)
        ax.set_xlabel("window length N (cycles)\nbars: ± SE of the paired difference from the best N")
        ax.set_ylabel("CV RMSE (cycles)")
        fig.legend(loc="outside upper center", ncols=4, frameon=False, handlelength=2.4, columnspacing=1.2)
    return fig


def plot_statistics_ablation(table):
    """Change in CV RMSE against the raw features, for every combination of statistics."""
    combinations = [f for f in dict.fromkeys(table["features"]) if f != "raw"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 3.0), layout="constrained")
        for i, (name, (short, colour, _, marker)) in enumerate(MODEL_STYLE.items()):
            part = table[table["model"] == name].set_index("features").loc[combinations]
            y = [len(combinations) - 1 - j + (1 - i) * 0.22 for j in range(len(combinations))]
            n = int(part["window_N"].iloc[0])
            ax.errorbar(part["vs_raw"], y, xerr=part["vs_raw_se"], color=colour, linestyle="none", marker=marker,
                        markersize=4, elinewidth=0.9, capsize=1.5, label=f"{short} (N = {n})")
        ax.axvline(0, color=MUTED, linewidth=0.9)
        ax.set_yticks(range(len(combinations)), [f.replace("raw + ", "") for f in reversed(combinations)])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("CV RMSE minus raw features (cycles)\nmean ± SE of 5 paired folds, left of 0 is better")
        fig.legend(loc="outside upper center", ncols=3, frameon=False, handletextpad=0.2, columnspacing=1.2)
    return fig


def plot_engineered_importance(table, model="Random Forest", top=TOP_FEATURES):
    """The features with the largest permutation importance, with both measures side by side."""
    part = table[table["model"] == model].sort_values("permutation_mean", ascending=False, kind="stable").head(top)[::-1]
    y = range(len(part))
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 3.2), sharey=True, layout="constrained")
        left.barh(y, part["impurity"], height=0.62, color=SERIES[0][0])
        right.barh(y, part["permutation_mean"], height=0.62, color=SERIES[0][0], xerr=part["permutation_sd"],
                   error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": MUTED})
        for ax, values, errors in ((left, part["impurity"], 0 * part["permutation_sd"]),
                                   (right, part["permutation_mean"], part["permutation_sd"])):
            for pos, (value, err) in enumerate(zip(values, errors)):
                if value > 0.2 * values.max():
                    ax.text(value + err + 0.02 * values.max(), pos, f"{value:.2f}", va="center", fontsize=6.5)
            ax.set_xlim(0, values.max() * 1.35)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
        left.set_yticks(list(y), [engineered_label(f) for f in part["feature"]])
        short = MODEL_STYLE[model][0]
        left.set_title(f"{short}, impurity", loc="left")
        right.set_title(f"{short}, permutation", loc="left")
        left.set_xlabel("share of total\n(80 fitting engines)")
        right.set_xlabel("RMSE increase (cycles)\n(20 validation engines)")
    return fig


def make_experiment2_figures(sweep, ablation, importance):
    figures = {"exp2_window_sweep": plot_window_sweep(sweep),
               "exp2_statistics_ablation": plot_statistics_ablation(ablation),
               "exp2_feature_importance": plot_engineered_importance(importance)}
    for name, fig in figures.items():
        save(fig, name)
    return figures
