"""Experiment 2: which configurations are compared, and the rules that choose between them.

Every rule reads cross-validation results of the training engines only. None of them can see the test set.
"""
from dataclasses import replace
from itertools import combinations

from config import BASE_SPLIT, Config, Job, SEED, shuffled_split
from cv import WINDOWS
from features import STATISTICS
from models import MODEL_NAMES, is_stochastic

MODELS = tuple(MODEL_NAMES)                 # LR, RF, GB
SUBSETS = tuple(c for size in (1, 2, 3) for c in combinations(STATISTICS, size))
TOP_K = (10, 20, 30)
PCA_SHARES = (0.90, 0.95, 0.99)
PILOT_WINDOW = 30                           # the pilot's N, kept for the mean-only question
MECHANISM = (("mean",), ("level",), ("drift",), ("identity",), ("slope",))
SEEDS = (42, 43, 44, 45, 46)
REPEATS = (1, 2, 3)


def raw(model):
    return Config(model)


def engineered(model, window):
    return Config(model, window=window, statistics=STATISTICS)


# --- grids ---

def sweep(model, windows=WINDOWS):
    """All statistics, no cycle, for every N. Only N changes."""
    return [engineered(model, n) for n in windows]


def ablation(model, n):
    """Every non-empty combination of mean, std and slope at one N. Raw is the reference."""
    return [Config(model, window=n, statistics=subset) for subset in SUBSETS]


def cycle_grid(model, n, best_subset):
    """Raw, all statistics and the best statistics of the ablation, each with `cycle` added."""
    bases = [raw(model), engineered(model, n), Config(model, window=n, statistics=best_subset)]
    return [replace(c, cycle=True) for c in dict.fromkeys(bases)]


def selection_grid(model, n):
    """Top 10, 20 and 30 of all 63 features. `engineered` without a selector is the "all features" row."""
    base = engineered(model, n)
    return [replace(base, selector=s, k=k) for s in ("f_regression", "rf_importance") for k in TOP_K]


def pca_grid(model, n):
    return [replace(engineered(model, n), scaler="standard", pca=share) for share in PCA_SHARES]


def pca_control(model, n):
    """The same features and the same scaler as the PCA runs, without PCA."""
    return replace(engineered(model, n), scaler="standard")


def mechanism_grid(model, n=PILOT_WINDOW):
    """Raw plus one block at a time. What does the rolling mean add: a level, a drift, or the engine's identity?"""
    return [Config(model, window=n, statistics=block) for block in MECHANISM]


# --- rules ---

def choose_window(results, model, windows=WINDOWS):
    """The smallest N whose mean paired difference from the best N is within one standard error of that difference.

    Returns (chosen N, best N).
    """
    job = {n: Job(engineered(model, n)) for n in windows}
    best = min(windows, key=lambda n: results.mean(job[n]))
    for n in sorted(windows):
        difference, error = results.paired(job[n], job[best])
        if n == best or difference <= error:
            return n, best


def lowest_cv(results, configs):
    """The configuration with the lowest mean CV RMSE at seed 42. The first one wins a tie."""
    return min(configs, key=lambda c: results.mean(Job(c)))


def best_subset(results, model, n):
    return lowest_cv(results, ablation(model, n)).statistics


def declared_by_rule(results, model):
    """The configurations that may open the test set: at most four per model, chosen by CV alone.

    a  headline    lowest CV RMSE among the configurations without cycle at the chosen N: raw, every combination of
                   statistics, every selection and every PCA
    b  all         all three statistics at the chosen N, no selection, no PCA
    c  with_cycle  lowest CV RMSE among the configurations with cycle
    d  reduced     lowest CV RMSE among the selections and PCAs
    The diagnostic blocks and the standard-scaler control are never candidates. A configuration may fill two roles.
    """
    n, _ = choose_window(results, model)
    reduced = selection_grid(model, n) + pca_grid(model, n)
    return {
        "headline": lowest_cv(results, [raw(model), *ablation(model, n), *reduced]),
        "all": engineered(model, n),
        "with_cycle": lowest_cv(results, cycle_grid(model, n, best_subset(results, model, n))),
        "reduced": lowest_cv(results, reduced),
    }


def finalists(declared, model):
    """Raw and the declared configurations of a model, without repeats."""
    return list(dict.fromkeys([raw(model), *declared.values()]))


def seed_jobs(configs):
    """Five model seeds on the same folds. Linear regression has no random element."""
    return [Job(c, seed=s) for c in configs for s in (SEEDS if is_stochastic(c.model) else (SEED,))]


def repeat_jobs(configs):
    """The model seed stays, the assignment of engines to folds changes."""
    return [Job(c, split=split) for c in configs for split in (BASE_SPLIT, *map(shuffled_split, REPEATS))]
