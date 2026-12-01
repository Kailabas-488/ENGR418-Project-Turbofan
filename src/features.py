"""Feature sets.

Experiment 1 uses single-cycle readings only: no history, no `cycle` column.
Experiment 2 adds statistics of each sensor over the last N cycles of the same engine, the current cycle included.
"""
import numpy as np
import pandas as pd

from data import SENSORS

OP_SETTINGS = ["op1", "op2", "op3"]
# Exactly constant in the FD001 training file. s6 (2 values) and op3 (1 value) stay in, because the baseline keeps them.
CONSTANT_SENSORS = ["s1", "s5", "s10", "s16", "s18", "s19"]
KEPT_SENSORS = [s for s in SENSORS if s not in CONSTANT_SENSORS]
RAW_FEATURES = OP_SETTINGS + KEPT_SENSORS

STATISTICS = ("mean", "std", "slope")           # the proposal's features, in column order
DIAGNOSTICS = ("level", "drift", "identity")    # only for explaining the results, never a candidate model


def feature_columns(statistics=(), cycle=False):
    """Column order: raw, all means, all stds, all slopes, then diagnostics, then `cycle`."""
    unknown = set(statistics) - set(STATISTICS + DIAGNOSTICS)
    if unknown:
        raise ValueError(f"unknown statistics: {sorted(unknown)}")
    rolled = [f"{s}_{stat}" for stat in STATISTICS + DIAGNOSTICS if stat in statistics for s in KEPT_SENSORS]
    return RAW_FEATURES + rolled + (["cycle"] if cycle else [])


def _engine_statistics(cycles, values, n):
    """Statistics of every cycle of one engine. `values` is (cycles, sensors), in time order.

    Each window is read as differences from its own last reading. A sensor that did not move then gives exactly 0 for
    std and slope, and large readings (s8 is about 2388 rpm) lose no precision.
    """
    length = len(cycles)
    # Window i holds rows i-n+1 .. i. Rows before the first cycle do not exist and are masked out.
    rows = np.arange(length)[:, None] + np.arange(-n + 1, 1)[None, :]
    exists = rows >= 0
    rows = np.where(exists, rows, 0)
    count = exists.sum(axis=1)[:, None]

    delta = (values[rows] - values[:, None, :]) * exists[:, :, None]             # (cycles, window, sensors)
    mean_delta = delta.sum(axis=1) / count
    centred = (delta - mean_delta[:, None, :]) * exists[:, :, None]
    std = np.sqrt((centred ** 2).sum(axis=1) / count)                            # ddof = 0

    t = (cycles[rows] - cycles[:, None]) * exists
    t = (t - t.sum(axis=1, keepdims=True) / count) * exists
    spread = (t ** 2).sum(axis=1)[:, None]
    slope = np.divide((t[:, :, None] * centred).sum(axis=1), spread, out=np.zeros_like(std), where=spread > 0)
    return {"mean": values + mean_delta, "std": std, "slope": slope}


def add_rolling(frame, n, diagnostics=False):
    """The frame with the rolling columns of every kept sensor. Row order and index are those of the input.

    Early cycles use the cycles available. With one cycle, std and slope are 0.

    `diagnostics` adds three more blocks, which split the rolling mean to find out what it contributes:
      level     mean of the engine's first n cycles (of the cycles seen so far, until n are available)
      drift     rolling mean minus level
      identity  15 random numbers per engine, the same at every cycle: they identify the engine and mean nothing
    """
    if n < 1:
        raise ValueError("a window needs at least one cycle")
    if frame.duplicated(["unit", "cycle"]).any():
        raise ValueError("an engine has the same cycle twice")
    ordered = frame.reset_index(drop=True).sort_values(["unit", "cycle"])
    blocks = []
    for unit, engine in ordered.groupby("unit", sort=True):
        cycles = engine["cycle"].to_numpy(dtype=float)
        if not (np.diff(cycles) == 1).all():
            raise ValueError(f"engine {unit} has missing cycles")
        values = engine[KEPT_SENSORS].to_numpy(dtype=float)
        stats = _engine_statistics(cycles, values, n)
        if diagnostics:
            early = stats["mean"][np.minimum(np.arange(len(cycles)), n - 1)]
            random = np.random.RandomState(int(unit)).normal(size=len(KEPT_SENSORS))
            stats.update(level=early, drift=stats["mean"] - early, identity=np.tile(random, (len(cycles), 1)))
        blocks.append(pd.DataFrame(np.hstack(list(stats.values())), index=engine.index,
                                   columns=[f"{s}_{stat}" for stat in stats for s in KEPT_SENSORS]))
    rolled = pd.concat(blocks).sort_index().set_axis(frame.index)
    return pd.concat([frame, rolled], axis=1)
