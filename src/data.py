"""Load C-MAPSS FD001, build RUL labels and attach every truth value to an engine id."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + SENSORS
N_ENGINES = 100
RUL_CAP = 125  # cycles, piecewise-linear target used by the baseline (Heimes 2008)


def _read(name):
    return pd.read_csv(RAW / name, sep=r"\s+", header=None, names=COLUMNS)


def load_train():
    """Training engines, every cycle until failure, with `RUL` and `RUL_capped` columns."""
    return add_train_rul(_read("train_FD001.txt"))


def load_test():
    """Test engines, every cycle before truncation. No truth is attached here on purpose."""
    return _read("test_FD001.txt")


def load_test_truth():
    """True RUL at the last recorded cycle of each test engine, indexed by engine id.

    The file has no id column: line k belongs to engine k (NASA readme). This is the only place
    where position gives identity. Everything downstream joins on the index.
    """
    lines = pd.read_csv(RAW / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])
    if len(lines) != N_ENGINES:
        raise ValueError(f"expected {N_ENGINES} truth values, found {len(lines)}")
    return pd.Series(lines["RUL"].to_numpy(), index=pd.RangeIndex(1, N_ENGINES + 1, name="unit"), name="RUL")


def add_train_rul(train, cap=RUL_CAP):
    """RUL = cycles left before the engine's own last cycle, so the failure cycle has RUL 0."""
    last_cycle = train.groupby("unit")["cycle"].transform("max")
    rul = last_cycle - train["cycle"]
    return train.assign(RUL=rul, RUL_capped=rul.clip(upper=cap))


def last_cycle_rows(frame):
    """One row per engine: its highest cycle, indexed by engine id."""
    last = frame.loc[frame.groupby("unit")["cycle"].idxmax()].set_index("unit")
    if not last.index.is_unique:
        raise ValueError("more than one row per engine: the frame has duplicate row labels")
    return last
