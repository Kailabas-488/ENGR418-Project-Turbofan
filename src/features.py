"""Feature sets. Experiment 1 uses single-cycle readings only: no history, no `cycle` column."""
from data import SENSORS

OP_SETTINGS = ["op1", "op2", "op3"]
# Exactly constant in the FD001 training file. s6 (2 values) and op3 (1 value) stay in, because the baseline keeps them.
CONSTANT_SENSORS = ["s1", "s5", "s10", "s16", "s18", "s19"]
KEPT_SENSORS = [s for s in SENSORS if s not in CONSTANT_SENSORS]
RAW_FEATURES = OP_SETTINGS + KEPT_SENSORS
