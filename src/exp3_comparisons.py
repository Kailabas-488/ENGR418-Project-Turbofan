"""Experiment 3: what is compared, and the rule that turns intervals into a verdict. Committed before any interval below
was computed by this code.

Every difference is A minus B, so a negative difference means A has the lower error.

Verdicts are given for three metrics: test RMSE, NASA score, and RMSE for RUL < 50. RMSE against RUL capped at 125 gets
intervals only. A family has three comparisons, so its strict interval is at 1 - 0.05/3 = 98.33% (Bonferroni for three):

  separated       the percentile AND the BCa interval at 98.33% exclude 0
  suggestive      not separated, but the percentile AND the BCa interval at 95% exclude 0
  not separated   everything else. It never means "equal": these data do not settle it

Each verdict is computed with bootstrap seeds 42 to 46. If they disagree, the weakest one counts. Printed intervals are
those of seed 42.

Intervals come from a paired bootstrap by engine: 100,000 resamples of the 100 test engines, one set shared by every
model. RMSE for RUL < 50 resamples the 30 engines with RUL strictly below 50 instead. The NASA score of a resample is
the sum over its engines.

What this is not:
- It is not blind. The test results were already known, and a pilot of these intervals was run before this declaration.
- The intervals cover only which test engines were drawn. Each fitted model is held fixed, so refitting, seeds and the
  choice of a configuration are not in them. The LSTM and the v2 models are one saved training run each.
- Bonferroni counts the three comparisons of a family. Neither the four families nor the three metrics are counted.
"""

RESAMPLES = 100_000
BOOTSTRAP_SEEDS = (42, 43, 44, 45, 46)          # the first one gives the printed intervals
LEVELS = {"95": 1 - 0.05, "98.33": 1 - 0.05 / 3}
WIDE, STRICT = "95", "98.33"

METRICS = ("test_rmse", "nasa_score", "low_rul_rmse", "test_rmse_capped")
VERDICT_METRICS = ("test_rmse", "nasa_score", "low_rul_rmse")

FAMILIES = {        # letter: (title, ((A, B), ...)), keys of exp3_predictions.entries()
    "A": ("Headline vs raw, same model",
          (("LR_headline", "LR_raw"), ("RF_headline", "RF_raw"), ("GB_headline", "GB_raw"))),
    "B": ("Headline vs raw RF, the benchmark of 18.08",
          (("LR_headline", "RF_raw"), ("RF_headline", "RF_raw"), ("GB_headline", "RF_raw"))),   # RF: the same as in A
    "C": ("Headline vs LSTM",
          (("LR_headline", "LSTM"), ("RF_headline", "LSTM"), ("GB_headline", "LSTM"))),
    "D": ("Headline vs v2's temporal model of the same type",
          (("LR_headline", "v2_LR"), ("RF_headline", "v2_RF"), ("GB_headline", "v2_HGB"))),
}

EXPLORATORY = (     # intervals only, no verdict
    ("All three statistics vs headline",
     (("LR_all", "LR_headline"), ("RF_all", "RF_headline"), ("GB_all", "GB_headline"))),
    ("With cycle vs all three statistics",
     (("LR_cycle", "LR_all"), ("RF_cycle", "RF_all"), ("GB_cycle", "GB_all"))),
    ("With cycle vs headline",
     (("LR_cycle", "LR_headline"), ("RF_cycle", "RF_headline"), ("GB_cycle", "GB_headline"))),
    ("RF vs GB, headline", (("RF_headline", "GB_headline"),)),
    ("Raw vs LSTM", (("LR_raw", "LSTM"), ("RF_raw", "LSTM"), ("GB_raw", "LSTM"))),
    ("With cycle vs v2's temporal model of the same type",
     (("LR_cycle", "v2_LR"), ("RF_cycle", "v2_RF"), ("GB_cycle", "v2_HGB"))),
    ("Headline vs v2's windowed MLP", (("RF_headline", "v2_MLP"), ("GB_headline", "v2_MLP"))),
    ("v2's RF vs LSTM", (("v2_RF", "LSTM"),)),
)

SEPARATED, SUGGESTIVE, NOT_SEPARATED = VERDICTS = ("separated", "suggestive", "not separated")     # strongest first


def pairs():
    """Every distinct (A, B), in the order of the lists. A pair that stands in two families is computed once."""
    listed = [pair for _, part in FAMILIES.values() for pair in part] + [pair for _, part in EXPLORATORY for pair in part]
    return list(dict.fromkeys(listed))


def excludes_zero(interval):
    low, high = interval
    return low > 0 or high < 0


def verdict(intervals):
    """`intervals[method, level]` is (low, high), for the methods "percentile" and "bca" and both levels."""
    if all(excludes_zero(intervals[method, STRICT]) for method in ("percentile", "bca")):
        return SEPARATED
    if all(excludes_zero(intervals[method, WIDE]) for method in ("percentile", "bca")):
        return SUGGESTIVE
    return NOT_SEPARATED


def weakest(verdicts):
    """The verdict that counts when the bootstrap seeds disagree."""
    return max(verdicts, key=VERDICTS.index)
