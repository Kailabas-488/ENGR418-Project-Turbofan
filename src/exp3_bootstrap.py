"""Paired bootstrap over the test engines: percentile and BCa intervals for a metric and for a difference of two models.

Every metric here is a function of a sum over engines, so a resample is a vector of counts (how often each engine was
drawn) and all resamples of all models are one matrix product. One set of counts is shared by every model, so the two
models of a difference always see the same engines.
"""
import numpy as np
from scipy.special import ndtr, ndtri

from data import RUL_CAP
from evaluate import LOW_RUL
from exp3_comparisons import LEVELS, METRICS, RESAMPLES
from metrics import nasa_penalties

BATCH = 10_000      # resamples per matrix product, to keep the memory small


def engine_terms(metric, true, predictions):
    """What each engine adds to the metric's sum, engines x models, and the mask of the engines that take part."""
    everyone = np.ones(len(true), dtype=bool)
    if metric == "nasa_score":
        return nasa_penalties(y_true=true[:, None], y_pred=predictions), everyone
    if metric == "test_rmse":
        return (predictions - true[:, None]) ** 2, everyone
    if metric == "test_rmse_capped":
        return (predictions - np.minimum(true, RUL_CAP)[:, None]) ** 2, everyone
    if metric == "low_rul_rmse":
        low = true < LOW_RUL
        return (predictions[low] - true[low][:, None]) ** 2, low
    raise ValueError(f"unknown metric: {metric}")


def from_sum(metric, total, n):
    """The metric from the sum of the terms of n engines. The score is the sum itself, an RMSE is the root of the mean."""
    return total if metric == "nasa_score" else np.sqrt(total / n)


def resample_counts(engines, resamples, seed):
    """Yield the counts of all resamples in batches, rows are resamples. Same seed and engines, same counts."""
    random = np.random.default_rng([seed, engines])
    for start in range(0, resamples, BATCH):
        size = min(BATCH, resamples - start)
        yield random.multinomial(engines, np.full(engines, 1 / engines), size=size).astype(float)


def percentile_interval(samples, level):
    tail = (1 - level) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return float(low), float(high)


def bca_interval(samples, observed, jackknife, level):
    """Bias-corrected and accelerated interval (Efron 1987). `jackknife` is the statistic without each engine in turn."""
    pull = jackknife.mean() - jackknife
    spread = np.sum(pull ** 2)
    if np.ptp(samples) <= 1e-9 * max(1.0, abs(observed)):
        return percentile_interval(samples, level)      # nothing varies: identical predictions, or a constant shift
    acceleration = np.sum(pull ** 3) / (6 * spread ** 1.5)
    bias = ndtri((np.mean(samples < observed) + np.mean(samples <= observed)) / 2)
    z = ndtri((1 - level) / 2)
    ends = [ndtr(bias + (bias + side) / (1 - acceleration * (bias + side))) for side in (z, -z)]
    low, high = np.quantile(samples, ends)
    return float(low), float(high)


class Bootstrap:
    """The resampled metrics of every model. `truth` is indexed by engine, `predictions` has one column per model."""

    def __init__(self, truth, predictions, seed, resamples=RESAMPLES, metrics=METRICS):
        truth = truth.sort_index()                              # the counts belong to engines, not to file positions
        predictions = predictions.sort_index()
        if not truth.index.equals(predictions.index) or not truth.index.is_unique:
            raise ValueError("truth and predictions have to cover the same engines, each once")
        self.keys = list(predictions.columns)
        true, pred = truth.to_numpy(dtype=float), predictions.to_numpy(dtype=float)
        terms = {m: engine_terms(m, true, pred) for m in metrics}
        self.observed, self.jackknife, samples = {}, {}, {m: [] for m in metrics}
        for m, (values, mask) in terms.items():
            n, total = len(values), values.sum(axis=0)
            self.observed[m] = from_sum(m, total, n)
            self.jackknife[m] = from_sum(m, total - values, n - 1)
        for n in sorted({len(values) for values, _ in terms.values()}):
            for counts in resample_counts(n, resamples, seed):
                for m, (values, _) in terms.items():
                    if len(values) == n:
                        samples[m].append(from_sum(m, counts @ values, n))
        self.samples = {m: np.concatenate(parts) for m, parts in samples.items()}

    def _columns(self, metric, a, b):
        """Observed value, resamples and jackknife of one model, or of the difference a - b."""
        everything = (self.observed[metric][None], self.samples[metric], self.jackknife[metric])
        i = self.keys.index(a)
        if b is None:
            return tuple(x[:, i] for x in everything)
        j = self.keys.index(b)
        return tuple(x[:, i] - x[:, j] for x in everything)

    def intervals(self, metric, a, b=None, levels=LEVELS):
        """(observed value, {(method, level name): (low, high)}) of model `a`, or of `a` minus `b`."""
        observed, samples, jackknife = self._columns(metric, a, b)
        found = {}
        for name, level in levels.items():
            found["percentile", name] = percentile_interval(samples, level)
            found["bca", name] = bca_interval(samples, observed[0], jackknife, level)
        return float(observed[0]), found
