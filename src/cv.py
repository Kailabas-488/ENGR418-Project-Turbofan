"""Cross-validation of many configurations: resumable, logged one by one, and stored fold by fold."""
import hashlib
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

import data
import evaluate
import results_io as io
from config import BASE_SPLIT, Job
from features import add_rolling
from metrics import rmse

EXPERIMENT = "exp2_cv"
FOLDS = 5
WINDOWS = (5, 10, 20, 30, 40, 60, 80, 100)
ROW_STARTS = WINDOWS + (120,)       # every run also reports its RMSE on the rows with cycle >= n, for each n here
TESTLIKE_DRAWS = 20
TESTLIKE_MIN_CYCLE = 31            # the shortest test history


@lru_cache(maxsize=2)
def training_frame(window, diagnostics=False):
    """The training engines with rolling columns, in file order. Cached in each worker process."""
    train = data.load_train()
    return add_rolling(train, window, diagnostics) if window else train


def split_rows(train, split):
    """Folds by engine. The base split is the one of Experiment 1, the others shuffle the engines first."""
    if split == BASE_SPLIT:
        return evaluate.grouped_cv_folds(train, FOLDS)
    repeat = int(split.rstrip(")").split(",")[-1])
    folds = GroupKFold(n_splits=FOLDS, shuffle=True, random_state=repeat)
    return list(folds.split(train, groups=train["unit"]))


@lru_cache(maxsize=1)
def testlike_rows():
    """For each fixed draw, the row position of one random cycle (31 or later) of every training engine."""
    train = training_frame(0)
    position = pd.Series(np.arange(len(train)), index=pd.MultiIndex.from_frame(train[["unit", "cycle"]]))
    life = train.groupby("unit")["cycle"].max()
    draws = []
    for draw in range(TESTLIKE_DRAWS):
        random = np.random.RandomState(draw)
        draws.append(np.array([position[(u, random.randint(TESTLIKE_MIN_CYCLE, n + 1))] for u, n in life.items()]))
    return draws


def testlike_rmse(predictions):
    """RMSE over one random cycle per engine, averaged over the draws. Same capped target as the CV metric.

    The capped target, because a random training cycle has up to 331 cycles left, while test engines have at most 145.
    """
    true = training_frame(0)[evaluate.TARGET].to_numpy()
    return float(np.mean([rmse(y_true=true[rows], y_pred=predictions[rows]) for rows in testlike_rows()]))


def fold_metrics(held_out, predictions):
    """Metrics of one fold's held-out engines, over every cycle or over the rows named by each metric."""
    true, cycle, rul = (held_out[c].to_numpy() for c in (evaluate.TARGET, "cycle", "RUL"))
    low = rul < evaluate.LOW_RUL
    out = {"rmse": rmse(y_true=true, y_pred=predictions),
           "low_rmse": rmse(y_true=true[low], y_pred=predictions[low]),
           "low_bias": float((predictions[low] - true[low]).mean())}
    for n in ROW_STARTS:    # rows whose window of n cycles is full, for every n, so that two models can share rows
        full = cycle >= n
        out[f"rmse_from_{n}"] = rmse(y_true=true[full], y_pred=predictions[full])
    return out


def run_fold(job, fold):
    """Fit one pipeline on four fifths of the engines and predict the rest."""
    frame = training_frame(job.config.window, job.config.uses_diagnostics)
    X, y = frame[job.config.columns], frame[evaluate.TARGET]
    fit_rows, held_out_rows = split_rows(frame, job.split)[fold]
    pipeline = job.config.make_pipeline(job.seed).fit(X.iloc[fit_rows], y.iloc[fit_rows])
    predictions = evaluate.predict(pipeline, X.iloc[held_out_rows])
    metrics = fold_metrics(frame.iloc[held_out_rows], predictions)
    metrics["fit_rmse"] = rmse(y_true=y.iloc[fit_rows], y_pred=evaluate.predict(pipeline, X.iloc[fit_rows]))
    metrics["n_features"] = int(pipeline["model"].n_features_in_)
    return job, fold, metrics, held_out_rows, predictions


def summarize(job, folds, predictions):
    """The log row of one finished job. Fold means, except the test-like RMSE, which pools all 100 engines."""
    full = f"rmse_from_{job.config.window}" if job.config.window else "rmse"
    if full not in folds:
        raise ValueError(f"no full-window metric for N = {job.config.window}")
    return {"experiment": EXPERIMENT, **job.log_fields(), "test_opened": False,
            "cv_rmse": folds["rmse"].mean(), "cv_rmse_fold_sd": folds["rmse"].std(ddof=1),
            "n_features": folds["n_features"].mean(), "cv_fit_rmse": folds["fit_rmse"].mean(),
            "cv_low_rmse": folds["low_rmse"].mean(), "cv_low_bias": folds["low_bias"].mean(),
            "cv_full_window_rmse": folds[full].mean(), "cv_testlike_rmse": testlike_rmse(predictions)}


def job_key(fields):
    """Identity of a job as text, the same from a Job, a log row or a row of the fold file."""
    window = fields["window_N"]
    window = "" if window == "" or pd.isna(window) else int(window)
    return (fields["model"], fields["feature_set"], window, fields["params"], int(fields["seed"]), fields["cv_split"])


class Store:
    """Where finished runs are kept: the results log, the fold file and the out-of-fold predictions."""

    def __init__(self, folder=io.RESULTS):
        self.log = folder / "results_log.csv"
        self.folds = folder / "exp2_cv_folds.csv"
        self.cache = folder / "cache"           # not published

    def finished(self):
        """Keys of the runs in the log. The log row is written last, so it marks a run as complete."""
        if not self.log.exists():
            return set()
        log = io.read_log(self.log)
        return {job_key(r) for r in log[log["experiment"] == EXPERIMENT].to_dict("records")}

    def save(self, row, folds, predictions):
        if self.folds.exists() and io.log_header(self.folds) != list(folds.columns):
            raise ValueError(f"{self.folds.name} was written with other columns")
        self.cache.mkdir(parents=True, exist_ok=True)
        np.save(self.prediction_file(row), predictions)
        text = folds.to_csv(header=not self.folds.exists(), index=False)
        with open(self.folds, "a", newline="") as f:
            f.write(text)
        io.append_log([row], self.log)

    def prediction_file(self, fields):
        return self.cache / (hashlib.sha1(repr(job_key(fields)).encode()).hexdigest()[:16] + ".npy")

    def load_folds(self):
        """The folds of every finished run. A run that was repeated counts once, with its latest numbers."""
        folds = io.read_csv(self.folds)
        folds["key"] = [job_key(r) for r in folds[io.IDENTITY].to_dict("records")]
        folds = folds[folds["key"].isin(self.finished())]
        return folds.drop_duplicates(io.IDENTITY + ["fold"], keep="last")


def _finish(job, parts, source, store):
    folds = pd.DataFrame([{**job.log_fields(), "fold": i + 1, **parts[i][0]} for i in range(FOLDS)])
    predictions = np.full(len(training_frame(0)), np.nan)
    for _, rows, predicted in parts.values():
        predictions[rows] = predicted
    if np.isnan(predictions).any():
        raise ValueError("some training rows were never held out")
    row = {"source": source, **summarize(job, folds, predictions)}
    store.save(row, folds, predictions)
    return row


def run_jobs(jobs, source, force=False, say=print, n_jobs=-1, store=None):
    """Run the jobs that are not logged yet (all of them with `force`). Each is logged as soon as it is complete.

    Every fold is one task in one queue, so all cores stay busy. A job interrupted half-way is simply run again.
    """
    store = store or Store()
    jobs = list(dict.fromkeys(jobs))
    done = set() if force else store.finished()
    todo = [job for job in jobs if job_key(job.log_fields()) not in done]
    say(f"{len(jobs)} runs, {len(jobs) - len(todo)} already logged", flush=True)
    tasks = [delayed(run_fold)(job, fold) for job in todo for fold in range(FOLDS)]
    parts, rows = defaultdict(dict), {}
    for job, fold, metrics, held_out, predicted in Parallel(n_jobs=n_jobs, return_as="generator_unordered",
                                                            batch_size=1, pre_dispatch="2*n_jobs")(tasks):
        parts[job][fold] = (metrics, held_out, predicted)
        if len(parts[job]) == FOLDS:
            rows[job] = _finish(job, parts.pop(job), source, store)
            say(f"{job.label}: CV RMSE {rows[job]['cv_rmse']:.3f} +/- {rows[job]['cv_rmse_fold_sd']:.2f}, "
                f"fit {rows[job]['cv_fit_rmse']:.2f} [{len(rows)}/{len(todo)}]", flush=True)
    return rows


class Results:
    """Fold results by job. Comparisons are paired: the same engines are held out in both runs."""

    def __init__(self, folds=None):
        folds = Store().load_folds() if folds is None else folds
        self.by_key = {key: part.sort_values("fold") for key, part in folds.groupby("key", sort=False)}

    def has(self, job):
        return job_key(job.log_fields()) in self.by_key

    def values(self, job, metric="rmse"):
        part = self.by_key[job_key(job.log_fields())]
        if part["fold"].tolist() != list(range(1, FOLDS + 1)):
            raise ValueError(f"incomplete folds: {job.label}")
        return part[metric].to_numpy()

    def mean(self, job, metric="rmse"):
        return float(self.values(job, metric).mean())

    def paired(self, job, reference, metric="rmse"):
        """Mean and standard error of (job - reference) over the five folds. Negative: the job is better."""
        d = self.values(job, metric) - self.values(reference, metric)
        return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
