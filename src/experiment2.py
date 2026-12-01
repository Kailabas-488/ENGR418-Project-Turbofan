"""Experiment 2: rolling-window features, feature selection and PCA. Training engines only.

The test set is opened by exp2_vault.py, for the declared configurations and nothing else.
"""
import cv
import exp2_grid as grid
from config import Job

CV_SOURCE = "main_rul.py exp2-cv"


def run_cv(force=False, say=print):
    """The whole cross-validation, step by step. Each step uses the results of the steps before it."""
    ran = set()

    def run(title, configs_or_jobs):
        jobs = [j if isinstance(j, Job) else Job(j) for j in configs_or_jobs]
        jobs = [j for j in dict.fromkeys(jobs) if j not in ran]
        say(f"== {title}", flush=True)
        cv.run_jobs(jobs, CV_SOURCE, force=force, say=say)
        ran.update(jobs)
        return cv.Results()

    run("raw and window sweep", [c for m in grid.MODELS for c in [grid.raw(m), *grid.sweep(m)]])
    results = cv.Results()
    windows = {m: grid.choose_window(results, m) for m in grid.MODELS}
    for m, (n, best) in windows.items():
        say(f"{m}: lowest CV RMSE at N = {best}, smallest N within one standard error: {n}", flush=True)
    chosen = {m: n for m, (n, _) in windows.items()}

    results = run("statistics ablation", [c for m, n in chosen.items() for c in grid.ablation(m, n)])
    subsets = {m: grid.best_subset(results, m, n) for m, n in chosen.items()}
    run("cycle ablation", [c for m, n in chosen.items() for c in grid.cycle_grid(m, n, subsets[m])])
    run("mean-only mechanism", [c for m in grid.MODELS for c in grid.mechanism_grid(m)])
    run("PCA", [c for m, n in chosen.items() for c in [grid.pca_control(m, n), *grid.pca_grid(m, n)]])
    results = run("feature selection", [c for m, n in chosen.items() for c in grid.selection_grid(m, n)])

    finalists = []
    for m in grid.MODELS:
        declared = grid.declared_by_rule(results, m)
        for role, config in declared.items():
            say(f"{m} {role}: {config.label}", flush=True)
        finalists += grid.finalists(declared, m)
    run("repeated folds of the finalists", grid.repeat_jobs(finalists))
    return run("seeds of the finalists", grid.seed_jobs(finalists))


def recheck(say=print):
    """Rerun one Random Forest and one Gradient Boosting configuration from scratch. The numbers must be the same."""
    results = cv.Results()
    jobs = [Job(grid.declared_by_rule(results, m)["headline"]) for m in ("RF", "GB")]
    before = {j: results.values(j) for j in jobs}
    cv.run_jobs(jobs, CV_SOURCE + " --recheck", force=True, say=say)
    after = cv.Results()
    for job in jobs:
        if (after.values(job) != before[job]).any():
            raise RuntimeError(f"{job.label}: the rerun gave other numbers")
        say(f"{job.label}: five folds identical to the last digit")
