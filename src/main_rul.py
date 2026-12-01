"""Regenerate the results of the project: results/, report/tables/ and report/figures/.

Usage: python src/main_rul.py [stage]

  exp1        baselines on raw features. Opens the test set for the three baselines.
  exp2-cv     rolling features, selection and PCA, cross-validated on the training engines. Takes hours. Runs that are
              already in results/results_log.csv are skipped, --force repeats them, --recheck repeats one Random Forest
              and one Gradient Boosting configuration and compares.
  exp2-test   opens the test set for the configurations declared in src/exp2_declared.py.
  exp3        comparison: intervals, verdicts and error analysis from the saved predictions. Fits nothing, opens nothing.
  (none)      everything, in this order.

A configuration that was opened before must give the logged numbers again, or the run stops.
"""
import argparse


def run_exp1():
    import experiment1
    print("Experiment 1: baselines on raw features")
    table = experiment1.run_experiment1(source="main_rul.py")
    experiment1.figures()
    print(table.round(2).T.to_string())


def run_exp2_cv(force=False, recheck=False):
    import exp2_report
    import experiment2
    print("Experiment 2: cross-validation on the training engines")
    if recheck:
        experiment2.recheck()
        return
    experiment2.run_cv(force=force)
    print("Experiment 2: tables and figures")
    exp2_report.write_tables()
    exp2_report.write_fitted()
    exp2_report.figures()


def run_exp2_test():
    import exp2_report
    import exp2_vault
    print("Experiment 2: the test set, for the declared configurations")
    exp2_vault.run_test()
    exp2_report.write_test_table()


def run_exp3():
    import experiment3
    print("Experiment 3: comparison, from the saved predictions")
    table = experiment3.run()["differences"]
    part = table[(table["metric"] == "test_rmse") & table["verdict"].notna()]
    print(part[["family", "A", "B", "difference", "bca_98.33_low", "bca_98.33_high", "verdict"]].round(2).to_string(index=False))


STAGES = {"exp1": run_exp1, "exp2-cv": run_exp2_cv, "exp2-test": run_exp2_test, "exp3": run_exp3}


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", nargs="?", choices=list(STAGES), help="default: every stage")
    parser.add_argument("--force", action="store_true", help="exp2-cv: repeat the runs that are already logged")
    parser.add_argument("--recheck", action="store_true", help="exp2-cv: repeat two configurations and compare")
    options = parser.parse_args(arguments)
    if (options.force or options.recheck) and options.stage != "exp2-cv":
        parser.error("--force and --recheck belong to the stage exp2-cv")
    for name in [options.stage] if options.stage else list(STAGES):
        if name == "exp2-cv":
            run_exp2_cv(options.force, options.recheck)
        else:
            STAGES[name]()


if __name__ == "__main__":
    main()
