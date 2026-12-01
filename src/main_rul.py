"""Regenerate every result of the project: results/, report/tables/ and report/figures/.

Usage: python src/main_rul.py
"""
import experiment1

if __name__ == "__main__":
    print("Experiment 1: baselines on raw features")
    table = experiment1.run_experiment1(source="main_rul.py")
    experiment1.figures()
    print(table.round(2).T.to_string())
