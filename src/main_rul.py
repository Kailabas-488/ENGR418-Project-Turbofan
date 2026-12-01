"""Regenerate every result of the project.

Usage: python src/main_rul.py
"""
from experiment1 import run_experiment1

if __name__ == "__main__":
    print("Experiment 1: baselines on raw features")
    print(run_experiment1(source="main_rul.py").round(2).T.to_string())
