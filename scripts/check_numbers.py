"""Every number in a report file has to be a saved result or a declared protocol constant.

    python scripts/check_numbers.py report/main.tex report/drafts/*.md     (add --explain to see where each one is from)

A number passes when one of these holds:
- a value of a result file, printed with the decimals the report's tables use for that kind of value
  (`printed_decimals`). The sign is not compared, so "-4.91" and "4.91 cycles lower" both pass. A number followed by %
  may also be a share column times 100 (0.77 as 77%).
- a whole number that is a whole value in the files: a count, a window, a number of features. Engine ids and ranks
  are left out.
- a constant of the protocol, declared in `_protocol` with the place it comes from, a package version, or a year of
  references.bib.

What it cannot see: a correct number in the wrong sentence, or a typo that lands on another saved value. The summary
tables hold many values close together: on 2026-12-01 about 39% of all two-decimal numbers from 0 to 30 matched some
saved value, and about 89% of the whole numbers up to 100. So it catches invented numbers and wrong precision, and
`--explain` shows which file, column and row each number matched, for a reader to judge.

The per-fold file of Experiment 2 and the per-engine prediction files are left out: with thousands of values in them,
almost any number would match one.
"""
import argparse
import re
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"
LEFT_OUT = {"exp2_cv_folds.csv", "exp1_test_predictions.csv", "exp2_test_predictions.csv"}
MAX_DECIMALS = 4
IDENTIFIERS = {"unit", "rank"}                 # engine ids and ranks would make every whole number up to 100 pass
SHARE_WORDS = ("share", "accuracy", "chance")  # the only columns printed as percentages
ONE_DECIMAL_WORDS = ("bias", "mean_error", "error")


def printed_decimals(v, column, score_row=False):
    """The decimals a value is printed with in the report's tables, which are the only ones accepted.

    Interval ends: one decimal (none for a score). NASA scores: one decimal, none for differences and rounded values.
    Biases and errors: one or two. Everything else: two, and three below 1 (standard deviations, importances).
    A whole number is always accepted as itself: counts, windows, numbers of features.
    """
    score = score_row or any(word in column for word in ("nasa", "score", "penalty"))
    whole = abs(v - round(v)) < 1e-9
    if column.endswith(("_low", "_high")):
        found = {0} if score else {1}
    elif score or "rul" in column:
        found = {0, 1}
    elif column in ONE_DECIMAL_WORDS or any(column.endswith(w) for w in ("_bias", "mean_error")):
        found = {1, 2}
    else:
        found = {2, 3} if abs(v) < 1 else {2}
    return found | ({0} if whole else set())


def _protocol():
    """{printed number: where it comes from}. Read from the code where the code holds it."""
    import cv
    import data
    import evaluate
    import exp2_grid as grid
    import exp3_comparisons as comp
    import features
    import metrics
    from models import PARAMS

    found = {}

    def add(values, source):
        for v in values:
            found.setdefault(str(v), source)

    add([data.RUL_CAP], "data.RUL_CAP, the cap on the training target")
    add([data.N_ENGINES], "data.N_ENGINES, engines in each file")
    add([data.N_ENGINES - evaluate.VAL_ENGINES, evaluate.VAL_ENGINES], "evaluate.split_engines, the baseline's 80/20 split")
    add([evaluate.LOW_RUL], "evaluate.LOW_RUL, the low-RUL zone")
    add([cv.FOLDS], "cv.FOLDS, GroupKFold(5)")
    add(cv.WINDOWS + cv.ROW_STARTS, "cv.WINDOWS and cv.ROW_STARTS, the N grid")
    add([cv.TESTLIKE_MIN_CYCLE, cv.TESTLIKE_DRAWS], "cv.TESTLIKE_MIN_CYCLE and TESTLIKE_DRAWS, the test-like CV")
    add(grid.SEEDS + grid.REPEATS, "exp2_grid.SEEDS and REPEATS")
    add(grid.TOP_K, "exp2_grid.TOP_K, features kept by a selector")
    add([round(100 * s) for s in grid.PCA_SHARES] + [f"{s:.2f}" for s in grid.PCA_SHARES], "exp2_grid.PCA_SHARES")
    add([len(grid.SUBSETS)], "exp2_grid.SUBSETS, combinations of mean, std and slope")
    candidates = 1 + len(grid.SUBSETS) + 2 * len(grid.TOP_K) + len(grid.PCA_SHARES)
    add([candidates], "exp2_grid.declared_by_rule, candidates for the headline")
    add([f"{comp.RESAMPLES:,}", comp.RESAMPLES], "exp3_comparisons.RESAMPLES")
    add(comp.BOOTSTRAP_SEEDS, "exp3_comparisons.BOOTSTRAP_SEEDS")
    add(["95", "98.33", "0.05"], "exp3_comparisons.LEVELS, 95% and 1 - 0.05/3")
    add([int(metrics.LATE_SCALE), int(metrics.EARLY_SCALE)], "metrics.LATE_SCALE and EARLY_SCALE, the NASA score")
    for key in ("RF", "GB"):
        add(PARAMS[key].values(), "models.PARAMS, from SAA v1")
    add([len(data.SENSORS), len(features.OP_SETTINGS), len(features.KEPT_SENSORS), len(features.CONSTANT_SENSORS)],
        "data.SENSORS and features: 21 sensors, 3 settings, 15 kept, 6 constant")
    raw, engineered = len(features.RAW_FEATURES), len(features.feature_columns(features.STATISTICS))
    add([raw, engineered, engineered + 1, engineered - raw], "features.feature_columns: 18 raw, 63 with statistics, 64 "
        "with cycle, 45 rolling")
    add([len(data.load_train()), len(data.load_test())], "rows of train_FD001.txt and test_FD001.txt")
    add([int(data.load_test().groupby("unit")["cycle"].max().min())], "shortest test history, in cycles")
    add(range(10), "single digits: equation constants (exp, squares), section, equation and footnote numbers")
    add([11], "Eq. 11 of Saxena et al. (2008), which prints the constants of the score the other way round")
    add([418], "course number, ENGR 418")
    add(["0.001"], "notebooks/ENGR418_RUL.ipynb, 'How much does the baseline's scaler matter?': the scaler fit on 100 "
                   "rather than 80 engines changes the validation RMSE by under 0.001. NOT in results/")
    return found


def _versions():
    lock = (ROOT / "requirements.lock.txt").read_text()
    found = {m.group(2): f"{m.group(1)}, requirements.lock.txt" for m in re.finditer(r"^([\w-]+)==([\d.]+)$", lock, re.M)}
    found["3.12"] = "Python version of .venv (CLAUDE.md)"
    return found


def _years():
    bib = (ROOT / "report" / "references.bib").read_text()
    return {y: "a year in references.bib" for y in re.findall(r"year\s*=\s*\{(\d{4})\}", bib)} | {"2026": "this year"}


def _note(table, printed, where, keep=3):
    """Remember up to `keep` places where a printed value occurs."""
    places = table.setdefault(printed, [])
    if len(places) < keep:
        places.append(where)


class Allowed:
    """The printed forms of every saved value, and where each comes from."""

    def __init__(self, results=RESULTS, protocol=None):
        self.protocol = _protocol() if protocol is None else protocol
        self.versions = _versions()
        self.years = _years()
        self.plain = [dict() for _ in range(MAX_DECIMALS + 1)]
        self.share = [dict() for _ in range(MAX_DECIMALS + 1)]
        for path in sorted(Path(results).glob("*.csv")):
            if path.name not in LEFT_OUT:
                self._add_file(path)

    def _add_file(self, path):
        table = pd.read_csv(path)
        metric = table["metric"] if "metric" in table else None
        for column in table.columns:
            if column.lower() in IDENTIFIERS or table[column].dtype == bool:
                continue
            values = pd.to_numeric(table[column], errors="coerce")
            for row, v in values.dropna().items():
                score = metric is not None and metric[row] == "nasa_score"
                self._add_value(float(v), f"{path.name}, {column}, row {row + 2}", column.lower(), score)

    def _add_value(self, v, where, column, score_row):
        for d in printed_decimals(v, column, score_row):
            _note(self.plain[d], f"{abs(v):.{d}f}", where)
        if any(word in column for word in SHARE_WORDS):
            _note(self.share[0], f"{abs(100 * v):.0f}", where + " (as a percentage)")

    def source(self, number, percent=False):
        """Where a printed number comes from, or None."""
        text = number.replace(",", "")
        if number in self.versions:
            return self.versions[number]
        if number.count(".") > 1:
            return None
        for table in (self.protocol, self.years):
            if number in table or text in table:
                return table.get(number) or table.get(text)
        decimals = len(text.split(".")[1]) if "." in text else 0
        if decimals > MAX_DECIMALS:
            return None
        places = (self.share[decimals].get(text, []) if percent else []) + self.plain[decimals].get(text, [])
        return "; ".join(places) or None


NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)((?:\.\d+)*)(?![\w])(\s*\\?%)?")
LATEX_ARGUMENTS = re.compile(
    r"\\(?:cmidrule|multicolumn|begin|end|hspace|vspace|input|includegraphics|include|label|ref|eqref|cite\w*|url|"
    r"addlinespace|setlength|bibliography\w*|documentclass|usepackage|graphicspath|IEEEauthorblock\w)\*?"
    r"(?:\([^)]*\))?(?:\[[^\]]*\])?(?:\{[^{}]*\})?")
URL = re.compile(r"https?://\S+|\b10\.\d{4,}/\S+")


def prepare(text, suffix):
    """The text to check: LaTeX without its preamble, comments and structural arguments; Markdown without code blocks."""
    text = URL.sub(" ", text)
    if suffix == ".tex":
        if r"\begin{document}" in text:
            text = text.split(r"\begin{document}", 1)[1]
        text = re.sub(r"(?<!\\)%.*", "", text)
        text = LATEX_ARGUMENTS.sub(" ", text)
    else:
        text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return text


def numbers_in(text, suffix=".md"):
    """[(line, printed number, followed by %)] in reading order."""
    found = []
    for i, line in enumerate(prepare(text, suffix).splitlines(), start=1):
        for m in NUMBER.finditer(line):
            found.append((i, m.group(1) + m.group(2), bool(m.group(3))))
    return found


@lru_cache(maxsize=1)
def default_allowed():
    return Allowed()


def check_file(path, allowed=None):
    """[(line, number, source or None)] for every number of the file."""
    allowed = allowed or default_allowed()
    path = Path(path)
    return [(line, number, allowed.source(number, percent))
            for line, number, percent in numbers_in(path.read_text(), path.suffix)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--explain", action="store_true", help="print the source of every number, not only the failures")
    args = parser.parse_args(argv)
    failures = 0
    for name in args.files:
        found = check_file(name)
        bad = [(line, n) for line, n, source in found if source is None]
        failures += len(bad)
        print(f"{'ok  ' if not bad else 'FAIL'} {name}: {len(found)} numbers, {len(bad)} not traced")
        for line, n, source in found:
            if source is None or args.explain:
                print(f"     line {line}: {n:>10}  {source or 'NOT FOUND in results/ or the protocol constants'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
