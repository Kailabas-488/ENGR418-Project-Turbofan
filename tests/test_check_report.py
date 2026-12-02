"""The report gate: the caption of the main table, the number check, and the skeleton's expected failures."""
import sys

import pytest

import data

sys.path.insert(0, str(data.ROOT / "scripts"))
import check_report as cr  # noqa: E402

PREAMBLE = r"\documentclass[conference]{IEEEtran}\begin{document}"


def main_table(caption):
    return (r"\begin{table*}[t]\caption{" + caption + r"}\label{tab:exp3_main}\centering\footnotesize"
            r"\input{tables/exp3_main}\end{table*}")


def labels_that_fail(tex, numbers=()):
    return [label for ok, label in cr.checks(tex, "", "", list(numbers)) if not ok]


def test_the_caption_of_the_main_table_is_found_with_nested_braces():
    tex = PREAMBLE + main_table(r"SAA~v2 features include \texttt{cycle}, the engine's age.")
    assert cr.float_caption(tex, "exp3_main") == r"SAA~v2 features include \texttt{cycle}, the engine's age."
    assert cr.float_caption(tex, "exp3_zones") is None


def test_the_main_table_caption_must_mention_cycle():
    label = "the caption of the main table says that the features of SAA v2 include cycle"
    assert label in labels_that_fail(PREAMBLE + main_table("Test results."))
    assert label not in labels_that_fail(PREAMBLE + main_table(r"v2 uses \texttt{cycle}."))
    assert label in labels_that_fail(PREAMBLE + "% " + main_table("cycle"))       # a commented float does not count


def test_an_untraced_number_in_main_tex_fails_the_gate():
    failing = labels_that_fail(PREAMBLE, numbers=[(3, "13.19", None), (4, "13.18", "exp3_intervals.csv")])
    assert any(label.startswith("every number in main.tex") and "13.19 (line 3)" in label for label in failing)
    assert not any(label.startswith("every number") for label in labels_that_fail(PREAMBLE, [(4, "13.18", "x")]))


def test_the_skeleton_fails_only_on_todo_text_and_pages():
    """With the skeleton built, the gate fails on TODO and the page count, and on nothing else."""
    tex = (data.ROOT / "report" / "main.tex").read_text()
    bbl = cr.read(data.ROOT / "report" / "build" / "main.bbl")
    log = cr.read(data.ROOT / "report" / "build" / "main.log")
    if r"\bibitem" not in bbl or "TODO" not in tex:
        pytest.skip("the skeleton is not built, or main.tex is no longer a skeleton")
    numbers = cr.check_numbers.check_file(data.ROOT / "report" / "main.tex")
    failing = [label for ok, label in cr.checks(tex, bbl, log, numbers) if not ok]
    assert [label.split(" (")[0] for label in failing] == ["no TODO left", "4 to 6 pages"]
