"""The number checker of the report: what it accepts, what it rejects, and that the generated tables pass it."""
import sys

import pandas as pd
import pytest

import data

sys.path.insert(0, str(data.ROOT / "scripts"))
import check_numbers as cn  # noqa: E402

PROTOCOL = {"125": "cap", "5": "folds", "98.33": "level", "100,000": "resamples", "100000": "resamples"}


@pytest.fixture
def allowed(tmp_path):
    """A results folder with a few known values, and a short list of constants."""
    pd.DataFrame({"model": ["Random Forest", "Gradient Boosting"], "test_rmse": [13.176604, 13.241437],
                  "nasa_score": [308.146048, 277.175070], "engines": [30, 59], "unit": [67, 77],
                  "share_of_reduction": [0.4897011, 0.3819904]}).to_csv(tmp_path / "summary.csv", index=False)
    pd.DataFrame({"metric": ["test_rmse", "nasa_score"], "difference": [-4.908, -604.4171],
                  "bca_95_low": [-8.2349, -1523.39], "bca_95_high": [-2.0012, -176.98]}).to_csv(
        tmp_path / "differences.csv", index=False)
    pd.DataFrame({"rmse": [99.123]}).to_csv(tmp_path / "exp2_cv_folds.csv", index=False)     # left out
    return cn.Allowed(tmp_path, protocol=PROTOCOL)


@pytest.mark.parametrize("number, percent", [
    ("13.18", False), ("13.24", False),             # RMSE at two decimals
    ("308.1", False), ("308", False),               # a score at one decimal, or rounded
    ("4.91", False),                                # a difference, its sign dropped
    ("604", False),                                 # a score difference without decimals
    ("8.2", False), ("2.0", False),                 # interval ends of an RMSE at one decimal
    ("1523", False), ("177", False),                # interval ends of a score without decimals
    ("30", False), ("59", False),                   # counts
    ("49", True), ("38", True),                     # shares, as percentages
    ("125", False), ("98.33", True), ("100,000", False), ("5", False),   # protocol constants
    ("2008", False),                                # a year of references.bib
])
def test_saved_values_and_constants_pass(allowed, number, percent):
    assert allowed.source(number, percent) is not None


@pytest.mark.parametrize("number, percent, why", [
    ("13.19", False, "a typo of 13.18"),
    ("13.2", False, "an RMSE at one decimal: not how the tables print it"),
    ("13.176", False, "an RMSE at three decimals"),
    ("8.23", False, "an interval end at two decimals"),
    ("4.9", False, "a difference at one decimal"),
    ("67", False, "an engine id: ids are left out"),
    ("49", False, "a share without %"),
    ("99.12", False, "a value of a file that is left out"),
    ("914.7", False, "a number that is in no file"),
    ("9.9.9", False, "a version that is not in the lock file"),
])
def test_other_numbers_fail(allowed, number, percent, why):
    assert allowed.source(number, percent) is None, why


def test_numbers_are_found_in_prose_but_not_in_names_links_or_latex_structure():
    text = ("RF reaches 13.18 cycles (s11, FD001, v2, exp3_main) and 49% of it, N = 60.\n"
            "See https://doi.org/10.1080/01621459.1987.10478410 and 10.1186/1471-2105-7-91.\n"
            "```\nprint(42.5)\n```\n")
    assert cn.numbers_in(text, ".md") == [(1, "13.18", False), (1, "49", True), (1, "60", False)]
    tex = (r"\documentclass{x}\begin{document}\cmidrule(lr){3-4}\multicolumn{2}{c}{RMSE} 17.18 "
           r"\input{tables/exp3_main.tex}\includegraphics[width=0.9\columnwidth]{f} 95\% % 12.3 in a comment")
    assert cn.numbers_in(tex, ".tex") == [(1, "17.18", False), (1, "95", True)]


def test_a_thousands_separator_and_a_version_are_one_number_each():
    assert cn.numbers_in("100,000 resamples, scikit-learn 1.8.0, folds 5, 10, 20", ".md") == [
        (1, "100,000", False), (1, "1.8.0", False), (1, "5", False), (1, "10", False), (1, "20", False)]


def test_every_number_of_the_generated_tables_passes():
    for path in sorted((data.ROOT / "report" / "tables").glob("*.tex")):
        bad = [(line, n) for line, n, source in cn.check_file(path) if source is None]
        assert not bad, f"{path.name}: {bad}"


def test_a_planted_wrong_number_fails_in_a_real_table(tmp_path):
    text = (data.ROOT / "report" / "tables" / "exp3_main.tex").read_text()
    assert "13.18" in text
    planted = tmp_path / "planted.tex"
    planted.write_text(text.replace("13.18", "13.19", 1))
    assert [n for _, n, source in cn.check_file(planted) if source is None] == ["13.19"]


def test_the_command_line_fails_on_an_untraced_number(tmp_path, capsys):
    good, bad = tmp_path / "good.md", tmp_path / "bad.md"
    good.write_text("The RF headline has a test RMSE of 13.18 and a NASA score of 308.1.\n")
    bad.write_text("The RF headline has a test RMSE of 13.19.\n")
    assert cn.main([str(good)]) == 0
    assert cn.main([str(bad)]) == 1
    assert "13.19" in capsys.readouterr().out


def test_the_protocol_constants_come_from_the_code():
    constants = cn.default_allowed().protocol
    for number in ("125", "80", "20", "5", "60", "100", "42", "46", "30", "99", "0.95", "100,000", "98.33", "10", "13",
                   "300", "15", "6", "18", "63", "64", "17", "31", "21"):
        assert number in constants, number
