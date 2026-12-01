"""Width of every generated table in the report's layout, in points. One IEEE column is 252 pt, two are 516 pt.

Usage: python scripts/measure_tables.py     (needs pdflatex)
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "report"
COLUMN, TEXT = 252, 516


def widths(paths):
    """{file name: width in pt} at \\footnotesize in the IEEEtran conference class."""
    lines = [r"\documentclass[conference]{IEEEtran}", r"\usepackage{amsmath,amssymb,booktabs,graphicx}",
             r"\begin{document}\newsavebox{\measured}\footnotesize"]
    for path in paths:
        tabular = re.search(r"\\begin\{tabular\}.*\\end\{tabular\}", path.read_text(), re.S).group(0)
        lines += [rf"\sbox{{\measured}}{{{tabular}}}", rf"\typeout{{WIDTH {path.stem} \the\wd\measured}}"]
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "IEEEtran.cls").write_bytes((REPORT / "IEEEtran.cls").read_bytes())
        (Path(folder) / "measure.tex").write_text("\n".join([*lines, r"x\end{document}", ""]))
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "measure.tex"], cwd=folder,
                             capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout[-1500:])
    return {name: float(width) for name, width in re.findall(r"WIDTH (\S+) ([\d.]+)pt", run.stdout)}


if __name__ == "__main__":
    for name, width in widths(sorted((REPORT / "tables").glob("*.tex"))).items():
        fits = "one column" if width <= COLUMN else "two columns" if width <= TEXT else "TOO WIDE"
        print(f"{name:22s} {width:6.1f} pt  {fits}")
    sys.exit(0)
