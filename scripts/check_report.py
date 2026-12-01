"""Gate for the final report. Build it first, then run:

    cd report && latexmk -pdf -outdir=build main.tex && cd .. && python scripts/check_report.py
"""
import re
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "report"
SECTIONS = ["Introduction", "Related Work", "Methods", "Results", "Conclusion"]
# citation key -> sections that must cite it
REQUIRED_CITATIONS = {
    "doudou2026saav1": ["Related Work", "Methods", "Results"],
    "doudou2026saav2": ["Related Work", "Results"],
    "saxena2008damage": ["Related Work"],
    "saxena2008dataset": ["Related Work"],
}
failures = 0


def check(ok, label):
    global failures
    failures += not ok
    print(("ok   " if ok else "FAIL ") + label)


def read(path):
    return path.read_text(errors="replace") if path.exists() else ""


tex = re.sub(r"(?<!\\)%.*", "", read(REPORT / "main.tex"))
parts = re.split(r"\\section\*?\{([^}]*)\}", tex)
body = dict(zip(parts[1::2], parts[2::2]))
bbl = read(REPORT / "build" / "main.bbl")
log = read(REPORT / "build" / "main.log")

check(r"\documentclass[conference]{IEEEtran}" in tex, "double-column IEEE format")
for name in SECTIONS:
    check(name in body, f"section: {name}")
check(r"\bibitem" in bbl, "section: References")
for key, sections in REQUIRED_CITATIONS.items():
    check(f"{{{key}}}" in bbl, f"{key} is in the compiled reference list")
    for name in sections:
        cited = re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]*)\}", body.get(name, ""))
        check(key in [k.strip() for group in cited for k in group.split(",")], f"{key} is cited in {name}")
check("undefined" not in log, "no undefined citations or references")
check("TODO" not in tex, "no TODO left")
check("DRAFT" not in tex, "no draft text left")
pages = re.search(r"Output written on .*?\((\d+) pages?", log, re.S)
count = int(pages.group(1)) if pages else 0
check(4 <= count <= 6, f"4 to 6 pages (now {count})")

print("\nREPORT OK" if failures == 0 else f"\n{failures} problem(s)")
sys.exit(failures != 0)
