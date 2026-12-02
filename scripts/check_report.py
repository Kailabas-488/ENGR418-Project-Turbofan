"""Gate for the final report. Build it first, then run:

    cd report && latexmk -pdf -outdir=build main.tex && cd .. && python scripts/check_report.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_numbers  # noqa: E402

REPORT = Path(__file__).resolve().parents[1] / "report"
SECTIONS = ["Introduction", "Related Work", "Methods", "Results", "Conclusion"]
# citation key -> sections that must cite it
REQUIRED_CITATIONS = {
    "doudou2026saav1": ["Related Work", "Methods", "Results"],
    "doudou2026saav2": ["Related Work", "Results"],
    "saxena2008damage": ["Related Work"],
    "saxena2008dataset": ["Related Work"],
}


def read(path):
    return path.read_text(errors="replace") if path.exists() else ""


def strip_comments(tex):
    return re.sub(r"(?<!\\)%.*", "", tex)


def braced(text, start):
    """The text inside the braces that open at `start`, with nested braces."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start + 1:i]
    return text[start + 1:]


def float_caption(tex, table_name):
    """The caption of the float that inputs `tables/<table_name>`, or None if there is no such float."""
    for body in re.findall(r"\\begin\{(?:table|figure)\*?\}(.*?)\\end\{(?:table|figure)\*?\}", tex, re.S):
        if re.search(r"\\input\{tables/" + re.escape(table_name) + r"(\.tex)?\}", body):
            at = re.search(r"\\caption\s*(?:\[[^\]]*\])?\{", body)
            return braced(body, at.end() - 1) if at else ""
    return None


def checks(tex, bbl, log, numbers):
    """[(passed, label)] for the report. `numbers` is [(line, number, source or None)] of main.tex."""
    tex = strip_comments(tex)
    parts = re.split(r"\\section\*?\{([^}]*)\}", tex)
    body = dict(zip(parts[1::2], parts[2::2]))
    found = [(r"\documentclass[conference]{IEEEtran}" in tex, "double-column IEEE format")]
    found += [(name in body, f"section: {name}") for name in SECTIONS]
    found.append((r"\bibitem" in bbl, "section: References"))
    for key, sections in REQUIRED_CITATIONS.items():
        found.append((f"{{{key}}}" in bbl, f"{key} is in the compiled reference list"))
        for name in sections:
            cited = re.findall(r"\\cite\w*(?:\[[^\]]*\])*\{([^}]*)\}", body.get(name, ""))
            found.append((key in [k.strip() for group in cited for k in group.split(",")], f"{key} is cited in {name}"))
    caption = float_caption(tex, "exp3_main")
    found.append((caption is not None and "cycle" in caption,
                  "the caption of the main table says that the features of SAA v2 include cycle"))
    untraced = [f"{n} (line {line})" for line, n, source in numbers if source is None]
    found.append((not untraced, "every number in main.tex is a saved result or a declared constant"
                  + (": not " + ", ".join(untraced[:8]) + (" ..." if len(untraced) > 8 else "") if untraced else "")))
    found.append(("undefined" not in log, "no undefined citations or references"))
    found.append(("TODO" not in tex, "no TODO left"))
    found.append(("DRAFT" not in tex, "no draft text left"))
    pages = re.search(r"Output written on .*?\((\d+) pages?", log, re.S)
    count = int(pages.group(1)) if pages else 0
    found.append((4 <= count <= 6, f"4 to 6 pages (now {count})"))
    return found


def main(report=REPORT):
    found = checks(read(report / "main.tex"), read(report / "build" / "main.bbl"), read(report / "build" / "main.log"),
                   check_numbers.check_file(report / "main.tex"))
    for ok, label in found:
        print(("ok   " if ok else "FAIL ") + label)
    failures = sum(not ok for ok, _ in found)
    print("\nREPORT OK" if failures == 0 else f"\n{failures} problem(s)")
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
