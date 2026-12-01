"""Check that this machine is ready: packages, dataset, reference files, LaTeX.

Usage: python scripts/check_setup.py     (exit code 0 = everything required is present)
"""
import hashlib
import importlib.metadata as md
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PINNED = {"numpy": "2.4.4", "pandas": "3.0.2", "scikit-learn": "1.8.0"}
OTHERS = ["scipy", "matplotlib", "joblib", "ipykernel", "nbconvert", "pytest"]
EXPECTED_ROWS = {"train_FD001.txt": 20631, "test_FD001.txt": 13096, "RUL_FD001.txt": 100}
failures = 0


def report(ok, label, required=True):
    global failures
    failures += int(required and not ok)
    print(("ok   " if ok else "FAIL " if required else "warn ") + label)


report(Path(sys.prefix) == ROOT / ".venv", f"interpreter is the project .venv ({sys.prefix})", required=False)
for name in [*PINNED, *OTHERS]:
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        have = None
    want = PINNED.get(name)
    report(have is not None and (want is None or have == want), f"{name} {have}" + (f" (want {want})" if want else ""))

sums_file = RAW / "SHA256SUMS"
sums = dict(reversed(line.split()) for line in sums_file.read_text().splitlines()) if sums_file.exists() else {}
for name, rows in EXPECTED_ROWS.items():
    path = RAW / name
    if not path.exists():
        report(False, f"{name} missing (see data/README.md)")
        continue
    data = path.read_bytes()
    report(hashlib.sha256(data).hexdigest() == sums.get(name), f"{name} checksum")
    report(len(data.splitlines()) == rows, f"{name} has {rows} rows")

kernel = Path(sys.prefix) / "share/jupyter/kernels/engr418-rul/kernel.json"
report(kernel.exists() and sys.prefix in kernel.read_text(), "notebook kernel engr418-rul points at this environment")
report((ROOT / "reference/xdmanflow_saa_v1/src/04_baselines.py").exists(), "baseline reference code")
report(bool(shutil.which("pdflatex") and shutil.which("latexmk")), "pdflatex + latexmk on PATH", required=False)
report((ROOT / "report/IEEEtran.cls").exists(), "report/IEEEtran.cls")

print("\nREADY" if failures == 0 else f"\n{failures} problem(s)")
sys.exit(failures != 0)
